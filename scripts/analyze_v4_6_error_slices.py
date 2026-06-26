from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))

from action_utils import (  # noqa: E402
    load_action_names,
    parse_answer_actions,
    prediction_text_from_row,
    read_jsonl,
    target_actions_from_row,
)


def load_by_sample_id(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(path):
        sample_id = row.get("sample_id")
        if sample_id is None:
            raise ValueError(f"missing sample_id in {path}")
        rows[str(sample_id)] = row
    return rows


def parse_row(row: dict[str, Any], action_names: list[str]) -> dict[str, Any]:
    target_actions = target_actions_from_row(row, action_names)
    pred_text = prediction_text_from_row(row)
    parsed = parse_answer_actions(pred_text, action_names)
    pred_actions = parsed["actions"]
    target_primary = target_actions[0] if target_actions else "<missing>"
    pred_primary = pred_actions[0] if pred_actions else "<missing>"
    target_set = set(target_actions)
    pred_set = set(pred_actions)
    return {
        "sample_id": str(row.get("sample_id")),
        "match_id": row.get("match_id"),
        "t": row.get("t"),
        "team": row.get("team"),
        "target_actions": target_actions,
        "pred_actions": pred_actions,
        "target_primary": target_primary,
        "pred_primary": pred_primary,
        "primary_correct": pred_primary == target_primary,
        "exact_set": pred_set == target_set,
        "valid_format": parsed["valid_format"],
    }


def pct(num: int, den: int) -> float:
    return round(num / den, 6) if den else 0.0


def table(rows: list[list[str]]) -> str:
    return "\n".join(
        ["| " + " | ".join(rows[0]) + " |", "| " + " | ".join(["---"] * len(rows[0])) + " |"]
        + ["| " + " | ".join(row) + " |" for row in rows[1:]]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze V4.6 prediction errors by target action and prediction shift.")
    parser.add_argument("--base_predictions", required=True)
    parser.add_argument("--candidate_predictions", required=True)
    parser.add_argument("--base_name", default="base")
    parser.add_argument("--candidate_name", default="candidate")
    parser.add_argument("--action_space", default="configs/action_space_opendota_v2.yaml")
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--output_md", required=True)
    args = parser.parse_args()

    action_names = load_action_names(args.action_space)
    base_rows = load_by_sample_id(Path(args.base_predictions))
    cand_rows = load_by_sample_id(Path(args.candidate_predictions))
    common_ids = sorted(set(base_rows) & set(cand_rows))
    if not common_ids:
        raise ValueError("no overlapping sample_id values")

    by_target: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "support": 0,
            "base_primary_correct": 0,
            "candidate_primary_correct": 0,
            "base_exact": 0,
            "candidate_exact": 0,
            "wrong_to_right": 0,
            "right_to_wrong": 0,
            "base_pred_counts": Counter(),
            "candidate_pred_counts": Counter(),
            "candidate_false_positive_sources": Counter(),
        }
    )
    pred_shift_counts: Counter[str] = Counter()
    confusion_base: Counter[str] = Counter()
    confusion_candidate: Counter[str] = Counter()
    secondary_target_counts: Counter[str] = Counter()
    secondary_miss_counts: Counter[str] = Counter()
    secondary_gain_counts: Counter[str] = Counter()

    for sample_id in common_ids:
        base = parse_row(base_rows[sample_id], action_names)
        cand = parse_row(cand_rows[sample_id], action_names)
        target = base["target_primary"]
        bucket = by_target[target]
        bucket["support"] += 1
        bucket["base_primary_correct"] += int(base["primary_correct"])
        bucket["candidate_primary_correct"] += int(cand["primary_correct"])
        bucket["base_exact"] += int(base["exact_set"])
        bucket["candidate_exact"] += int(cand["exact_set"])
        bucket["base_pred_counts"][base["pred_primary"]] += 1
        bucket["candidate_pred_counts"][cand["pred_primary"]] += 1

        if not base["primary_correct"] and cand["primary_correct"]:
            bucket["wrong_to_right"] += 1
        elif base["primary_correct"] and not cand["primary_correct"]:
            bucket["right_to_wrong"] += 1

        if base["pred_primary"] != cand["pred_primary"]:
            pred_shift_counts[f"{base['pred_primary']} -> {cand['pred_primary']}"] += 1

        if not base["primary_correct"]:
            confusion_base[f"{target} -> {base['pred_primary']}"] += 1
        if not cand["primary_correct"]:
            confusion_candidate[f"{target} -> {cand['pred_primary']}"] += 1
            by_target[target]["candidate_false_positive_sources"][cand["pred_primary"]] += 1

        target_secondary = set(base["target_actions"][1:])
        base_pred = set(base["pred_actions"])
        cand_pred = set(cand["pred_actions"])
        for action in target_secondary:
            secondary_target_counts[action] += 1
            if action in cand_pred and action not in base_pred:
                secondary_gain_counts[action] += 1
            if action in base_pred and action not in cand_pred:
                secondary_miss_counts[action] += 1

    target_rows = []
    for action, stats in by_target.items():
        support = int(stats["support"])
        base_acc = pct(int(stats["base_primary_correct"]), support)
        cand_acc = pct(int(stats["candidate_primary_correct"]), support)
        base_exact = pct(int(stats["base_exact"]), support)
        cand_exact = pct(int(stats["candidate_exact"]), support)
        target_rows.append(
            {
                "target_primary": action,
                "support": support,
                "base_primary_acc": base_acc,
                "candidate_primary_acc": cand_acc,
                "delta_primary_acc": round(cand_acc - base_acc, 6),
                "base_exact": base_exact,
                "candidate_exact": cand_exact,
                "delta_exact": round(cand_exact - base_exact, 6),
                "wrong_to_right": int(stats["wrong_to_right"]),
                "right_to_wrong": int(stats["right_to_wrong"]),
                "net_primary_gain": int(stats["wrong_to_right"]) - int(stats["right_to_wrong"]),
                "base_top_predictions": stats["base_pred_counts"].most_common(5),
                "candidate_top_predictions": stats["candidate_pred_counts"].most_common(5),
                "candidate_error_predictions": stats["candidate_false_positive_sources"].most_common(5),
            }
        )
    target_rows.sort(key=lambda row: (-row["net_primary_gain"], -row["support"], row["target_primary"]))

    summary = {
        "base_name": args.base_name,
        "candidate_name": args.candidate_name,
        "num_common": len(common_ids),
        "overall": {
            "base_primary_acc": pct(sum(1 for sid in common_ids if parse_row(base_rows[sid], action_names)["primary_correct"]), len(common_ids)),
            "candidate_primary_acc": pct(sum(1 for sid in common_ids if parse_row(cand_rows[sid], action_names)["primary_correct"]), len(common_ids)),
        },
        "target_primary_slices": target_rows,
        "top_prediction_primary_shifts": pred_shift_counts.most_common(40),
        "top_base_confusions": confusion_base.most_common(40),
        "top_candidate_confusions": confusion_candidate.most_common(40),
        "secondary_actions": {
            "target_counts": dict(secondary_target_counts.most_common()),
            "candidate_gains_vs_base": dict(secondary_gain_counts.most_common()),
            "candidate_losses_vs_base": dict(secondary_miss_counts.most_common()),
        },
    }

    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    md_lines = [
        f"# Error Slices: {args.base_name} vs {args.candidate_name}",
        "",
        f"- common samples: `{len(common_ids)}`",
        f"- base primary acc: `{summary['overall']['base_primary_acc']}`",
        f"- candidate primary acc: `{summary['overall']['candidate_primary_acc']}`",
        "",
        "## Target Primary Slices",
        "",
        table(
            [
                [
                    "Target",
                    "Support",
                    "Base Acc",
                    "Cand Acc",
                    "Delta",
                    "Base Exact",
                    "Cand Exact",
                    "Net Gain",
                    "W->R",
                    "R->W",
                ],
                *[
                    [
                        row["target_primary"],
                        str(row["support"]),
                        f"{row['base_primary_acc']:.6f}",
                        f"{row['candidate_primary_acc']:.6f}",
                        f"{row['delta_primary_acc']:+.6f}",
                        f"{row['base_exact']:.6f}",
                        f"{row['candidate_exact']:.6f}",
                        f"{row['net_primary_gain']:+d}",
                        str(row["wrong_to_right"]),
                        str(row["right_to_wrong"]),
                    ]
                    for row in target_rows
                ],
            ]
        ),
        "",
        "## Top Prediction Shifts",
        "",
        table([["Shift", "Count"]] + [[key, str(value)] for key, value in pred_shift_counts.most_common(25)]),
        "",
        "## Top Base Confusions",
        "",
        table([["Target -> Prediction", "Count"]] + [[key, str(value)] for key, value in confusion_base.most_common(25)]),
        "",
        "## Top Candidate Confusions",
        "",
        table([["Target -> Prediction", "Count"]] + [[key, str(value)] for key, value in confusion_candidate.most_common(25)]),
        "",
        "## Secondary Action Changes",
        "",
        table(
            [["Action", "Target Count", "Candidate Gain", "Candidate Loss"]]
            + [
                [
                    action,
                    str(secondary_target_counts[action]),
                    str(secondary_gain_counts[action]),
                    str(secondary_miss_counts[action]),
                ]
                for action, _ in secondary_target_counts.most_common()
            ]
        ),
    ]
    out_md = Path(args.output_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(md_lines).rstrip() + "\n", encoding="utf-8")
    print(out_json)
    print(out_md)


if __name__ == "__main__":
    main()
