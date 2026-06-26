from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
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


def set_f1(pred_actions: list[str], target_actions: list[str]) -> float:
    pred = set(pred_actions)
    target = set(target_actions)
    if not pred and not target:
        return 1.0
    if not pred or not target:
        return 0.0
    overlap = len(pred & target)
    return (2.0 * overlap) / (len(pred) + len(target))


def load_by_sample_id(path: Path) -> dict[str, dict[str, Any]]:
    rows = {}
    for row in read_jsonl(path):
        sample_id = row.get("sample_id")
        if sample_id is None:
            raise ValueError(f"missing sample_id in {path}")
        rows[str(sample_id)] = row
    return rows


def parsed_row(row: dict[str, Any], action_names: list[str]) -> dict[str, Any]:
    target_actions = target_actions_from_row(row, action_names)
    pred_text = prediction_text_from_row(row)
    parsed = parse_answer_actions(pred_text, action_names)
    pred_actions = parsed["actions"]
    primary_target = target_actions[0] if target_actions else "<missing>"
    primary_pred = pred_actions[0] if pred_actions else "<missing>"
    exact = set(pred_actions) == set(target_actions)
    primary_correct = primary_pred == primary_target
    return {
        "sample_id": row.get("sample_id"),
        "match_id": row.get("match_id"),
        "t": row.get("t"),
        "team": row.get("team"),
        "target_actions": target_actions,
        "pred_actions": pred_actions,
        "target_primary": primary_target,
        "pred_primary": primary_pred,
        "primary_correct": primary_correct,
        "exact_set": exact,
        "set_f1": set_f1(pred_actions, target_actions),
        "valid_format": parsed["valid_format"],
        "prediction": pred_text,
    }


def short_prediction(text: str, max_chars: int) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= max_chars else text[: max_chars - 3] + "..."


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare two V4.6 prediction JSONL runs sample by sample.")
    parser.add_argument("--base_predictions", required=True)
    parser.add_argument("--candidate_predictions", required=True)
    parser.add_argument("--base_name", default="base")
    parser.add_argument("--candidate_name", default="candidate")
    parser.add_argument("--action_space", default="configs/action_space_opendota_v2.yaml")
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--output_md", required=True)
    parser.add_argument("--max_examples", type=int, default=20)
    parser.add_argument("--prediction_chars", type=int, default=260)
    args = parser.parse_args()

    action_names = load_action_names(args.action_space)
    base_rows = load_by_sample_id(Path(args.base_predictions))
    candidate_rows = load_by_sample_id(Path(args.candidate_predictions))
    common_ids = sorted(set(base_rows) & set(candidate_rows))
    if not common_ids:
        raise ValueError("no overlapping sample_id values")

    shifts: Counter[str] = Counter()
    target_primary_shift_counts: Counter[str] = Counter()
    pred_shift_counts: Counter[str] = Counter()
    examples: dict[str, list[dict[str, Any]]] = {
        "primary_wrong_to_right": [],
        "primary_right_to_wrong": [],
        "exact_wrong_to_right": [],
        "exact_right_to_wrong": [],
        "teamfight_wrong_to_right": [],
        "teamfight_right_to_wrong": [],
    }

    for sample_id in common_ids:
        base = parsed_row(base_rows[sample_id], action_names)
        cand = parsed_row(candidate_rows[sample_id], action_names)

        if not base["primary_correct"] and cand["primary_correct"]:
            shifts["primary_wrong_to_right"] += 1
            target_primary_shift_counts[base["target_primary"]] += 1
            key = "primary_wrong_to_right"
        elif base["primary_correct"] and not cand["primary_correct"]:
            shifts["primary_right_to_wrong"] += 1
            target_primary_shift_counts[base["target_primary"]] -= 1
            key = "primary_right_to_wrong"
        else:
            key = ""

        if not base["exact_set"] and cand["exact_set"]:
            shifts["exact_wrong_to_right"] += 1
        elif base["exact_set"] and not cand["exact_set"]:
            shifts["exact_right_to_wrong"] += 1

        if base["target_primary"] == "Team Fight":
            if not base["primary_correct"] and cand["primary_correct"]:
                shifts["teamfight_wrong_to_right"] += 1
                key = "teamfight_wrong_to_right"
            elif base["primary_correct"] and not cand["primary_correct"]:
                shifts["teamfight_right_to_wrong"] += 1
                key = "teamfight_right_to_wrong"

        if base["pred_primary"] != cand["pred_primary"]:
            pred_shift_counts[f"{base['pred_primary']} -> {cand['pred_primary']}"] += 1

        for example_key in examples:
            match = False
            if example_key == "primary_wrong_to_right":
                match = not base["primary_correct"] and cand["primary_correct"]
            elif example_key == "primary_right_to_wrong":
                match = base["primary_correct"] and not cand["primary_correct"]
            elif example_key == "exact_wrong_to_right":
                match = not base["exact_set"] and cand["exact_set"]
            elif example_key == "exact_right_to_wrong":
                match = base["exact_set"] and not cand["exact_set"]
            elif example_key == "teamfight_wrong_to_right":
                match = base["target_primary"] == "Team Fight" and not base["primary_correct"] and cand["primary_correct"]
            elif example_key == "teamfight_right_to_wrong":
                match = base["target_primary"] == "Team Fight" and base["primary_correct"] and not cand["primary_correct"]
            if match and len(examples[example_key]) < args.max_examples:
                examples[example_key].append(
                    {
                        "sample_id": sample_id,
                        "target_actions": base["target_actions"],
                        "base_pred_actions": base["pred_actions"],
                        "candidate_pred_actions": cand["pred_actions"],
                        "base_set_f1": round(base["set_f1"], 6),
                        "candidate_set_f1": round(cand["set_f1"], 6),
                        "match_id": base["match_id"],
                        "t": base["t"],
                        "team": base["team"],
                        "base_prediction": short_prediction(base["prediction"], args.prediction_chars),
                        "candidate_prediction": short_prediction(cand["prediction"], args.prediction_chars),
                    }
                )

    summary = {
        "base_name": args.base_name,
        "candidate_name": args.candidate_name,
        "num_common": len(common_ids),
        "shifts": dict(shifts),
        "net_primary_gain": shifts["primary_wrong_to_right"] - shifts["primary_right_to_wrong"],
        "net_exact_gain": shifts["exact_wrong_to_right"] - shifts["exact_right_to_wrong"],
        "target_primary_net_shift_counts": dict(target_primary_shift_counts),
        "top_prediction_primary_shifts": pred_shift_counts.most_common(30),
        "examples": examples,
    }

    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def table(rows: list[list[str]]) -> str:
        return "\n".join(
            ["| " + " | ".join(rows[0]) + " |", "| " + " | ".join(["---"] * len(rows[0])) + " |"]
            + ["| " + " | ".join(row) + " |" for row in rows[1:]]
        )

    out_md = Path(args.output_md)
    lines = [
        f"# {args.base_name} vs {args.candidate_name}",
        "",
        f"- common samples: `{len(common_ids)}`",
        f"- net primary gain: `{summary['net_primary_gain']}`",
        f"- net exact-set gain: `{summary['net_exact_gain']}`",
        "",
        "## Shift Counts",
        "",
        table([["Shift", "Count"], *[[key, str(value)] for key, value in sorted(shifts.items())]]),
        "",
        "## Net Primary Shift By Target",
        "",
        table(
            [["Target Primary", "Net Gain"]]
            + [[key, str(value)] for key, value in target_primary_shift_counts.most_common()]
        ),
        "",
        "## Top Prediction Primary Shifts",
        "",
        table([["Prediction Shift", "Count"]] + [[key, str(value)] for key, value in pred_shift_counts.most_common(20)]),
    ]

    for key, items in examples.items():
        if not items:
            continue
        lines.extend(["", f"## Examples: {key}", ""])
        for item in items[: min(5, args.max_examples)]:
            lines.extend(
                [
                    f"### {item['sample_id']}",
                    "",
                    f"- target: `{item['target_actions']}`",
                    f"- {args.base_name}: `{item['base_pred_actions']}` set_f1 `{item['base_set_f1']}`",
                    f"- {args.candidate_name}: `{item['candidate_pred_actions']}` set_f1 `{item['candidate_set_f1']}`",
                    f"- base prediction: {item['base_prediction']}",
                    f"- candidate prediction: {item['candidate_prediction']}",
                    "",
                ]
            )

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    print(out_json)
    print(out_md)


if __name__ == "__main__":
    main()
