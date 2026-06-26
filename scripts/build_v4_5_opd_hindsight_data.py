from __future__ import annotations

import argparse
import json
import random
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
    prompt_from_row,
    read_jsonl,
    target_actions_from_row,
    target_text_from_row,
    write_jsonl,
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


def compact_json(value: Any, max_chars: int = 280) -> str:
    if value in (None, {}, []):
        return ""
    text = json.dumps(value, ensure_ascii=False, sort_keys=True)
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3] + "..."


def decision_features_from_row(row: dict[str, Any]) -> dict[str, Any]:
    if isinstance(row.get("decision_features"), dict):
        return row["decision_features"]
    rich = row.get("tig_rich_state")
    if isinstance(rich, dict) and isinstance(rich.get("decision_features"), dict):
        return rich["decision_features"]
    return {}


def primary_action(row: dict[str, Any], action_names: list[str]) -> str:
    actions = target_actions_from_row(row, action_names)
    if actions:
        return actions[0]
    return str(row.get("primary_action") or "<missing>")


def balanced_select(
    rows: list[dict[str, Any]],
    action_names: list[str],
    max_samples: int,
    seed: int,
) -> list[dict[str, Any]]:
    if max_samples <= 0 or len(rows) <= max_samples:
        return rows

    rng = random.Random(seed)
    groups: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for idx, row in enumerate(rows):
        groups[primary_action(row, action_names)].append((idx, row))

    labels = [label for label in action_names if groups.get(label)]
    labels.extend(sorted(label for label in groups if label not in labels))
    for label in labels:
        rng.shuffle(groups[label])

    quota = max(1, max_samples // max(1, len(labels)))
    selected: list[tuple[int, dict[str, Any]]] = []
    used: set[int] = set()

    for label in labels:
        for idx, row in groups[label][:quota]:
            if len(selected) >= max_samples:
                break
            selected.append((idx, row))
            used.add(idx)

    leftovers: list[tuple[int, dict[str, Any]]] = []
    for label in labels:
        leftovers.extend((idx, row) for idx, row in groups[label] if idx not in used)
    rng.shuffle(leftovers)
    for idx, row in leftovers:
        if len(selected) >= max_samples:
            break
        selected.append((idx, row))

    selected.sort(key=lambda item: item[0])
    return [row for _, row in selected]


def load_prediction_map(path: str | None) -> dict[str, dict[str, Any]]:
    if not path:
        return {}
    pred_map: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(path):
        sample_id = row.get("sample_id")
        if sample_id:
            pred_map[str(sample_id)] = row
    return pred_map


def prediction_for_row(
    row: dict[str, Any],
    pred_map: dict[str, dict[str, Any]],
    prediction_key: str | None,
) -> str:
    sample_id = row.get("sample_id")
    pred_row = pred_map.get(str(sample_id)) if sample_id is not None else None
    if pred_row is not None:
        if prediction_key and isinstance(pred_row.get(prediction_key), str):
            return pred_row[prediction_key]
        return prediction_text_from_row(pred_row)
    if isinstance(row.get("student_response"), str):
        return row["student_response"]
    return ""


def candidate_lines(row: dict[str, Any], top_k: int = 4) -> list[str]:
    candidates = row.get("all_clean_label_candidates")
    if not isinstance(candidates, list):
        return []
    lines = []
    for cand in candidates[:top_k]:
        if not isinstance(cand, dict):
            continue
        action = cand.get("action", "?")
        source = cand.get("source", "?")
        confidence = cand.get("confidence", "?")
        desc = cand.get("description", "")
        lines.append(f"{action} from {source}, confidence={confidence}: {desc}")
    return lines


def feature_summary(row: dict[str, Any]) -> str:
    features = decision_features_from_row(row)
    if not features:
        return ""

    fight = features.get("fight_signal") if isinstance(features.get("fight_signal"), dict) else {}
    pickoff = features.get("pickoff_signal") if isinstance(features.get("pickoff_signal"), dict) else {}
    farm = features.get("farm_signal") if isinstance(features.get("farm_signal"), dict) else {}
    objective = features.get("objective_pressure") if isinstance(features.get("objective_pressure"), dict) else {}

    parts = []
    if fight:
        parts.append(
            "fight="
            + compact_json(
                {
                    "strength": fight.get("strength"),
                    "team_kills_45": fight.get("team_kills_45"),
                    "enemy_kills_45": fight.get("enemy_kills_45"),
                    "completed_teamfights_60": fight.get("completed_teamfights_60"),
                },
                220,
            )
        )
    if pickoff:
        parts.append(
            "pickoff="
            + compact_json(
                {
                    "is_candidate": pickoff.get("is_candidate"),
                    "blocked_by": pickoff.get("blocked_by"),
                    "recent_team_kill_without_trade": pickoff.get("recent_team_kill_without_trade"),
                },
                220,
            )
        )
    lanes = objective.get("lanes") if isinstance(objective.get("lanes"), dict) else {}
    if lanes:
        lane_bits = []
        for lane in ("top", "mid", "bot"):
            lane_state = lanes.get(lane)
            if isinstance(lane_state, dict):
                lane_bits.append(
                    f"{lane}:{lane_state.get('status')}->{lane_state.get('suggested_action_if_strong')}"
                )
        if lane_bits:
            parts.append("lanes=" + "; ".join(lane_bits))
    roshan = objective.get("roshan") if isinstance(objective.get("roshan"), dict) else {}
    if roshan:
        parts.append(
            "roshan="
            + compact_json(
                {
                    "advantage_roshan_window": roshan.get("advantage_roshan_window"),
                    "min_time_met": roshan.get("min_time_met"),
                    "recent_roshan_event": roshan.get("recent_roshan_event"),
                },
                180,
            )
        )
    if farm:
        parts.append(
            "farm="
            + compact_json(
                {
                    "is_fallback_candidate": farm.get("is_fallback_candidate"),
                    "resource_growth_score": farm.get("resource_growth_score"),
                },
                160,
            )
        )
    return " | ".join(part for part in parts if part)


def build_hindsight_hint(
    row: dict[str, Any],
    action_names: list[str],
    pred_text: str,
) -> tuple[str, dict[str, Any]]:
    target_actions = target_actions_from_row(row, action_names)
    parsed = parse_answer_actions(pred_text, action_names) if pred_text else {
        "actions": [],
        "valid_format": False,
        "unknown_actions": [],
    }
    pred_actions = parsed["actions"]
    primary_correct = bool(pred_actions and target_actions and pred_actions[0] == target_actions[0])
    exact_set = set(pred_actions) == set(target_actions)
    action_f1 = set_f1(pred_actions, target_actions)

    evidence = row.get("label_evidence_clean") if isinstance(row.get("label_evidence_clean"), dict) else {}
    secondary = target_actions[1:]
    lines = [
        "Gold actions: primary="
        + (target_actions[0] if target_actions else "<missing>")
        + ", secondary="
        + (", ".join(secondary) if secondary else "none")
        + ".",
    ]
    if pred_text:
        lines.append(
            "Student prediction: actions="
            + (", ".join(pred_actions) if pred_actions else "<none>")
            + f", valid_format={bool(parsed.get('valid_format'))}, "
            + f"primary_correct={primary_correct}, set_f1={action_f1:.3f}."
        )
    else:
        lines.append("Student prediction: unavailable for this seed row.")

    if evidence:
        lines.append(
            "Gold evidence: "
            + f"source={evidence.get('source')}, confidence={evidence.get('confidence')}, "
            + f"description={evidence.get('description')}, details={compact_json(evidence.get('details'), 360)}."
        )

    features = feature_summary(row)
    if features:
        lines.append("Boundary features: " + features + ".")

    candidates = candidate_lines(row)
    if candidates:
        lines.append("Top candidate labels: " + " || ".join(candidates) + ".")

    return "\n".join(lines), {
        "student_actions": pred_actions,
        "student_valid_format": bool(parsed.get("valid_format")),
        "student_unknown_actions": parsed.get("unknown_actions", []),
        "student_primary_correct": primary_correct,
        "student_exact_set": exact_set,
        "student_action_set_f1": round(action_f1, 6),
    }


def build_teacher_target(
    row: dict[str, Any],
    action_names: list[str],
    stats: dict[str, Any],
) -> str:
    target_actions = target_actions_from_row(row, action_names)
    if not target_actions:
        return target_text_from_row(row)

    evidence = row.get("label_evidence_clean") if isinstance(row.get("label_evidence_clean"), dict) else {}
    features = feature_summary(row)
    secondary = target_actions[1:]
    think_parts = [
        f"The gold primary action is {target_actions[0]}.",
    ]
    if secondary:
        think_parts.append("The support action is " + ", ".join(secondary) + ".")
    if evidence:
        think_parts.append(
            f"The decisive label evidence is {evidence.get('source')} with confidence {evidence.get('confidence')}: "
            f"{evidence.get('description')}."
        )
        details = compact_json(evidence.get("details"), 260)
        if details:
            think_parts.append("Key evidence details: " + details + ".")
    if features:
        think_parts.append("Boundary check: " + features + ".")
    student_actions = stats.get("student_actions") or []
    if student_actions:
        if stats.get("student_primary_correct"):
            think_parts.append("The student already chose the correct primary action; keep the boundary and action set tight.")
        else:
            think_parts.append(
                "The student prediction "
                + ", ".join(student_actions)
                + " misses the gold boundary; correct it toward "
                + target_actions[0]
                + "."
            )
    think_parts.append("Return only one primary action plus at most one support action.")
    return "<think>" + " ".join(think_parts) + "</think>\n<answer>" + ", ".join(target_actions) + "</answer>"


def make_opd_row(
    row: dict[str, Any],
    action_names: list[str],
    pred_map: dict[str, dict[str, Any]],
    prediction_key: str | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    prompt = prompt_from_row(row)
    pred_text = prediction_for_row(row, pred_map, prediction_key)
    hint, stats = build_hindsight_hint(row, action_names, pred_text)
    target_text = build_teacher_target(row, action_names, stats)

    out = dict(row)
    out["messages"] = [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": target_text},
    ]
    out["opd_mode"] = "hindsight_sft_bridge"
    out["opd_hindsight_hint"] = hint
    out["opd_target_text"] = target_text
    out["student_response"] = pred_text
    out.update(stats)
    out["opd_teacher_messages"] = [
        {
            "role": "user",
            "content": prompt + "\n\n# Teacher-only hindsight (not visible to the student at inference)\n" + hint,
        },
        {"role": "assistant", "content": target_text},
    ]
    return out, stats


def write_summary(
    path: Path,
    args: argparse.Namespace,
    rows: list[dict[str, Any]],
    stats_rows: list[dict[str, Any]],
    action_names: list[str],
) -> None:
    primary_counts = Counter(primary_action(row, action_names) for row in rows)
    with_predictions = sum(1 for row in rows if row.get("student_response"))
    primary_correct = sum(1 for item in stats_rows if item.get("student_primary_correct"))
    exact_set = sum(1 for item in stats_rows if item.get("student_exact_set"))
    action_f1 = sum(float(item.get("student_action_set_f1", 0.0)) for item in stats_rows)
    summary = {
        "input_file": args.input_file,
        "predictions": args.predictions,
        "output_file": args.output_file,
        "num_rows": len(rows),
        "with_student_predictions": with_predictions,
        "primary_counts": dict(primary_counts),
        "student_primary_accuracy_on_subset": round(primary_correct / len(rows), 6) if rows else 0.0,
        "student_exact_set_on_subset": round(exact_set / len(rows), 6) if rows else 0.0,
        "student_mean_set_f1_on_subset": round(action_f1 / len(rows), 6) if rows else 0.0,
        "mode": "hindsight_sft_bridge",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build V4.5 TiG OPD-lite hindsight data.")
    parser.add_argument("--input_file", default="data_tig/opendota_pro_200_tig_v4_5_decision_features/sft_train_balanced.jsonl")
    parser.add_argument("--predictions", default=None, help="Optional student prediction JSONL keyed by sample_id.")
    parser.add_argument("--output_file", default="data_tig/opendota_pro_200_tig_v4_5_opd/opd_hindsight_train_500.jsonl")
    parser.add_argument("--summary_file", default=None)
    parser.add_argument("--action_space", default="configs/action_space_opendota_v2.yaml")
    parser.add_argument("--prediction_key", default=None)
    parser.add_argument("--max_samples", type=int, default=500, help="Use <=0 to keep all input rows.")
    parser.add_argument("--seed", type=int, default=45)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    action_names = load_action_names(args.action_space)
    rows = read_jsonl(args.input_file)
    rows = balanced_select(rows, action_names, args.max_samples, args.seed)
    pred_map = load_prediction_map(args.predictions)

    out_rows: list[dict[str, Any]] = []
    stats_rows: list[dict[str, Any]] = []
    for row in rows:
        out_row, stats = make_opd_row(row, action_names, pred_map, args.prediction_key)
        out_rows.append(out_row)
        stats_rows.append(stats)

    write_jsonl(args.output_file, out_rows)
    summary_path = Path(args.summary_file) if args.summary_file else Path(args.output_file).with_suffix(".summary.json")
    write_summary(summary_path, args, out_rows, stats_rows, action_names)
    print(json.dumps({"wrote": len(out_rows), "output_file": args.output_file, "summary_file": str(summary_path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
