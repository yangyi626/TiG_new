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
    if pred_row is None:
        return ""
    if prediction_key and isinstance(pred_row.get(prediction_key), str):
        return pred_row[prediction_key]
    return prediction_text_from_row(pred_row)


def primary_label(row: dict[str, Any], action_names: list[str]) -> str:
    actions = target_actions_from_row(row, action_names)
    return actions[0] if actions else str(row.get("primary_action") or "<missing>")


def summarize_visible_state(row: dict[str, Any]) -> str:
    state = row.get("tig_rich_state")
    if not isinstance(state, dict):
        state = row.get("state") if isinstance(row.get("state"), dict) else {}
    if not isinstance(state, dict):
        return ""

    bits: list[str] = []
    match = state.get("match") if isinstance(state.get("match"), dict) else {}
    if match:
        bits.append(
            "match="
            + compact_json(
                {
                    "phase": match.get("phase"),
                    "time_min": match.get("time_min"),
                    "perspective_team": match.get("perspective_team"),
                },
                160,
            )
        )

    scoreboard = state.get("scoreboard") if isinstance(state.get("scoreboard"), dict) else {}
    if scoreboard:
        team = scoreboard.get("team") if isinstance(scoreboard.get("team"), dict) else {}
        enemy = scoreboard.get("enemy") if isinstance(scoreboard.get("enemy"), dict) else {}
        bits.append(
            "economy="
            + compact_json(
                {
                    "gold_adv": state.get("team_gold_advantage"),
                    "xp_adv": state.get("team_xp_advantage"),
                    "team_gold": (team.get("totals") or {}).get("gold") if isinstance(team.get("totals"), dict) else None,
                    "enemy_gold": (enemy.get("totals") or {}).get("gold") if isinstance(enemy.get("totals"), dict) else None,
                },
                220,
            )
        )

    lane_pressure = state.get("lane_pressure") if isinstance(state.get("lane_pressure"), dict) else {}
    if lane_pressure:
        bits.append("lane_pressure=" + compact_json(lane_pressure, 320))

    recent = state.get("recent_history") if isinstance(state.get("recent_history"), dict) else {}
    if recent:
        bits.append(
            "recent="
            + compact_json(
                {
                    "objectives": recent.get("recent_objectives", [])[-3:],
                    "team_kills": len(recent.get("recent_team_kills") or []),
                    "enemy_kills": len(recent.get("recent_enemy_kills") or []),
                    "teamfights": len(recent.get("recent_completed_teamfights") or []),
                    "runes": len(recent.get("recent_rune_events") or []),
                    "vision": len(recent.get("recent_vision_events") or []),
                },
                500,
            )
        )

    map_state = state.get("map") if isinstance(state.get("map"), dict) else {}
    if map_state:
        bits.append("map=" + compact_json(map_state, 260))

    return " | ".join(bit for bit in bits if bit)


def classify_error(
    target_actions: list[str],
    pred_actions: list[str],
    valid_format: bool,
    action_f1: float,
    set_f1_threshold: float,
) -> tuple[bool, list[str], int]:
    target_primary = target_actions[0] if target_actions else ""
    pred_primary = pred_actions[0] if pred_actions else ""
    exact_set = set(pred_actions) == set(target_actions)
    primary_correct = bool(target_primary and pred_primary and target_primary == pred_primary)

    types: list[str] = []
    priority = 99
    if not valid_format:
        types.append("invalid_format")
        priority = min(priority, 2)
    if target_primary == "Team Fight" and pred_primary != "Team Fight":
        types.append("teamfight_false_negative")
        priority = min(priority, 0)
    if target_primary != "Team Fight" and pred_primary == "Team Fight":
        types.append("teamfight_false_positive")
        priority = min(priority, 1)
    if not primary_correct:
        types.append("primary_mismatch")
        priority = min(priority, 1)
    if not exact_set:
        types.append("set_mismatch")
        priority = min(priority, 3)
    if action_f1 < set_f1_threshold:
        types.append("low_set_f1")
        priority = min(priority, 3)

    return bool(types), types, priority


def build_hindsight_hint(
    row: dict[str, Any],
    action_names: list[str],
    pred_text: str,
    stats: dict[str, Any],
) -> str:
    target_actions = target_actions_from_row(row, action_names)
    pred_actions = stats.get("student_actions") or []
    secondary = target_actions[1:]
    lines = [
        "Gold actions: primary="
        + (target_actions[0] if target_actions else "<missing>")
        + ", secondary="
        + (", ".join(secondary) if secondary else "none")
        + ".",
        "Student prediction: actions="
        + (", ".join(pred_actions) if pred_actions else "<none>")
        + f", valid_format={stats.get('student_valid_format')}, "
        + f"primary_correct={stats.get('student_primary_correct')}, "
        + f"set_f1={stats.get('student_action_set_f1'):.3f}.",
        "Error type: " + ", ".join(stats.get("error_types") or ["none"]) + ".",
    ]
    if pred_text:
        lines.append("Student raw response: " + pred_text[:700].replace("\n", " "))

    visible_summary = summarize_visible_state(row)
    if visible_summary:
        lines.append("Visible-state summary: " + visible_summary + ".")

    gold_text = target_text_from_row(row)
    if gold_text:
        lines.append("Gold corrected response template: " + gold_text[:900].replace("\n", " "))

    return "\n".join(lines)


def build_corrected_target(row: dict[str, Any], action_names: list[str]) -> str:
    target_text = target_text_from_row(row).strip()
    if target_text:
        return target_text
    target_actions = target_actions_from_row(row, action_names)
    primary = target_actions[0] if target_actions else str(row.get("primary_action") or "Farm")
    secondary = target_actions[1:]
    think = "The corrected macro action is " + primary + "."
    if secondary:
        think += " The support action is " + ", ".join(secondary) + "."
    return "<think>" + think + "</think>\n<answer>" + ", ".join(target_actions or [primary]) + "</answer>"


def analyze_row(
    row: dict[str, Any],
    action_names: list[str],
    pred_map: dict[str, dict[str, Any]],
    prediction_key: str | None,
    set_f1_threshold: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    pred_text = prediction_for_row(row, pred_map, prediction_key)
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
    is_error, error_types, error_priority = classify_error(
        target_actions,
        pred_actions,
        bool(parsed.get("valid_format")),
        action_f1,
        set_f1_threshold,
    )

    stats = {
        "student_actions": pred_actions,
        "student_valid_format": bool(parsed.get("valid_format")),
        "student_unknown_actions": parsed.get("unknown_actions", []),
        "student_primary_correct": primary_correct,
        "student_exact_set": exact_set,
        "student_action_set_f1": round(action_f1, 6),
        "is_hard_error": is_error,
        "error_types": error_types,
        "error_priority": error_priority,
    }

    out = dict(row)
    target_text = build_corrected_target(row, action_names)
    prompt = prompt_from_row(row)
    hint = build_hindsight_hint(row, action_names, pred_text, stats)
    out["messages"] = [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": target_text},
    ]
    out["opd_mode"] = "v4_6_hard_error_corrected_gold"
    out["opd_hindsight_hint"] = hint
    out["opd_target_text"] = target_text
    out["student_response"] = pred_text
    out["target_actions"] = target_actions
    out.update(stats)
    out["opd_teacher_messages"] = [
        {
            "role": "user",
            "content": prompt + "\n\n# Teacher-only correction context (not visible to the student at inference)\n" + hint,
        },
        {"role": "assistant", "content": target_text},
    ]
    return out, stats


def balanced_error_select(
    rows: list[dict[str, Any]],
    action_names: list[str],
    max_samples: int,
    seed: int,
) -> list[dict[str, Any]]:
    if max_samples <= 0 or len(rows) <= max_samples:
        return rows

    rng = random.Random(seed)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[primary_label(row, action_names)].append(row)

    labels = [label for label in action_names if groups.get(label)]
    labels.extend(sorted(label for label in groups if label not in labels))
    for label in labels:
        rng.shuffle(groups[label])
        groups[label].sort(key=lambda row: int(row.get("error_priority", 99)))

    quota = max(1, max_samples // max(1, len(labels)))
    selected: list[dict[str, Any]] = []
    used: set[str] = set()
    for label in labels:
        for row in groups[label][:quota]:
            selected.append(row)
            used.add(str(row.get("sample_id")))
            if len(selected) >= max_samples:
                return selected

    leftovers: list[dict[str, Any]] = []
    for label in labels:
        leftovers.extend(row for row in groups[label] if str(row.get("sample_id")) not in used)
    rng.shuffle(leftovers)
    leftovers.sort(key=lambda row: int(row.get("error_priority", 99)))
    for row in leftovers:
        if len(selected) >= max_samples:
            break
        selected.append(row)
    return selected


def balanced_primary_select(
    rows: list[dict[str, Any]],
    action_names: list[str],
    max_samples: int,
    seed: int,
) -> list[dict[str, Any]]:
    if max_samples <= 0 or len(rows) <= max_samples:
        return rows

    rng = random.Random(seed)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[primary_label(row, action_names)].append(row)

    labels = [label for label in action_names if groups.get(label)]
    labels.extend(sorted(label for label in groups if label not in labels))
    for label in labels:
        rng.shuffle(groups[label])

    quota = max(1, max_samples // max(1, len(labels)))
    selected: list[dict[str, Any]] = []
    used: set[str] = set()
    for label in labels:
        for row in groups[label][:quota]:
            selected.append(row)
            used.add(str(row.get("sample_id")))
            if len(selected) >= max_samples:
                return selected

    leftovers: list[dict[str, Any]] = []
    for label in labels:
        leftovers.extend(row for row in groups[label] if str(row.get("sample_id")) not in used)
    rng.shuffle(leftovers)
    for row in leftovers:
        if len(selected) >= max_samples:
            break
        selected.append(row)
    return selected


def write_summary(
    path: Path,
    args: argparse.Namespace,
    all_stats: list[dict[str, Any]],
    selected_rows: list[dict[str, Any]],
    action_names: list[str],
) -> None:
    errors = [item for item in all_stats if item.get("is_hard_error")]
    primary_counts = Counter(primary_label(row, action_names) for row in selected_rows)
    error_type_counts: Counter[str] = Counter()
    selected_error_type_counts: Counter[str] = Counter()
    for item in errors:
        error_type_counts.update(item.get("error_types") or [])
    for row in selected_rows:
        selected_error_type_counts.update(row.get("error_types") or [])

    with_predictions = sum(1 for item in all_stats if item.get("student_actions") or item.get("student_valid_format"))
    primary_correct = sum(1 for item in all_stats if item.get("student_primary_correct"))
    exact_set = sum(1 for item in all_stats if item.get("student_exact_set"))
    mean_f1 = sum(float(item.get("student_action_set_f1", 0.0)) for item in all_stats)
    summary = {
        "input_file": args.input_file,
        "predictions": args.predictions,
        "output_file": args.output_file,
        "num_input_rows": len(all_stats),
        "rows_with_predictions_or_valid_parse": with_predictions,
        "num_hard_errors": len(errors),
        "num_selected_rows": len(selected_rows),
        "student_primary_accuracy_on_input": round(primary_correct / len(all_stats), 6) if all_stats else 0.0,
        "student_exact_set_on_input": round(exact_set / len(all_stats), 6) if all_stats else 0.0,
        "student_mean_set_f1_on_input": round(mean_f1 / len(all_stats), 6) if all_stats else 0.0,
        "hard_error_rate": round(len(errors) / len(all_stats), 6) if all_stats else 0.0,
        "error_type_counts": dict(error_type_counts),
        "selected_error_type_counts": dict(selected_error_type_counts),
        "selected_primary_counts": dict(primary_counts),
        "set_f1_threshold": args.set_f1_threshold,
        "mode": "v4_6_hard_error_corrected_gold",
        "selection_mode": args.selection_mode,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build V4.6 hard-error correction rows from train predictions.")
    parser.add_argument("--input_file", default="data_tig/opendota_pro_200_tig_v4_6_tig_aligned/sft_train_balanced.jsonl")
    parser.add_argument("--predictions", required=True, help="Student train predictions keyed by sample_id.")
    parser.add_argument("--output_file", default="data_tig/opendota_pro_200_tig_v4_6_hard_error_opd/hard_error_corrections.jsonl")
    parser.add_argument("--all_errors_file", default=None)
    parser.add_argument("--summary_file", default=None)
    parser.add_argument("--action_space", default="configs/action_space_opendota_v2.yaml")
    parser.add_argument("--prediction_key", default=None)
    parser.add_argument("--max_samples", type=int, default=800, help="Balanced selected hard-error rows; <=0 keeps all hard errors.")
    parser.add_argument("--selection_mode", choices=["hard_error", "random"], default="hard_error")
    parser.add_argument("--set_f1_threshold", type=float, default=0.999)
    parser.add_argument("--seed", type=int, default=46)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    action_names = load_action_names(args.action_space)
    pred_map = load_prediction_map(args.predictions)
    rows = read_jsonl(args.input_file)

    all_stats: list[dict[str, Any]] = []
    analyzed_rows: list[dict[str, Any]] = []
    error_rows: list[dict[str, Any]] = []
    for row in rows:
        out_row, stats = analyze_row(
            row,
            action_names,
            pred_map,
            args.prediction_key,
            args.set_f1_threshold,
        )
        all_stats.append(stats)
        analyzed_rows.append(out_row)
        if stats.get("is_hard_error"):
            error_rows.append(out_row)

    if args.selection_mode == "random":
        selected = balanced_primary_select(analyzed_rows, action_names, args.max_samples, args.seed)
    else:
        selected = balanced_error_select(error_rows, action_names, args.max_samples, args.seed)
    write_jsonl(args.output_file, selected)
    if args.all_errors_file:
        write_jsonl(args.all_errors_file, error_rows)
    summary_path = Path(args.summary_file) if args.summary_file else Path(args.output_file).with_suffix(".summary.json")
    write_summary(summary_path, args, all_stats, selected, action_names)
    print(
        json.dumps(
            {
                "input_rows": len(rows),
                "hard_errors": len(error_rows),
                "selected": len(selected),
                "output_file": args.output_file,
                "summary_file": str(summary_path),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
