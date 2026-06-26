from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from action_utils import (
    load_action_names,
    parse_answer_actions,
    prediction_text_from_row,
    read_jsonl,
    target_actions_from_row,
    target_text_from_row,
)


def safe_div(num: float, den: float) -> float:
    return num / den if den else 0.0


def evaluate_rows(rows: list[dict[str, Any]], action_names: list[str], prediction_key: str | None) -> dict[str, Any]:
    n = len(rows)
    valid = 0
    primary_correct = 0
    exact_set = 0
    pred_action_total = 0
    target_action_total = 0
    action_overlap_total = 0
    missing_prediction = 0
    unknown_counter: Counter[str] = Counter()
    target_primary_counts: Counter[str] = Counter()
    pred_primary_counts: Counter[str] = Counter()
    confusion: Counter[tuple[str, str]] = Counter()
    per_action = {action: {"tp": 0, "fp": 0, "fn": 0} for action in action_names}
    bad_examples: list[dict[str, Any]] = []

    for row in rows:
        target_actions = target_actions_from_row(row, action_names)
        if not target_actions:
            continue
        if prediction_key:
            pred_text = str(row.get(prediction_key, ""))
        elif any(key in row for key in ("generated_text", "output", "prediction", "response", "text", "completion")):
            pred_text = prediction_text_from_row(row)
        else:
            pred_text = target_text_from_row(row)

        if not pred_text:
            missing_prediction += 1
        parsed = parse_answer_actions(pred_text, action_names)
        pred_actions = parsed["actions"]
        pred_set = set(pred_actions)
        target_set = set(target_actions)

        valid += int(parsed["valid_format"])
        primary = target_actions[0]
        pred_primary = pred_actions[0] if pred_actions else "<missing>"
        primary_correct += int(pred_primary == primary)
        exact_set += int(pred_set == target_set)
        action_overlap_total += len(pred_set & target_set)
        pred_action_total += len(pred_set)
        target_action_total += len(target_set)
        target_primary_counts[primary] += 1
        pred_primary_counts[pred_primary] += 1
        confusion[(primary, pred_primary)] += 1
        unknown_counter.update(parsed["unknown_actions"])

        for action in action_names:
            in_pred = action in pred_set
            in_target = action in target_set
            if in_pred and in_target:
                per_action[action]["tp"] += 1
            elif in_pred:
                per_action[action]["fp"] += 1
            elif in_target:
                per_action[action]["fn"] += 1

        if (pred_primary != primary or pred_set != target_set or not parsed["valid_format"]) and len(bad_examples) < 20:
            bad_examples.append(
                {
                    "sample_id": row.get("sample_id"),
                    "target_actions": target_actions,
                    "pred_actions": pred_actions,
                    "valid_format": parsed["valid_format"],
                    "unknown_actions": parsed["unknown_actions"],
                    "prediction": pred_text[:500],
                }
            )

    per_action_metrics = {}
    for action, vals in per_action.items():
        precision = safe_div(vals["tp"], vals["tp"] + vals["fp"])
        recall = safe_div(vals["tp"], vals["tp"] + vals["fn"])
        f1 = safe_div(2 * precision * recall, precision + recall)
        support = vals["tp"] + vals["fn"]
        per_action_metrics[action] = {
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
            "support": support,
            **vals,
        }

    primary_per_action = {}
    primary_f1_values = []
    action_f1_values = []
    for action in action_names:
        tp = confusion[(action, action)]
        fp = sum(count for (target, pred), count in confusion.items() if pred == action and target != action)
        fn = sum(count for (target, pred), count in confusion.items() if target == action and pred != action)
        support = target_primary_counts[action]
        precision = safe_div(tp, tp + fp)
        recall = safe_div(tp, tp + fn)
        f1 = safe_div(2 * precision * recall, precision + recall)
        primary_per_action[action] = {
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
            "support": support,
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }
        if support:
            primary_f1_values.append(f1)
        if per_action_metrics[action]["support"]:
            action_f1_values.append(per_action_metrics[action]["f1"])

    secondary_precision = safe_div(action_overlap_total, pred_action_total)
    secondary_recall = safe_div(action_overlap_total, target_action_total)
    secondary_f1 = safe_div(2 * secondary_precision * secondary_recall, secondary_precision + secondary_recall)

    return {
        "num_rows": n,
        "missing_prediction": missing_prediction,
        "valid_format_rate": round(safe_div(valid, n), 6),
        "primary_action_accuracy": round(safe_div(primary_correct, n), 6),
        "action_set_exact_match": round(safe_div(exact_set, n), 6),
        "action_micro_precision": round(secondary_precision, 6),
        "action_micro_recall": round(secondary_recall, 6),
        "action_micro_f1": round(secondary_f1, 6),
        "primary_macro_f1": round(safe_div(sum(primary_f1_values), len(primary_f1_values)), 6),
        "action_macro_f1": round(safe_div(sum(action_f1_values), len(action_f1_values)), 6),
        "target_primary_counts": dict(target_primary_counts),
        "pred_primary_counts": dict(pred_primary_counts),
        "unknown_action_counts": dict(unknown_counter),
        "primary_per_action": primary_per_action,
        "per_action": per_action_metrics,
        "confusion": [
            {"target": target, "pred": pred, "count": count}
            for (target, pred), count in confusion.most_common()
        ],
        "bad_examples": bad_examples,
    }


def write_confusion_csv(path: Path, metrics: dict[str, Any], action_names: list[str]) -> None:
    labels = action_names + ["<missing>"]
    table = defaultdict(int)
    for item in metrics["confusion"]:
        table[(item["target"], item["pred"])] = item["count"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["target\\pred"] + labels)
        for target in action_names:
            writer.writerow([target] + [table[(target, pred)] for pred in labels])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate TiG-style action predictions.")
    parser.add_argument("--predictions", required=True, help="JSONL file with generated predictions or dataset rows.")
    parser.add_argument("--action_space", default="configs/action_space_opendota_v2.yaml")
    parser.add_argument("--prediction_key", default=None, help="Field containing model output. Defaults to auto-detect or target text.")
    parser.add_argument("--output", default=None, help="Optional metrics JSON output path.")
    parser.add_argument("--confusion_csv", default=None, help="Optional confusion matrix CSV output path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    action_names = load_action_names(args.action_space)
    rows = read_jsonl(args.predictions)
    metrics = evaluate_rows(rows, action_names, args.prediction_key)

    text = json.dumps(metrics, ensure_ascii=False, indent=2)
    print(text)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    if args.confusion_csv:
        write_confusion_csv(Path(args.confusion_csv), metrics, action_names)

    if metrics["num_rows"] == 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
