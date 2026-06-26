from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


RUNS = [
    ("Qwen2.5-14B", "base_qwen25_14b", None, None),
    ("Qwen2.5-14B + SFT", "sft", None, None),
    (
        "Qwen2.5-14B + GRPO steps=360",
        "base_grpo_360",
        "outputs/logs/v4_5_tig_five_base_grpo_360_train.log",
        "outputs/grpo/qwen25_14b_tig_v4_5_decision_features_base_grpo_360/rollout_logs.jsonl",
    ),
    (
        "Qwen2.5-14B + SFT + GRPO steps=480",
        "sft_grpo_480",
        "outputs/logs/v4_5_tig_five_sft_grpo_480_train.log",
        "outputs/grpo/qwen25_14b_tig_v4_5_decision_features_sft_grpo_480/rollout_logs.jsonl",
    ),
    (
        "Qwen2.5-14B + SFT + GRPO steps=600",
        "sft_grpo_600",
        "outputs/logs/v4_5_tig_five_sft_grpo_600_train.log",
        "outputs/grpo/qwen25_14b_tig_v4_5_decision_features_sft_grpo_600/rollout_logs.jsonl",
    ),
]

STEP_TOTALS = {
    "base_grpo_360": 360,
    "sft_grpo_480": 480,
    "sft_grpo_600": 600,
}


def read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def latest_train_step(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.exists():
        return None
    latest = None
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            latest = json.loads(line)
        except json.JSONDecodeError:
            continue
    return latest


def rollout_summary(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.exists():
        return None
    rows = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    if not rows:
        return None

    by_step: dict[int, list[dict[str, Any]]] = defaultdict(list)
    target_counter: Counter[str] = Counter()
    zero_std = 0
    for row in rows:
        by_step[int(row.get("step") or 0)].append(row)
        actions = row.get("target_actions") or []
        if actions:
            target_counter[str(actions[0])] += 1
        if float(row.get("std_reward") or 0.0) < 1e-9:
            zero_std += 1

    recent_steps = sorted(by_step)[-5:]
    recent_rows = [item for step in recent_steps for item in by_step[step]]
    return {
        "num_logged_rows": len(rows),
        "latest_logged_step": max(by_step),
        "recent_mean_reward": round(mean(float(row.get("mean_reward") or 0.0) for row in recent_rows), 6),
        "recent_zero_std_rate": round(zero_std / len(rows), 6),
        "top_target_primary": target_counter.most_common(8),
        "example_best_prediction": str(rows[-1].get("best_prediction") or "")[:500],
    }


def metric_view(metrics: dict[str, Any] | None) -> dict[str, Any] | None:
    if metrics is None:
        return None
    keys = [
        "num_rows",
        "valid_format_rate",
        "primary_action_accuracy",
        "primary_macro_f1",
        "action_set_exact_match",
        "action_micro_f1",
        "action_macro_f1",
    ]
    return {key: metrics.get(key) for key in keys}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval_root", default="outputs/eval/v4_5_decision_features_tig_five")
    parser.add_argument("--output_json", default="outputs/eval/v4_5_decision_features_tig_five/live_summary.json")
    parser.add_argument("--output_md", default="outputs/eval/v4_5_decision_features_tig_five/live_summary.md")
    args = parser.parse_args()

    eval_root = Path(args.eval_root)
    rows = []
    for display_name, run_name, train_log, rollout_log in RUNS:
        metrics = metric_view(read_json(eval_root / run_name / "final_metrics.json"))
        train_step = latest_train_step(Path(train_log) if train_log else None)
        rollouts = rollout_summary(Path(rollout_log) if rollout_log else None)
        total = STEP_TOTALS.get(run_name)
        progress = None
        if total and train_step:
            progress = {
                "step": train_step.get("step"),
                "total_steps": total,
                "percent": round(float(train_step.get("step") or 0) / total, 6),
            }
        rows.append(
            {
                "display_name": display_name,
                "run_name": run_name,
                "metrics": metrics,
                "train_step": train_step,
                "progress": progress,
                "rollouts": rollouts,
            }
        )

    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    out_md = Path(args.output_md)
    with out_md.open("w", encoding="utf-8") as f:
        f.write("# V4.5 TiG Five Live Summary\n\n")
        f.write("| Run | Status | Progress | Primary Acc | Macro F1 | Exact Set | Action Micro F1 | Latest Reward | Latest Batch Acc |\n")
        f.write("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n")
        for row in rows:
            metrics = row["metrics"] or {}
            train_step = row["train_step"] or {}
            progress = row["progress"]
            if metrics:
                status = "done"
            elif progress:
                status = "running"
            else:
                status = "pending"
            progress_text = ""
            if progress:
                progress_text = f"{progress['step']}/{progress['total_steps']} ({progress['percent']:.1%})"
            f.write(
                f"| {row['display_name']} | {status} | {progress_text} | "
                f"{metrics.get('primary_action_accuracy', '')} | {metrics.get('primary_macro_f1', '')} | "
                f"{metrics.get('action_set_exact_match', '')} | {metrics.get('action_micro_f1', '')} | "
                f"{train_step.get('reward_mean', '')} | {train_step.get('primary_acc', '')} |\n"
            )

        f.write("\n## Rollout Diagnostics\n\n")
        for row in rows:
            if not row["rollouts"]:
                continue
            f.write(f"### {row['display_name']}\n\n")
            f.write(f"- logged rows: {row['rollouts']['num_logged_rows']}\n")
            f.write(f"- latest logged step: {row['rollouts']['latest_logged_step']}\n")
            f.write(f"- recent mean reward: {row['rollouts']['recent_mean_reward']}\n")
            f.write(f"- zero-std reward rate: {row['rollouts']['recent_zero_std_rate']}\n")
            f.write(f"- top target primary: {row['rollouts']['top_target_primary']}\n\n")

    print(out_json)
    print(out_md)


if __name__ == "__main__":
    main()
