from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


METRIC_KEYS = [
    "primary_action_accuracy",
    "primary_macro_f1",
    "action_set_exact_match",
    "action_micro_f1",
    "action_macro_f1",
]


@dataclass(frozen=True)
class RunSpec:
    name: str
    display_name: str
    group: str


DEFAULT_RUNS = [
    RunSpec("base_qwen25_14b", "Qwen2.5-14B", "baseline"),
    RunSpec("sft_qwen25_14b", "Qwen2.5-14B + SFT", "baseline"),
    RunSpec("base_grpo_360", "Qwen2.5-14B + GRPO 360", "baseline"),
    RunSpec("sft_grpo_480", "Qwen2.5-14B + SFT + GRPO 480", "baseline"),
    RunSpec("sft_grpo_600", "Qwen2.5-14B + SFT + GRPO 600", "baseline"),
    RunSpec("sft_grpo_600_token_opd_20", "SFT + GRPO 600 + token OPD 20", "opd_negative"),
    RunSpec(
        "sft_grpo_600_hard_error_opd_lite_40",
        "SFT + GRPO 600 + hard-error OPD-lite 800/40",
        "opd_lite",
    ),
    RunSpec("hard_error_800_opd_lite_80", "SFT + GRPO 600 + hard-error OPD-lite 800/80", "opd_lite"),
    RunSpec("random_800_opd_lite_40", "SFT + GRPO 600 + random OPD-lite 800/40", "opd_lite"),
    RunSpec("random_1600_opd_lite_40", "SFT + GRPO 600 + random OPD-lite 1600/40", "opd_lite"),
    RunSpec("random_800_opd_lite_80", "SFT + GRPO 600 + random OPD-lite 800/80", "opd_lite"),
    RunSpec("sft_grpo_600_teamfight_120", "SFT + GRPO 600 + Team-Fight reward smoke", "negative_control"),
]


def read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def fmt_delta(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        sign = "+" if value >= 0 else ""
        return f"{sign}{value:.6f}"
    return str(value)


def metric(metrics: dict[str, Any] | None, key: str) -> float | None:
    if not metrics:
        return None
    value = metrics.get(key)
    return float(value) if isinstance(value, int | float) else None


def teamfight_recall(metrics: dict[str, Any] | None) -> float | None:
    if not metrics:
        return None
    value = metrics.get("primary_per_action", {}).get("Team Fight", {}).get("recall")
    return float(value) if isinstance(value, int | float) else None


def run_row(spec: RunSpec, metrics: dict[str, Any] | None, base_metrics: dict[str, Any] | None) -> dict[str, Any]:
    values = {key: metric(metrics, key) for key in METRIC_KEYS}
    base_values = {key: metric(base_metrics, key) for key in METRIC_KEYS}
    deltas = {
        key: (values[key] - base_values[key]) if values[key] is not None and base_values[key] is not None else None
        for key in METRIC_KEYS
    }
    tf_recall = teamfight_recall(metrics)
    base_tf_recall = teamfight_recall(base_metrics)
    return {
        "name": spec.name,
        "display_name": spec.display_name,
        "group": spec.group,
        "status": "done" if metrics else "pending",
        "num_rows": metrics.get("num_rows") if metrics else None,
        "valid_format_rate": metrics.get("valid_format_rate") if metrics else None,
        **values,
        "team_fight_primary_recall": tf_recall,
        "delta": {
            **deltas,
            "team_fight_primary_recall": (
                tf_recall - base_tf_recall
                if tf_recall is not None and base_tf_recall is not None
                else None
            ),
        },
    }


def action_delta_rows(
    candidate_name: str,
    candidate_metrics: dict[str, Any],
    base_metrics: dict[str, Any],
    kind: str,
) -> list[dict[str, Any]]:
    base_block = base_metrics.get(kind, {})
    cand_block = candidate_metrics.get(kind, {})
    rows = []
    for action, cand_values in cand_block.items():
        base_values = base_block.get(action, {})
        support = cand_values.get("support", base_values.get("support"))
        cand_recall = cand_values.get("recall")
        base_recall = base_values.get("recall")
        cand_f1 = cand_values.get("f1")
        base_f1 = base_values.get("f1")
        rows.append(
            {
                "run": candidate_name,
                "action": action,
                "kind": kind,
                "support": support,
                "recall": cand_recall,
                "recall_delta": (
                    float(cand_recall) - float(base_recall)
                    if isinstance(cand_recall, int | float) and isinstance(base_recall, int | float)
                    else None
                ),
                "f1": cand_f1,
                "f1_delta": (
                    float(cand_f1) - float(base_f1)
                    if isinstance(cand_f1, int | float) and isinstance(base_f1, int | float)
                    else None
                ),
            }
        )
    return rows


def top_confusions(metrics: dict[str, Any] | None, limit: int) -> list[dict[str, Any]]:
    if not metrics:
        return []
    rows = []
    for item in metrics.get("confusion", []):
        if item.get("target") == item.get("pred"):
            continue
        rows.append(item)
        if len(rows) >= limit:
            break
    return rows


def markdown_table(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    header = rows[0]
    aligns = ["---"] * len(header)
    return "\n".join(
        ["| " + " | ".join(header) + " |", "| " + " | ".join(aligns) + " |"]
        + ["| " + " | ".join(row) + " |" for row in rows[1:]]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize V4.6 TiG-aligned OPD results.")
    parser.add_argument("--eval_root", default="outputs/eval/v4_6_tig_aligned")
    parser.add_argument("--base_run", default="sft_grpo_600")
    parser.add_argument("--output_json", default="outputs/eval/v4_6_tig_aligned/opd_result_summary.json")
    parser.add_argument("--output_md", default="outputs/eval/v4_6_tig_aligned/opd_result_summary.md")
    parser.add_argument("--top_actions", type=int, default=8)
    args = parser.parse_args()

    eval_root = Path(args.eval_root)
    metrics_by_run = {
        spec.name: read_json(eval_root / spec.name / "final_metrics.json")
        for spec in DEFAULT_RUNS
    }
    base_metrics = metrics_by_run.get(args.base_run)
    summary_rows = [run_row(spec, metrics_by_run[spec.name], base_metrics) for spec in DEFAULT_RUNS]

    action_deltas: list[dict[str, Any]] = []
    for spec in DEFAULT_RUNS:
        if spec.name == args.base_run or spec.group not in {"opd_lite", "opd_negative"}:
            continue
        metrics = metrics_by_run[spec.name]
        if metrics and base_metrics:
            action_deltas.extend(action_delta_rows(spec.name, metrics, base_metrics, "primary_per_action"))
            action_deltas.extend(action_delta_rows(spec.name, metrics, base_metrics, "per_action"))

    result = {
        "eval_root": str(eval_root),
        "base_run": args.base_run,
        "runs": summary_rows,
        "action_deltas": action_deltas,
        "top_confusions": {
            spec.name: top_confusions(metrics_by_run[spec.name], 12)
            for spec in DEFAULT_RUNS
            if metrics_by_run[spec.name]
        },
    }

    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    out_md = Path(args.output_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# V4.6 TiG-Aligned OPD Result Summary", ""]
    lines.append(f"Baseline for deltas: `{args.base_run}`.")
    lines.append("")
    lines.append(
        markdown_table(
            [
                [
                    "Run",
                    "Status",
                    "Primary Acc",
                    "Delta",
                    "Macro F1",
                    "Delta",
                    "Exact Set",
                    "Action Micro F1",
                    "Action Macro F1",
                    "Team Fight Recall",
                    "Delta",
                ],
                *[
                    [
                        row["display_name"],
                        row["status"],
                        fmt(row["primary_action_accuracy"]),
                        fmt_delta(row["delta"]["primary_action_accuracy"]),
                        fmt(row["primary_macro_f1"]),
                        fmt_delta(row["delta"]["primary_macro_f1"]),
                        fmt(row["action_set_exact_match"]),
                        fmt(row["action_micro_f1"]),
                        fmt(row["action_macro_f1"]),
                        fmt(row["team_fight_primary_recall"]),
                        fmt_delta(row["delta"]["team_fight_primary_recall"]),
                    ]
                    for row in summary_rows
                ],
            ]
        )
    )

    done_opd = [
        row
        for row in summary_rows
        if row["status"] == "done" and row["group"] in {"opd_lite", "opd_negative"}
    ]
    if done_opd:
        best = max(done_opd, key=lambda row: row["primary_action_accuracy"] or -1)
        lines.extend(
            [
                "",
                "## Current Best",
                "",
                f"- primary accuracy: `{best['display_name']}` at `{fmt(best['primary_action_accuracy'])}`",
                f"- exact set: `{best['display_name']}` at `{fmt(best['action_set_exact_match'])}`",
                f"- action micro F1: `{best['display_name']}` at `{fmt(best['action_micro_f1'])}`",
                "",
            ]
        )

    primary_rows = [row for row in action_deltas if row["kind"] == "primary_per_action"]
    for title, key, reverse in [
        ("Largest Primary Recall Gains vs SFT + GRPO 600", "recall_delta", True),
        ("Largest Primary Recall Regressions vs SFT + GRPO 600", "recall_delta", False),
    ]:
        filtered = [row for row in primary_rows if row[key] is not None]
        filtered.sort(key=lambda row: row[key], reverse=reverse)
        selected = filtered[: args.top_actions]
        if not selected:
            continue
        lines.extend(["", f"## {title}", ""])
        lines.append(
            markdown_table(
                [
                    ["Run", "Action", "Support", "Recall", "Delta", "F1", "F1 Delta"],
                    *[
                        [
                            row["run"],
                            row["action"],
                            fmt(row["support"]),
                            fmt(row["recall"]),
                            fmt_delta(row["recall_delta"]),
                            fmt(row["f1"]),
                            fmt_delta(row["f1_delta"]),
                        ]
                        for row in selected
                    ],
                ]
            )
        )

    lines.extend(["", "## Top Confusions", ""])
    for spec in DEFAULT_RUNS:
        confusions = result["top_confusions"].get(spec.name)
        if not confusions:
            continue
        lines.append(f"### {spec.display_name}")
        lines.append("")
        lines.append(
            markdown_table(
                [
                    ["Target", "Pred", "Count"],
                    *[
                        [str(item.get("target")), str(item.get("pred")), str(item.get("count"))]
                        for item in confusions[:8]
                    ],
                ]
            )
        )
        lines.append("")

    out_md.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    print(out_json)
    print(out_md)


if __name__ == "__main__":
    main()
