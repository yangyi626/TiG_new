from __future__ import annotations

import argparse
import copy
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import yaml


FORBIDDEN_PROMPT_PATTERNS = [
    "decision_features",
    "decision_hints",
    "boundary_rules",
    "suggested_action_if_strong",
    "all_clean_label_candidates",
    "all_label_candidates",
    "label_evidence",
    "label_evidence_clean",
    "future_summary",
]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def clean_none(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: clean_none(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [clean_none(v) for v in value]
    return value


def load_action_names(path: Path) -> list[str]:
    with path.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return [str(item["name"]) for item in cfg["actions"]]


def target_text_from_row(row: dict[str, Any]) -> str:
    messages = row.get("messages")
    if isinstance(messages, list):
        for message in reversed(messages):
            if message.get("role") == "assistant":
                return str(message.get("content", ""))
    primary = str(row.get("primary_action") or "")
    secondary = [str(action) for action in row.get("secondary_actions") or []]
    actions = ", ".join([primary] + secondary)
    return f"<think>The selected macro action is {actions} based on the visible game state.</think>\n<answer>{actions}</answer>"


def sanitize_rich_state(row: dict[str, Any]) -> dict[str, Any]:
    rich = copy.deepcopy(row.get("tig_rich_state") or {})
    if not isinstance(rich, dict):
        rich = {}

    rich.pop("decision_features", None)
    rich.pop("decision_hints", None)

    # Keep TiG-style game facts, but mark this prompt as intentionally free of
    # action-suggesting decision features.
    rich["input_policy"] = {
        "visible_state_only": True,
        "finite_action_space_is_provided_outside_state": True,
        "no_label_metadata_in_prompt": True,
        "no_action_hint_features": True,
    }
    return clean_none(rich)


def build_prompt(rich_state: dict[str, Any], action_names: list[str], max_secondary: int) -> str:
    state_json = json.dumps(rich_state, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return (
        "You are a Dota 2 macro-strategy policy model. Given the current visible game state JSON, "
        "choose the best macro action for the perspective team.\n\n"
        "# Current game state\n"
        f"<game_state>\n{state_json}\n</game_state>\n\n"
        "# Thinking focus\n"
        "Consider economy, hero development, lane and tower state, base pressure, recent objectives, "
        "recent fights, recent kills, vision/rune activity, Roshan timing, and overlapping macro priorities.\n\n"
        "# Valid actions\n"
        f"<action_candidates>\n{', '.join(action_names)}\n</action_candidates>\n\n"
        "# Output format\n"
        f"Return a concise <think> with at most 2 sentences, then <answer> with 1-{max_secondary + 1} "
        "comma-separated actions from the valid list. The first action is the primary action."
    )


def transform_row(row: dict[str, Any], action_names: list[str], max_secondary: int) -> dict[str, Any]:
    out = dict(row)
    for key in (
        "future_summary",
        "label_evidence",
        "label_evidence_clean",
        "all_label_candidates",
        "all_clean_label_candidates",
        "v4_5_policy",
    ):
        out.pop(key, None)

    rich = sanitize_rich_state(row)
    prompt = build_prompt(rich, action_names, max_secondary)
    target = target_text_from_row(row)

    out["dataset"] = "opendota_pro_tig_v4_6_tig_aligned"
    out["v4_6_policy"] = {
        "reference": "TiG-aligned visible-state prompt derived from V4.5 current/recent labels.",
        "source_dataset": row.get("dataset"),
        "label_policy": "Preserve V4.5 current/recent visible-state primary and secondary action labels.",
        "prompt_policy": [
            "Remove decision_features and decision_hints from prompt-visible game_state.",
            "Remove label evidence and candidate-label metadata from output rows.",
            "Keep structured visible game-state facts and finite action candidates.",
        ],
    }
    out["tig_rich_state"] = rich
    out["prompt"] = prompt
    out["messages"] = [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": target},
    ]
    return out


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "rows": len(rows),
        "unique_sample_ids": len({row.get("sample_id") for row in rows}),
        "unique_match_ids": len({row.get("match_id") for row in rows}),
        "primary_action_counts": dict(sorted(Counter(row.get("primary_action") for row in rows).items())),
        "secondary_action_counts": dict(
            sorted(Counter(action for row in rows for action in row.get("secondary_actions") or []).items())
        ),
        "label_quality_counts": dict(sorted(Counter(row.get("label_quality") for row in rows).items())),
    }


def prompt_text(row: dict[str, Any]) -> str:
    return str(row.get("prompt") or "")


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def split_overlap(rows_by_key: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    pairs = [
        ("train_positive", "val_positive"),
        ("train_positive", "test_positive"),
        ("train_balanced", "val_positive"),
        ("train_balanced", "test_positive"),
        ("val_positive", "test_positive"),
        ("train", "val"),
        ("train", "test"),
        ("val", "test"),
    ]
    out: dict[str, Any] = {}
    for left, right in pairs:
        if left not in rows_by_key or right not in rows_by_key:
            continue
        l_rows = rows_by_key[left]
        r_rows = rows_by_key[right]
        sample_l = {row.get("sample_id") for row in l_rows}
        sample_r = {row.get("sample_id") for row in r_rows}
        match_l = {row.get("match_id") for row in l_rows}
        match_r = {row.get("match_id") for row in r_rows}
        prompt_l = {sha(prompt_text(row)) for row in l_rows}
        prompt_r = {sha(prompt_text(row)) for row in r_rows}
        out[f"{left}__{right}"] = {
            "sample_id_overlap": len(sample_l & sample_r),
            "match_id_overlap": len(match_l & match_r),
            "prompt_hash_overlap": len(prompt_l & prompt_r),
        }
    return out


def forbidden_prompt_hits(rows_by_key: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, int]]:
    hits: dict[str, dict[str, int]] = {}
    for key, rows in rows_by_key.items():
        counts = {pattern: 0 for pattern in FORBIDDEN_PROMPT_PATTERNS}
        for row in rows:
            text = prompt_text(row)
            for pattern in FORBIDDEN_PROMPT_PATTERNS:
                if pattern in text:
                    counts[pattern] += 1
        hits[key] = counts
    return hits


def token_stats(path: Path, model_name_or_path: str, max_rows: int) -> dict[str, Any]:
    if not model_name_or_path or max_rows == 0:
        return {}
    from transformers import AutoTokenizer

    rows = read_jsonl(path)
    if max_rows > 0:
        rows = rows[:max_rows]
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True, use_fast=False)
    values = []
    for row in rows:
        text = tokenizer.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=False)
        values.append(len(tokenizer(text, add_special_tokens=False)["input_ids"]))
    values.sort()
    if not values:
        return {"rows": 0}
    return {
        "rows": len(values),
        "min": values[0],
        "median": values[len(values) // 2],
        "p95": values[int(0.95 * (len(values) - 1))],
        "max": values[-1],
        "over_4096": sum(v > 4096 for v in values),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build V4.6 TiG-aligned data from V4.5 current-intent labels.")
    parser.add_argument("--input_dir", type=Path, default=Path("data_tig/opendota_pro_200_tig_v4_5_decision_features"))
    parser.add_argument("--output_dir", type=Path, default=Path("data_tig/opendota_pro_200_tig_v4_6_tig_aligned"))
    parser.add_argument("--action_space", type=Path, default=Path("configs/action_space_opendota_v2.yaml"))
    parser.add_argument("--max_secondary_actions", type=int, default=1)
    parser.add_argument("--tokenizer_model", default="")
    parser.add_argument("--token_check_rows", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    action_names = load_action_names(args.action_space)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for stale in args.output_dir.glob("sft_*.jsonl"):
        stale.unlink()

    file_map = {
        "train_balanced": "sft_train_balanced.jsonl",
        "train_positive": "sft_train_positive.jsonl",
        "val_positive": "sft_val_positive.jsonl",
        "test_positive": "sft_test_positive.jsonl",
        "train": "sft_train.jsonl",
        "val": "sft_val.jsonl",
        "test": "sft_test.jsonl",
    }

    transformed: dict[str, list[dict[str, Any]]] = {}
    summary: dict[str, Any] = {
        "input_dir": str(args.input_dir),
        "output_dir": str(args.output_dir),
        "action_names": action_names,
        "policy": {
            "name": "V4.6-TiG-aligned",
            "source": "V4.5 labels with prompt-visible decision shortcuts removed.",
            "removed_prompt_fields": [
                "decision_features",
                "decision_hints",
                "boundary_rules",
                "suggested_action_if_strong",
                "label evidence and candidate metadata",
            ],
        },
        "files": {},
        "forbidden_prompt_hits": {},
        "split_overlap": {},
        "token_stats": {},
    }

    for key, name in file_map.items():
        src = args.input_dir / name
        if not src.exists():
            continue
        rows = [transform_row(row, action_names, args.max_secondary_actions) for row in read_jsonl(src)]
        transformed[key] = rows
        dst = args.output_dir / name
        write_jsonl(dst, rows)
        summary["files"][key] = {"source": str(src), "path": str(dst), **summarize(rows)}
        if args.tokenizer_model and args.token_check_rows != 0:
            summary["token_stats"][key] = token_stats(dst, args.tokenizer_model, args.token_check_rows)

    summary["forbidden_prompt_hits"] = forbidden_prompt_hits(transformed)
    summary["split_overlap"] = split_overlap(transformed)
    (args.output_dir / "build_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
