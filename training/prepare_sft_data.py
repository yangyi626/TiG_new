from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from action_utils import prompt_from_row, read_jsonl, target_text_from_row, write_jsonl


def convert_row(row: dict[str, Any], output_format: str) -> dict[str, Any]:
    prompt = prompt_from_row(row)
    target = target_text_from_row(row)
    base = {
        "sample_id": row.get("sample_id"),
        "primary_action": row.get("primary_action"),
        "secondary_actions": row.get("secondary_actions", []),
        "label_quality": row.get("label_quality"),
        "sample_weight": row.get("sample_weight", 1.0),
    }
    if output_format == "messages":
        return {
            **base,
            "messages": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": target},
            ],
        }
    if output_format == "prompt_completion":
        return {
            **base,
            "prompt": prompt,
            "completion": target,
        }
    raise ValueError(f"Unsupported output format: {output_format}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert TiG JSONL rows into SFT-friendly JSONL.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--format", choices=["messages", "prompt_completion"], default="messages")
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_jsonl(args.input)
    if args.limit is not None:
        rows = rows[: args.limit]
    out_rows = [convert_row(row, args.format) for row in rows]
    write_jsonl(args.output, out_rows)
    print(f"wrote {len(out_rows)} rows to {Path(args.output)}")


if __name__ == "__main__":
    main()
