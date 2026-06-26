from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def row_key(row: dict[str, Any]) -> str:
    return str(row.get("source_sample_id") or row.get("sample_id") or f"{row.get('match_id')}:{row.get('t')}:{row.get('team')}")


def merge_split(output_dir: Path, split: str, num_shards: int) -> list[dict[str, Any]]:
    selected_path = output_dir / f"selected_{split}.jsonl"
    if not selected_path.exists():
        # Reuse selected files from the baseline sibling when the enriched builder was run directly in shard mode.
        baseline = Path(str(output_dir).replace("_llm_semantic", "_baseline"))
        selected_path = baseline / f"selected_{split}.jsonl"
    selected = read_jsonl(selected_path)
    order = {row_key(row): idx for idx, row in enumerate(selected)}
    merged_by_key: dict[str, dict[str, Any]] = {}
    for shard_id in range(num_shards):
        path = output_dir / "shards" / f"{split}_shard_{shard_id:02d}_of_{num_shards:02d}.jsonl"
        if not path.exists():
            raise FileNotFoundError(path)
        for row in read_jsonl(path):
            merged_by_key[row_key(row)] = row
    missing = [key for key in order if key not in merged_by_key]
    if missing:
        raise RuntimeError(f"{split}: missing {len(missing)} rows, first={missing[:3]}")
    merged = sorted(merged_by_key.values(), key=lambda row: order[row_key(row)])
    return merged


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge V4.2-mini LLM semantic shard files.")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--num_shards", type=int, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train = merge_split(args.output_dir, "train", args.num_shards)
    val = merge_split(args.output_dir, "val", args.num_shards)
    test = merge_split(args.output_dir, "test", args.num_shards)
    write_jsonl(args.output_dir / "sft_train_balanced.jsonl", train)
    write_jsonl(args.output_dir / "sft_train_positive.jsonl", train)
    write_jsonl(args.output_dir / "sft_val_positive.jsonl", val)
    write_jsonl(args.output_dir / "sft_val.jsonl", val)
    write_jsonl(args.output_dir / "sft_test_positive.jsonl", test)
    write_jsonl(args.output_dir / "sft_test.jsonl", test)
    summary = {
        "dataset": "opendota_pro_tig_v4_2_mini500_llm_semantic",
        "num_shards": args.num_shards,
        "splits": {
            "train": len(train),
            "val": len(val),
            "test": len(test),
        },
    }
    (args.output_dir / "merge_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
