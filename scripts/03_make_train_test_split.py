from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rewrite a frozen OpenDota dataset split to train/test only.")
    parser.add_argument("--dataset_dir", required=True)
    parser.add_argument("--test_ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_dir = Path(args.dataset_dir)
    manifest_path = dataset_dir / "manifest.jsonl"
    rows = read_jsonl(manifest_path)
    if not rows:
        raise ValueError(f"No rows found in {manifest_path}")
    if not 0 < args.test_ratio < 1:
        raise ValueError("--test_ratio must be between 0 and 1")

    shuffled = list(rows)
    random.Random(args.seed).shuffle(shuffled)
    n_test = max(1, round(len(shuffled) * args.test_ratio))
    test_rows = shuffled[:n_test]
    train_rows = shuffled[n_test:]

    split_dir = dataset_dir / "splits"
    for stale in split_dir.glob("*"):
        if stale.is_file():
            stale.unlink()

    splits = {"train": train_rows, "test": test_rows}
    for split, split_rows in splits.items():
        write_jsonl(split_dir / f"{split}.jsonl", split_rows)
        with (split_dir / f"{split}_ids.txt").open("w", encoding="utf-8") as f:
            for row in split_rows:
                f.write(f"{row['match_id']}\n")

    summary_path = dataset_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    summary["split_counts"] = {"train": len(train_rows), "test": len(test_rows)}
    summary["split_seed"] = args.seed
    summary["test_ratio"] = args.test_ratio
    summary["split_protocol"] = "train_test_only"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
