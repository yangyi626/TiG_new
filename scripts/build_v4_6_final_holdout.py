from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


v4 = load_module("tig_v4_builder", ROOT / "scripts" / "06_build_tig_style_samples_v4.py")
v43 = load_module("tig_v43_builder", ROOT / "scripts" / "09_build_v4_3_tig_rich_state.py")
v45 = load_module("tig_v45_builder", ROOT / "scripts" / "12_build_v4_5_decision_features.py")
v46 = load_module("tig_v46_builder", ROOT / "scripts" / "13_build_v4_6_tig_aligned.py")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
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


def v4_args(args: argparse.Namespace) -> argparse.Namespace:
    out = SimpleNamespace(
        action_space=str(args.action_space),
        sample_interval=60,
        future_window=120,
        history_window=180,
        delta_window=180,
        start_time=300,
        min_teamfight_deaths=3,
        high_conf_teamfight_deaths=4,
        max_secondary_actions=args.max_secondary_actions,
        min_confidence=0.0,
        min_label_confidence=0.38,
        high_label_confidence=0.62,
        allow_support_primary=True,
        allow_medium_matches=args.allow_medium_matches,
        demote_late_runes=True,
        max_primary_rune_time=15 * 60,
        pickoff_cluster_window=25,
        max_pickoff_cluster_deaths=2,
        max_pickoff_team_kills=2,
        pickoff_teamfight_margin=20,
        pickoff_exclude_teamfight_deaths=2,
        pickoff_objective_margin=35,
        min_duration=1200,
        max_duration=3300,
        min_teamfights_per_match=4,
        min_objectives_per_match=10,
        max_stomp_ratio=0.55,
        min_score_for_stomp=20,
        max_total_barracks_lost=4,
        stomp_state_after_time=20 * 60,
        max_abs_gold_advantage=18000,
        drop_ancient_samples=True,
        val_ratio=0.0,
        min_val_matches=0,
        balance_target_per_action=0,
        min_upsample_action_count=40,
        seed=args.seed,
    )
    out.strict_match_filter = not out.allow_medium_matches
    return out


def v45_args(args: argparse.Namespace) -> argparse.Namespace:
    return SimpleNamespace(
        max_secondary_actions=args.max_secondary_actions,
        balance_per_action=0,
        seed=args.seed,
        allow_support_primary=False,
        min_support_primary_confidence=0.48,
        min_secondary_confidence=0.34,
        current_tower_window=75,
        current_barracks_window=120,
        current_roshan_window=120,
        current_fight_window=60,
        current_teamfight_deaths=2,
        current_teamfight_kill_cluster=3,
        min_roshan_time=900,
        lane_gold_threshold=2000,
        lane_xp_threshold=3000,
        lane_kill_diff_threshold=1,
        base_gold_threshold=2500,
        base_xp_threshold=4000,
        roshan_gold_threshold=6000,
        roshan_xp_threshold=8500,
        roshan_kill_diff_threshold=2,
        fight_blocks_roshan_confidence=0.62,
        current_roshan_priority=76,
        tokenizer_model="",
        token_check_rows=0,
    )


def used_match_ids(data_dir: Path) -> set[int]:
    ids: set[int] = set()
    for name in ("sft_train.jsonl", "sft_val.jsonl", "sft_test.jsonl"):
        for row in read_jsonl(data_dir / name):
            ids.add(int(row["match_id"]))
    return ids


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "rows": len(rows),
        "unique_sample_ids": len({row.get("sample_id") for row in rows}),
        "unique_match_ids": len({int(row["match_id"]) for row in rows}) if rows else 0,
        "primary_action_counts": dict(sorted(Counter(row.get("primary_action") for row in rows).items())),
        "secondary_action_counts": dict(
            sorted(Counter(action for row in rows for action in row.get("secondary_actions") or []).items())
        ),
        "label_quality_counts": dict(sorted(Counter(row.get("label_quality") for row in rows).items())),
    }


def output_rows_with_split(rows: list[dict[str, Any]], split: str) -> list[dict[str, Any]]:
    out = []
    for row in rows:
        copied = dict(row)
        copied["split"] = split
        out.append(copied)
    return out


def assert_no_overlap(holdout: list[dict[str, Any]], reference_dir: Path) -> dict[str, Any]:
    holdout_ids = {int(row["match_id"]) for row in holdout}
    used_ids = used_match_ids(reference_dir)
    overlap = sorted(holdout_ids & used_ids)
    if overlap:
        raise ValueError(f"holdout match_id overlap with reference V4.6 data: {overlap[:20]}")
    sample_ids = {str(row["sample_id"]) for row in holdout}
    reference_samples: set[str] = set()
    for name in (
        "sft_train.jsonl",
        "sft_val.jsonl",
        "sft_test.jsonl",
        "sft_train_positive.jsonl",
        "sft_val_positive.jsonl",
        "sft_test_positive.jsonl",
    ):
        for row in read_jsonl(reference_dir / name):
            reference_samples.add(str(row["sample_id"]))
    sample_overlap = sorted(sample_ids & reference_samples)
    if sample_overlap:
        raise ValueError(f"holdout sample_id overlap with reference V4.6 data: {sample_overlap[:20]}")
    return {
        "reference_match_ids": len(used_ids),
        "holdout_match_ids": len(holdout_ids),
        "match_id_overlap": overlap,
        "sample_id_overlap": sample_overlap,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a V4.6 final holdout from raw OpenDota matches unused by V4.6 train/val/test.")
    parser.add_argument("--raw_dataset_dir", type=Path, default=Path("data_opendota/opendota_pro_200"))
    parser.add_argument("--reference_v4_6_dir", type=Path, default=Path("data_tig/opendota_pro_200_tig_v4_6_tig_aligned"))
    parser.add_argument("--output_dir", type=Path, default=Path("data_tig/opendota_pro_200_tig_v4_6_final_holdout"))
    parser.add_argument("--action_space", type=Path, default=Path("configs/action_space_opendota_v2.yaml"))
    parser.add_argument("--max_matches", type=int, default=0, help="0 means use all unused manifest matches.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_secondary_actions", type=int, default=1)
    parser.add_argument("--allow_medium_matches", action="store_true", help="Keep medium-quality matches in the holdout set.")
    parser.add_argument("--keep_intermediate", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    intermediate = args.output_dir / "intermediate"
    if intermediate.exists():
        shutil.rmtree(intermediate)
    for stale in args.output_dir.glob("sft_*.jsonl"):
        stale.unlink()

    action_names = v4.v2.load_action_names(args.action_space)
    manifest_rows = read_jsonl(args.raw_dataset_dir / "manifest.jsonl")
    used_ids = used_match_ids(args.reference_v4_6_dir)
    unused_rows = [row for row in manifest_rows if int(row["match_id"]) not in used_ids]
    unused_rows = sorted(unused_rows, key=lambda row: int(row["match_id"]))
    if args.max_matches > 0:
        unused_rows = unused_rows[: args.max_matches]
    if not unused_rows:
        raise ValueError("No unused manifest matches available for holdout.")

    raw_split_dir = intermediate / "raw_unused_manifest" / "splits"
    raw_split_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(raw_split_dir / "test.jsonl", unused_rows)

    build_args_v4 = v4_args(args)
    keep_rows = []
    drop_rows = []
    match_infos: dict[int, dict[str, Any]] = {}
    for row in unused_rows:
        info = v4.v3.match_quality(row, build_args_v4)
        match_id = int(row["match_id"])
        match_infos[match_id] = info
        if info["keep"]:
            keep_rows.append(row)
        else:
            drop_rows.append(row)

    v4_samples = v4.build_split(split="final_holdout", rows=keep_rows, action_names=action_names, args=build_args_v4)
    v4_annotated = v4.annotate_samples(v4_samples, match_infos, build_args_v4)
    v4_positive = [
        row
        for row in v4_annotated
        if row.get("sample_keep") and row.get("label_quality") in {"high", "medium"}
    ]

    v43_all = [v43.transform_row(row, action_names, args.max_secondary_actions) for row in v4_annotated]
    v43_positive = [v43.transform_row(row, action_names, args.max_secondary_actions) for row in v4_positive]

    build_args_v45 = v45_args(args)
    v45_all = [v45.transform_row(row, action_names, build_args_v45) for row in v43_all]
    v45_positive = [
        row
        for row in (v45.transform_row(row, action_names, build_args_v45) for row in v43_positive)
        if row.get("sample_keep") and row.get("label_quality") in {"high", "medium"}
    ]

    v46_all = output_rows_with_split(
        [v46.transform_row(row, action_names, args.max_secondary_actions) for row in v45_all],
        "final_holdout",
    )
    v46_positive = output_rows_with_split(
        [v46.transform_row(row, action_names, args.max_secondary_actions) for row in v45_positive],
        "final_holdout",
    )

    overlap = assert_no_overlap(v46_all, args.reference_v4_6_dir)

    write_jsonl(args.output_dir / "sft_final_holdout.jsonl", v46_all)
    write_jsonl(args.output_dir / "sft_final_holdout_positive.jsonl", v46_positive)

    if args.keep_intermediate:
        write_jsonl(intermediate / "v4" / "sft_final_holdout.jsonl", v4_annotated)
        write_jsonl(intermediate / "v4" / "sft_final_holdout_positive.jsonl", v4_positive)
        write_jsonl(intermediate / "v4_3" / "sft_final_holdout.jsonl", v43_all)
        write_jsonl(intermediate / "v4_3" / "sft_final_holdout_positive.jsonl", v43_positive)
        write_jsonl(intermediate / "v4_5" / "sft_final_holdout.jsonl", v45_all)
        write_jsonl(intermediate / "v4_5" / "sft_final_holdout_positive.jsonl", v45_positive)
    elif intermediate.exists():
        shutil.rmtree(intermediate)

    summary = {
        "raw_dataset_dir": str(args.raw_dataset_dir),
        "reference_v4_6_dir": str(args.reference_v4_6_dir),
        "output_dir": str(args.output_dir),
        "action_names": action_names,
        "policy": {
            "name": "V4.6 final holdout",
            "source_matches": "manifest match_ids absent from V4.6 train/val/test",
            "builder_chain": [
                "06_build_tig_style_samples_v4.build_split/annotate_samples",
                "09_build_v4_3_tig_rich_state.transform_row",
                "12_build_v4_5_decision_features.transform_row",
                "13_build_v4_6_tig_aligned.transform_row",
            ],
        },
        "selection": {
            "manifest_matches": len(manifest_rows),
            "reference_used_match_ids": len(used_ids),
            "unused_manifest_matches_selected": len(unused_rows),
            "allow_medium_matches": args.allow_medium_matches,
            "unused_match_ids": [int(row["match_id"]) for row in unused_rows],
            "num_matches_kept_by_quality": len(keep_rows),
            "num_matches_dropped_by_quality": len(drop_rows),
            "kept_match_ids": [int(row["match_id"]) for row in keep_rows],
            "dropped_matches": [
                {
                    "match_id": int(row["match_id"]),
                    "quality": match_infos[int(row["match_id"])]["quality"],
                    "drop_reasons": match_infos[int(row["match_id"])]["drop_reasons"],
                    "duration": match_infos[int(row["match_id"])]["duration"],
                    "num_teamfights": match_infos[int(row["match_id"])]["num_teamfights"],
                    "num_objectives": match_infos[int(row["match_id"])]["num_objectives"],
                }
                for row in drop_rows
            ],
        },
        "files": {
            "final_holdout": {
                "path": str(args.output_dir / "sft_final_holdout.jsonl"),
                **summarize(v46_all),
            },
            "final_holdout_positive": {
                "path": str(args.output_dir / "sft_final_holdout_positive.jsonl"),
                **summarize(v46_positive),
            },
        },
        "overlap_check": overlap,
        "forbidden_prompt_hits": v46.forbidden_prompt_hits({"final_holdout": v46_all, "final_holdout_positive": v46_positive}),
    }
    (args.output_dir / "build_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
