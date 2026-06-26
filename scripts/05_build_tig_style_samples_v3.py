from __future__ import annotations

import argparse
import importlib.util
import json
from collections import Counter
from pathlib import Path
from typing import Any


def load_v2_module() -> Any:
    path = Path(__file__).with_name("04_build_tig_style_samples_v2.py")
    spec = importlib.util.spec_from_file_location("tig_v2_builder", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load v2 builder from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


v2 = load_v2_module()


def score_total(row: dict[str, Any]) -> int:
    return int(row.get("radiant_score") or 0) + int(row.get("dire_score") or 0)


def score_stomp_ratio(row: dict[str, Any]) -> float:
    total = max(1, score_total(row))
    diff = abs(int(row.get("radiant_score") or 0) - int(row.get("dire_score") or 0))
    return diff / total


def match_quality(row: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    duration = int(row.get("duration") or 0)
    teamfights = int(row.get("num_teamfights") or 0)
    objectives = int(row.get("num_objectives") or 0)
    stomp = score_stomp_ratio(row)
    total_score = score_total(row)

    reasons: list[str] = []
    if duration < args.min_duration:
        reasons.append("duration_too_short")
    if duration > args.max_duration:
        reasons.append("duration_too_long")
    if teamfights < args.min_teamfights_per_match:
        reasons.append("too_few_teamfights")
    if objectives < args.min_objectives_per_match:
        reasons.append("too_few_objectives")
    if total_score >= args.min_score_for_stomp and stomp >= args.max_stomp_ratio:
        reasons.append("score_stomp")

    quality = "medium"
    if not reasons:
        quality = "high"
    elif len(reasons) <= 1 and "score_stomp" not in reasons:
        quality = "medium"
    else:
        quality = "low"

    return {
        "quality": quality,
        "keep": not reasons if args.strict_match_filter else quality != "low",
        "drop_reasons": reasons,
        "duration": duration,
        "num_teamfights": teamfights,
        "num_objectives": objectives,
        "radiant_score": row.get("radiant_score"),
        "dire_score": row.get("dire_score"),
        "score_stomp_ratio": round(stomp, 4),
    }


def team_won(row: dict[str, Any]) -> bool:
    radiant_win = bool(row.get("radiant_win"))
    if row["team"] == "Radiant":
        return radiant_win
    return not radiant_win


def teamfight_success(row: dict[str, Any]) -> str:
    details = row.get("label_evidence", {}).get("details") or {}
    team = row.get("team")
    if team == "Radiant":
        team_deaths = int(details.get("radiant_deaths") or 0)
        enemy_deaths = int(details.get("dire_deaths") or 0)
        team_gold = int(details.get("radiant_gold_delta") or 0)
        enemy_gold = int(details.get("dire_gold_delta") or 0)
    else:
        team_deaths = int(details.get("dire_deaths") or 0)
        enemy_deaths = int(details.get("radiant_deaths") or 0)
        team_gold = int(details.get("dire_gold_delta") or 0)
        enemy_gold = int(details.get("radiant_gold_delta") or 0)

    if enemy_deaths > team_deaths or team_gold > enemy_gold + 250:
        return "success"
    if enemy_deaths == team_deaths and abs(team_gold - enemy_gold) <= 250:
        return "neutral"
    return "failed"


def farm_success(row: dict[str, Any]) -> str:
    stats = row.get("state", {}).get("team_stats", {})
    gold_delta = stats.get("recent_gold_delta")
    xp_delta = stats.get("recent_xp_delta")
    lh_delta = stats.get("recent_lh_delta")
    gold_delta = gold_delta if isinstance(gold_delta, (int, float)) else 0
    xp_delta = xp_delta if isinstance(xp_delta, (int, float)) else 0
    lh_delta = lh_delta if isinstance(lh_delta, (int, float)) else 0
    if gold_delta >= 1200 or xp_delta >= 1200 or lh_delta >= 12:
        return "weak_success"
    if gold_delta >= 400 or xp_delta >= 400:
        return "neutral"
    return "unknown"


def action_success(row: dict[str, Any]) -> str:
    action = row.get("primary_action")
    evidence = row.get("label_evidence", {})
    details = evidence.get("details") or {}
    team = row.get("team")

    if action == "Roshan":
        actor = details.get("actor")
        if actor in (None, team):
            return "success"
        return "failed"
    if isinstance(action, str) and action.startswith("Push"):
        owner = details.get("building_owner")
        if owner == v2.other_team(team):
            return "success"
        return "unknown"
    if isinstance(action, str) and action.startswith("Defend"):
        owner = details.get("building_owner")
        if owner == team:
            return "under_pressure"
        return "unknown"
    if action == "Team Fight":
        return teamfight_success(row)
    if action == "Pickoff":
        return "success"
    if action in {"Vision", "Rune"}:
        return "support_success"
    if action == "Farm":
        return farm_success(row)
    return "unknown"


def label_quality(row: dict[str, Any], match_info: dict[str, Any]) -> tuple[str, float, list[str]]:
    success = row["action_success"]
    won = row["team_won"]
    confidence = float(row.get("label_confidence") or 0.0)
    action = row.get("primary_action")
    reasons: list[str] = []

    if match_info["quality"] == "low":
        reasons.append("low_match_quality")
    if confidence < 0.45:
        reasons.append("low_label_confidence")

    quality = "medium"
    weight = 0.5

    if success == "failed":
        quality = "low"
        weight = 0.1
        reasons.append("failed_local_outcome")
    elif success == "under_pressure":
        quality = "medium"
        weight = 0.6 if won else 0.4
        reasons.append("defensive_pressure_not_success_proof")
    elif success == "neutral":
        quality = "medium"
        weight = 0.5
        reasons.append("neutral_local_outcome")
    elif success == "weak_success":
        quality = "medium"
        weight = 0.5
        reasons.append("weak_farm_success")
    elif success == "support_success":
        quality = "medium"
        weight = 0.65 if won else 0.5
        reasons.append("support_action")
    elif success == "success":
        if won or action in {"Roshan", "Pickoff"} or (isinstance(action, str) and action.startswith("Push")):
            quality = "high"
            weight = 1.0
        else:
            quality = "medium"
            weight = 0.7
            reasons.append("successful_local_action_from_losing_team")
    else:
        quality = "medium"
        weight = 0.4
        reasons.append("unknown_local_outcome")

    if confidence < 0.45:
        quality = "low"
        weight = min(weight, 0.1)
    elif confidence < 0.55 and quality == "high":
        quality = "medium"
        weight = min(weight, 0.7)
        reasons.append("moderate_label_confidence")

    if match_info["quality"] == "medium" and quality == "high":
        weight = min(weight, 0.8)
        reasons.append("medium_match_quality")

    return quality, round(weight, 3), reasons


def annotate_samples(samples: list[dict[str, Any]], match_info_by_id: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
    annotated = []
    for row in samples:
        match_id = int(row["match_id"])
        info = match_info_by_id[match_id]
        if isinstance(row.get("sample_id"), str):
            row["sample_id"] = row["sample_id"].replace("opendota_v2_", "opendota_v3_")
        row["dataset"] = "opendota_pro_tig_v3_filtered"
        row["team_won"] = team_won(row)
        row["team_result"] = "win" if row["team_won"] else "loss"
        row["match_quality"] = info["quality"]
        row["match_quality_details"] = info
        row["action_success"] = action_success(row)
        quality, weight, reasons = label_quality(row, info)
        row["label_quality"] = quality
        row["sample_weight"] = weight
        row["quality_reasons"] = reasons
        annotated.append(row)
    return annotated


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build quality-aware TiG-style OpenDota samples.")
    parser.add_argument("--dataset_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--action_space", default="configs/action_space_opendota_v2.yaml")
    parser.add_argument("--sample_interval", type=int, default=30)
    parser.add_argument("--future_window", type=int, default=120)
    parser.add_argument("--history_window", type=int, default=180)
    parser.add_argument("--delta_window", type=int, default=180)
    parser.add_argument("--start_time", type=int, default=300)
    parser.add_argument("--min_teamfight_deaths", type=int, default=2)
    parser.add_argument("--min_pickoff_kills", type=int, default=1)
    parser.add_argument("--max_secondary_actions", type=int, default=1)
    parser.add_argument("--min_confidence", type=float, default=0.0)
    parser.add_argument("--splits", default="train,test", help="Comma-separated split names to build.")
    parser.add_argument("--min_duration", type=int, default=1200)
    parser.add_argument("--max_duration", type=int, default=3600)
    parser.add_argument("--min_teamfights_per_match", type=int, default=4)
    parser.add_argument("--min_objectives_per_match", type=int, default=10)
    parser.add_argument("--max_stomp_ratio", type=float, default=0.60)
    parser.add_argument("--min_score_for_stomp", type=int, default=20)
    parser.add_argument("--strict_match_filter", action="store_true", help="Drop any match with any quality warning instead of only low-quality matches.")
    parser.add_argument("--write_positive_subset", action="store_true", default=True)
    return parser.parse_args()


def summarize_samples(samples: list[dict[str, Any]]) -> dict[str, Any]:
    primary = Counter(row["primary_action"] for row in samples)
    secondary = Counter(action for row in samples for action in row.get("secondary_actions", []))
    result = Counter(row["team_result"] for row in samples)
    match_quality_counts = Counter(row["match_quality"] for row in samples)
    label_quality_counts = Counter(row["label_quality"] for row in samples)
    action_success_counts = Counter(row["action_success"] for row in samples)
    return {
        "num_samples": len(samples),
        "primary_action_counts": dict(sorted(primary.items())),
        "secondary_action_counts": dict(sorted(secondary.items())),
        "team_result_counts": dict(sorted(result.items())),
        "match_quality_counts": dict(sorted(match_quality_counts.items())),
        "label_quality_counts": dict(sorted(label_quality_counts.items())),
        "action_success_counts": dict(sorted(action_success_counts.items())),
    }


def main() -> None:
    args = parse_args()
    dataset_dir = Path(args.dataset_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    action_names = v2.load_action_names(Path(args.action_space))

    split_names = [item.strip() for item in args.splits.split(",") if item.strip()]
    if not split_names:
        raise ValueError("--splits must contain at least one split name")

    for stale in output_dir.glob("sft_*.jsonl"):
        stale.unlink()

    summary: dict[str, Any] = {
        "dataset_dir": str(dataset_dir),
        "output_dir": str(output_dir),
        "action_names": action_names,
        "base_builder": "scripts/04_build_tig_style_samples_v2.py",
        "sample_interval": args.sample_interval,
        "future_window": args.future_window,
        "history_window": args.history_window,
        "delta_window": args.delta_window,
        "start_time": args.start_time,
        "min_teamfight_deaths": args.min_teamfight_deaths,
        "max_secondary_actions": args.max_secondary_actions,
        "match_filter": {
            "min_duration": args.min_duration,
            "max_duration": args.max_duration,
            "min_teamfights_per_match": args.min_teamfights_per_match,
            "min_objectives_per_match": args.min_objectives_per_match,
            "max_stomp_ratio": args.max_stomp_ratio,
            "min_score_for_stomp": args.min_score_for_stomp,
            "strict_match_filter": args.strict_match_filter,
        },
        "quality_policy": {
            "high": "successful local action with adequate confidence, especially from winning teams or objective conversion",
            "medium": "reasonable but weaker labels, including defensive pressure, support actions, neutral fights, and successful losing-team moves",
            "low": "failed local outcome, low confidence, or low match quality",
            "sample_weight": {"high": 1.0, "medium": "0.4-0.8", "low": 0.1},
        },
        "splits": {},
        "positive_subset": {},
        "dropped_matches": {},
        "total_samples": 0,
        "total_positive_samples": 0,
    }

    total_samples: list[dict[str, Any]] = []
    total_positive: list[dict[str, Any]] = []

    for split in split_names:
        rows = v2.read_jsonl(dataset_dir / "splits" / f"{split}.jsonl")
        if not rows:
            raise FileNotFoundError(f"No rows found for split {split!r} under {dataset_dir / 'splits'}")

        match_infos = {int(row["match_id"]): match_quality(row, args) for row in rows}
        keep_rows = [row for row in rows if match_infos[int(row["match_id"])]["keep"]]
        drop_rows = [row for row in rows if not match_infos[int(row["match_id"])]["keep"]]

        samples, _, _ = v2.build_split(
            split=split,
            rows=keep_rows,
            action_names=action_names,
            sample_interval=args.sample_interval,
            future_window=args.future_window,
            history_window=args.history_window,
            delta_window=args.delta_window,
            start_time=args.start_time,
            min_teamfight_deaths=args.min_teamfight_deaths,
            min_pickoff_kills=args.min_pickoff_kills,
            max_secondary_actions=args.max_secondary_actions,
            min_confidence=args.min_confidence,
        )
        annotated = annotate_samples(samples, match_infos)
        positive = [row for row in annotated if row["label_quality"] in {"high", "medium"}]

        v2.write_jsonl(output_dir / f"sft_{split}.jsonl", annotated)
        if args.write_positive_subset:
            v2.write_jsonl(output_dir / f"sft_{split}_positive.jsonl", positive)

        split_summary = summarize_samples(annotated)
        split_summary["num_matches_input"] = len(rows)
        split_summary["num_matches_kept"] = len(keep_rows)
        split_summary["num_matches_dropped"] = len(drop_rows)
        summary["splits"][split] = split_summary
        summary["positive_subset"][split] = summarize_samples(positive)
        summary["dropped_matches"][split] = [
            {
                "match_id": row["match_id"],
                "quality": match_infos[int(row["match_id"])]["quality"],
                "drop_reasons": match_infos[int(row["match_id"])]["drop_reasons"],
                "duration": match_infos[int(row["match_id"])]["duration"],
                "num_teamfights": match_infos[int(row["match_id"])]["num_teamfights"],
                "num_objectives": match_infos[int(row["match_id"])]["num_objectives"],
                "radiant_score": row.get("radiant_score"),
                "dire_score": row.get("dire_score"),
                "score_stomp_ratio": match_infos[int(row["match_id"])]["score_stomp_ratio"],
            }
            for row in drop_rows
        ]
        total_samples.extend(annotated)
        total_positive.extend(positive)

    summary["total_samples"] = len(total_samples)
    summary["total_positive_samples"] = len(total_positive)
    summary["totals"] = summarize_samples(total_samples)
    summary["positive_totals"] = summarize_samples(total_positive)
    (output_dir / "build_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
