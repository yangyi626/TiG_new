from __future__ import annotations

import argparse
import importlib.util
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def load_v3_module() -> Any:
    path = Path(__file__).with_name("05_build_tig_style_samples_v3.py")
    spec = importlib.util.spec_from_file_location("tig_v3_builder", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load v3 builder from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


v3 = load_v3_module()
v2 = v3.v2

TEAMS = v2.TEAMS
CORE_ACTIONS = {
    "Roshan",
    "Push Top Tower",
    "Push Mid Tower",
    "Push Bot Tower",
    "Push Barracks",
    "Push Ancient",
    "Defend Top Tower",
    "Defend Mid Tower",
    "Defend Bot Tower",
    "Defend Barracks",
    "Defend Ancient",
    "Team Fight",
    "Pickoff",
}
SUPPORT_ACTIONS = {"Vision", "Rune"}
FALLBACK_ACTIONS = {"Farm"}
DROP_PRIMARY_ACTIONS = {"Push Ancient", "Defend Ancient"}

ACTION_PRIORITY = {
    "Defend Ancient": 100,
    "Push Ancient": 98,
    "Defend Barracks": 92,
    "Push Barracks": 90,
    "Roshan": 84,
    "Team Fight": 80,
    "Defend Mid Tower": 74,
    "Defend Top Tower": 72,
    "Defend Bot Tower": 72,
    "Push Mid Tower": 68,
    "Push Top Tower": 66,
    "Push Bot Tower": 66,
    "Pickoff": 58,
    "Vision": 32,
    "Rune": 26,
    "Farm": 8,
}

ACTION_FILL_WINDOWS = {
    "Defend Ancient": 120,
    "Push Ancient": 120,
    "Defend Barracks": 120,
    "Push Barracks": 120,
    "Roshan": 120,
    "Team Fight": 75,
    "Defend Mid Tower": 90,
    "Defend Top Tower": 90,
    "Defend Bot Tower": 90,
    "Push Mid Tower": 90,
    "Push Top Tower": 90,
    "Push Bot Tower": 90,
    "Pickoff": 35,
    "Vision": 35,
    "Rune": 30,
}


def compact_event(event: dict[str, Any]) -> dict[str, Any]:
    keep = {
        "time",
        "action",
        "source",
        "team",
        "priority",
        "event_time",
        "fill_start",
        "fill_window",
        "confidence",
        "description",
    }
    out = {key: event[key] for key in keep if key in event}
    if "details" in event:
        out["details"] = event["details"]
    return out


def add_candidate(
    bucket: dict[int, list[dict[str, Any]]],
    *,
    action: str,
    event_time: int,
    sample_times: list[int],
    source: str,
    team: str,
    description: str,
    details: dict[str, Any] | None = None,
    fill_window: int | None = None,
    confidence: float | None = None,
) -> None:
    if action not in ACTION_PRIORITY:
        return
    window = ACTION_FILL_WINDOWS.get(action, 0) if fill_window is None else fill_window
    fill_start = max(0, event_time - window)
    base_confidence = confidence if confidence is not None else min(0.98, 0.55 + ACTION_PRIORITY[action] / 200)
    for t in sample_times:
        if not (fill_start <= t <= event_time):
            continue
        distance = max(0, event_time - t)
        decay = 0.0 if window <= 0 else 0.2 * (distance / window)
        item = {
            "time": t,
            "action": action,
            "source": source,
            "team": team,
            "priority": ACTION_PRIORITY[action],
            "event_time": event_time,
            "fill_start": fill_start,
            "fill_window": window,
            "confidence": round(max(0.1, base_confidence - decay), 3),
            "description": description,
        }
        if details:
            item["details"] = details
        bucket[t].append(item)


def all_kill_events(match: dict[str, Any], start: int, end: int) -> list[dict[str, Any]]:
    rows = []
    for team in TEAMS:
        for item in v2.team_recent_kill_events(match, team, start, end):
            copied = dict(item)
            copied["team"] = team
            rows.append(copied)
    return sorted(rows, key=lambda x: x["time"])


def overlaps_teamfight(teamfights: list[dict[str, Any]], event_time: int, min_deaths: int, margin: int) -> bool:
    return any(
        tf["deaths"] >= min_deaths and tf["start"] - margin <= event_time <= tf["end"] + margin
        for tf in teamfights
    )


def near_objective(objectives: list[dict[str, Any]], event_time: int, margin: int) -> bool:
    relevant = {"tower", "barracks", "ancient", "building", "roshan"}
    return any(abs(obj["_time"] - event_time) <= margin and obj["_kind"] in relevant for obj in objectives)


def is_strict_pickoff(
    *,
    match: dict[str, Any],
    team: str,
    event_time: int,
    objectives: list[dict[str, Any]],
    teamfights: list[dict[str, Any]],
    args: argparse.Namespace,
) -> bool:
    if overlaps_teamfight(teamfights, event_time, args.pickoff_exclude_teamfight_deaths, args.pickoff_teamfight_margin):
        return False
    if near_objective(objectives, event_time, args.pickoff_objective_margin):
        return False
    kills = all_kill_events(match, event_time - args.pickoff_cluster_window, event_time + args.pickoff_cluster_window + 1)
    team_kills = [item for item in kills if item.get("team") == team]
    enemy_kills = [item for item in kills if item.get("team") == v2.other_team(team)]
    if len(kills) > args.max_pickoff_cluster_deaths:
        return False
    if len(team_kills) > args.max_pickoff_team_kills:
        return False
    if enemy_kills:
        return False
    return True


def build_label_candidates(
    *,
    match: dict[str, Any],
    team: str,
    sample_times: list[int],
    objectives: list[dict[str, Any]],
    teamfights: list[dict[str, Any]],
    args: argparse.Namespace,
) -> dict[int, list[dict[str, Any]]]:
    bucket: dict[int, list[dict[str, Any]]] = defaultdict(list)

    for obj in objectives:
        event_time = obj["_time"]
        if event_time < 0:
            continue
        if obj["_kind"] == "roshan":
            actor = obj.get("_actor")
            if actor == team:
                add_candidate(
                    bucket,
                    action="Roshan",
                    event_time=event_time,
                    sample_times=sample_times,
                    source="future_roshan",
                    team=team,
                    description=obj["_description"],
                    details=v2.compact_objective(obj),
                    confidence=0.88,
                )
            continue

        action = v2.action_from_building(team, obj)
        if action is None:
            continue
        add_candidate(
            bucket,
            action=action,
            event_time=event_time,
            sample_times=sample_times,
            source="future_building_kill",
            team=team,
            description=obj["_description"],
            details=v2.compact_objective(obj),
        )

    for tf in teamfights:
        if tf["deaths"] < args.min_teamfight_deaths:
            continue
        add_candidate(
            bucket,
            action="Team Fight",
            event_time=tf["start"],
            sample_times=sample_times,
            source="future_teamfight",
            team=team,
            description=f"Team fight with {tf['deaths']} deaths",
            details=tf,
            confidence=0.84 if tf["deaths"] >= args.high_conf_teamfight_deaths else 0.76,
        )

    for player in v2.team_players(match, team):
        for kill in player.get("kills_log") or []:
            if not isinstance(kill, dict):
                continue
            try:
                event_time = int(kill.get("time"))
            except (TypeError, ValueError):
                continue
            if event_time < 0:
                continue
            if not is_strict_pickoff(
                match=match,
                team=team,
                event_time=event_time,
                objectives=objectives,
                teamfights=teamfights,
                args=args,
            ):
                continue
            add_candidate(
                bucket,
                action="Pickoff",
                event_time=event_time,
                sample_times=sample_times,
                source="future_pickoff_strict",
                team=team,
                description=f"Isolated kill by {v2.hero_name(player.get('hero_id'))}",
                details={"time": event_time, "killer_hero_id": player.get("hero_id"), "victim": kill.get("key")},
                confidence=0.72,
            )

    for log_key, source in (
        ("obs_log", "future_observer_ward"),
        ("sen_log", "future_sentry_ward"),
        ("obs_left_log", "future_deward"),
        ("sen_left_log", "future_deward"),
    ):
        events = v2.team_recent_logs(match, team, log_key, 0, int(match.get("duration") or 0) + 1)
        for event in events:
            event_time = int(event["time"])
            if event_time < 0:
                continue
            add_candidate(
                bucket,
                action="Vision",
                event_time=event_time,
                sample_times=sample_times,
                source=source,
                team=team,
                description=f"Vision support event: {source}",
                details=event,
                confidence=0.44,
            )

    for event in v2.team_recent_logs(match, team, "runes_log", 0, int(match.get("duration") or 0) + 1):
        event_time = int(event["time"])
        if event_time < 0:
            continue
        if event_time > args.max_primary_rune_time and args.demote_late_runes:
            continue
        add_candidate(
            bucket,
            action="Rune",
            event_time=event_time,
            sample_times=sample_times,
            source="future_rune",
            team=team,
            description=f"Rune pickup: {event.get('key')}",
            details=event,
            confidence=0.42,
        )

    for t in sample_times:
        if bucket.get(t):
            continue
        bucket[t].append(
            {
                "time": t,
                "action": "Farm",
                "source": "default_no_core_or_support_event",
                "team": team,
                "priority": ACTION_PRIORITY["Farm"],
                "event_time": t,
                "fill_start": t,
                "fill_window": 0,
                "confidence": 0.43,
                "description": "No higher-confidence objective, fight, pickoff, vision, or rune event covers this decision point.",
            }
        )

    return bucket


def sort_candidates(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        candidates,
        key=lambda x: (
            int(x.get("priority") or 0),
            float(x.get("confidence") or 0),
            -abs(int(x.get("event_time") or 0) - int(x.get("time") or 0)),
        ),
        reverse=True,
    )


def choose_labels(
    candidates: list[dict[str, Any]],
    max_secondary: int,
    allow_support_primary: bool,
) -> tuple[str, list[str], dict[str, Any], list[dict[str, Any]], float]:
    sorted_candidates = sort_candidates(candidates)
    core = [item for item in sorted_candidates if item["action"] in CORE_ACTIONS]
    support = [item for item in sorted_candidates if item["action"] in SUPPORT_ACTIONS]
    fallback = [item for item in sorted_candidates if item["action"] in FALLBACK_ACTIONS]

    if core:
        primary_item = core[0]
    elif support and allow_support_primary:
        primary_item = support[0]
    elif fallback:
        primary_item = fallback[0]
    else:
        primary_item = {
            "action": "Farm",
            "confidence": 0.3,
            "source": "empty_candidate_fallback",
            "description": "No usable label candidate.",
        }

    primary = primary_item["action"]
    secondary: list[str] = []
    secondary_pool = support + [item for item in core if item["action"] != primary]
    for item in secondary_pool:
        action = item["action"]
        if action != primary and action not in secondary:
            secondary.append(action)
        if len(secondary) >= max_secondary:
            break

    evidence = compact_event(primary_item)
    confidence = float(primary_item.get("confidence") or 0.0)
    return primary, secondary, evidence, [compact_event(item) for item in sorted_candidates[:10]], confidence


def action_reason_hint(primary: str, secondary: list[str]) -> str:
    if primary == "Roshan":
        return "The team should convert map control into Roshan before the opponent can contest."
    if primary.startswith("Push"):
        return "The map state points toward turning pressure into structural damage."
    if primary.startswith("Defend"):
        return "The safest macro plan is to stabilize lanes and protect threatened structures."
    if primary == "Team Fight":
        return "The current tempo favors grouping, controlling an area, and preparing for a direct fight."
    if primary == "Pickoff":
        return "The better play is to hunt an isolated enemy before committing to a larger objective."
    if primary == "Vision":
        return "No stronger objective is clearly available, so information control should come first."
    if primary == "Rune":
        return "The timing favors rune control as the next low-risk map move."
    support_text = " with support from " + ", ".join(secondary) if secondary else ""
    return f"No stronger immediate objective is visible, so resource growth is the main plan{support_text}."


def build_think_stub(primary: str, secondary: list[str], state: dict[str, Any]) -> str:
    semantic = v2.build_semantic_state(state)
    match = semantic["match"]
    situation = semantic["overall_situation"]
    recent = semantic["recent_map_events"]
    team_profile = semantic["team_profile"]
    building_text = "; ".join(situation.get("building_notes", []))
    fight_text = recent.get("recent_fight", {}).get("summary", "recent fight information is limited")
    vision_text = recent.get("vision_activity", {}).get("summary", "vision information is limited")
    rune_text = recent.get("rune_activity", {}).get("summary", "rune information is limited")
    growth = team_profile.get("recent_growth", {})
    secondary_text = f" A secondary action should be {', '.join(secondary)} because it supports the main plan." if secondary else ""
    return (
        f"In the {match.get('phase')} game, the best macro action is {primary}. "
        f"{action_reason_hint(primary, secondary)} The perspective team is {situation.get('gold_status')} in gold "
        f"and {situation.get('xp_status')} in experience. Building context: {building_text}. "
        f"Recent fight context: {fight_text}. Vision context: {vision_text}. Rune context: {rune_text}. "
        f"Recent team growth is {growth.get('gold')} in gold, {growth.get('xp')} in experience, "
        f"and {growth.get('farm')} in farm.{secondary_text}"
    )


def build_sample(
    *,
    split: str,
    manifest_row: dict[str, Any],
    match: dict[str, Any],
    team: str,
    t: int,
    action_names: list[str],
    sample_interval: int,
    future_window: int,
    history_window: int,
    delta_window: int,
    primary_action: str,
    secondary_actions: list[str],
    label_evidence: dict[str, Any],
    all_label_candidates: list[dict[str, Any]],
    label_confidence: float,
) -> dict[str, Any]:
    objectives = v2.iter_objectives(match)
    teamfights = v2.iter_teamfights(match)
    state = v2.build_state(
        match=match,
        team=team,
        t=t,
        objectives=objectives,
        teamfights=teamfights,
        history_window=history_window,
        delta_window=delta_window,
    )
    prompt = v2.build_prompt(state, action_names, max_secondary=len(secondary_actions) or 1)
    think = build_think_stub(primary_action, secondary_actions, state)
    answer_actions = ", ".join([primary_action] + secondary_actions)
    answer = f"<think>{think}</think>\n<answer>{answer_actions}</answer>"
    match_id = int(match["match_id"])
    sample_id = f"opendota_v4_{match_id}_{team.lower()}_t{t:05d}"
    return {
        "sample_id": sample_id,
        "dataset": "opendota_pro_tig_v4_quality",
        "split": split,
        "match_id": match_id,
        "raw_path": manifest_row["raw_path"],
        "t": t,
        "team": team,
        "sample_interval": sample_interval,
        "future_window": future_window,
        "history_window": history_window,
        "delta_window": delta_window,
        "primary_action": primary_action,
        "secondary_actions": secondary_actions,
        "gt_action": primary_action,
        "gt_actions": [primary_action] + secondary_actions,
        "label_evidence": label_evidence,
        "all_label_candidates": all_label_candidates,
        "label_confidence": label_confidence,
        "future_summary": v2.future_summary(
            team=team,
            t=t,
            future_window=future_window,
            objectives=objectives,
            teamfights=teamfights,
            match=match,
        ),
        "state": state,
        "semantic_state": v2.build_semantic_state(state),
        "prompt": prompt,
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer},
        ],
    }


def terminal_or_stomp_reasons(row: dict[str, Any], args: argparse.Namespace) -> list[str]:
    state = row.get("state") or {}
    pressure = state.get("team_building_pressure") or {}
    reasons: list[str] = []
    if int(pressure.get("own_ancient_lost") or 0) or int(pressure.get("enemy_ancient_lost") or 0):
        reasons.append("ancient_already_destroyed")
    total_barracks_lost = int(pressure.get("own_barracks_lost") or 0) + int(pressure.get("enemy_barracks_lost") or 0)
    if total_barracks_lost > args.max_total_barracks_lost:
        reasons.append("too_many_barracks_already_lost")
    gold_adv = state.get("team_gold_advantage")
    if isinstance(gold_adv, (int, float)) and int(row.get("t") or 0) >= args.stomp_state_after_time:
        if abs(gold_adv) >= args.max_abs_gold_advantage:
            reasons.append("extreme_gold_state")
    return reasons


def label_quality(row: dict[str, Any], match_info: dict[str, Any], args: argparse.Namespace) -> tuple[str, float, list[str], bool]:
    action = row.get("primary_action")
    confidence = float(row.get("label_confidence") or 0.0)
    success = row["action_success"]
    won = bool(row["team_won"])
    reasons = terminal_or_stomp_reasons(row, args)

    if match_info["quality"] != "high":
        reasons.append("non_high_match_quality")
    if confidence < args.min_label_confidence:
        reasons.append("low_label_confidence")
    if action in DROP_PRIMARY_ACTIONS and args.drop_ancient_samples:
        reasons.append("terminal_ancient_action")

    quality = "medium"
    weight = 0.5

    if reasons and any(item in reasons for item in {"ancient_already_destroyed", "too_many_barracks_already_lost", "extreme_gold_state", "terminal_ancient_action"}):
        return "low", 0.1, reasons, False

    if action in SUPPORT_ACTIONS:
        quality = "medium"
        weight = 0.55 if won else 0.45
        reasons.append("support_action_allowed_as_primary_only_without_core_action")
    elif action == "Farm":
        if success in {"weak_success", "neutral"}:
            quality = "medium"
            weight = 0.5
        else:
            quality = "low"
            weight = 0.2
            reasons.append("weak_or_unknown_farm_label")
    elif action == "Pickoff":
        quality = "high" if confidence >= 0.62 else "medium"
        weight = 0.85 if quality == "high" else 0.65
        reasons.append("strict_isolated_pickoff")
    elif action == "Team Fight":
        if success == "failed":
            quality = "low"
            weight = 0.2
            reasons.append("failed_local_fight")
        elif success == "neutral":
            quality = "medium"
            weight = 0.6
            reasons.append("neutral_fight")
        else:
            quality = "high"
            weight = 0.9
    elif isinstance(action, str) and action.startswith("Defend"):
        quality = "medium"
        weight = 0.65 if won else 0.5
        reasons.append("defensive_pressure_label")
    elif action == "Roshan" or (isinstance(action, str) and action.startswith("Push")):
        quality = "high"
        weight = 1.0 if won or action == "Roshan" else 0.8
    else:
        quality = "medium"
        weight = 0.4
        reasons.append("generic_medium_label")

    if confidence < args.min_label_confidence:
        quality = "low"
        weight = min(weight, 0.15)
    elif confidence < args.high_label_confidence and quality == "high":
        quality = "medium"
        weight = min(weight, 0.75)
        reasons.append("below_high_confidence_threshold")

    if match_info["quality"] != "high" and quality == "high":
        quality = "medium"
        weight = min(weight, 0.75)

    keep = quality in {"high", "medium"} and not any(reason in reasons for reason in {"low_label_confidence"})
    return quality, round(weight, 3), reasons, keep


def annotate_samples(samples: list[dict[str, Any]], match_info_by_id: dict[int, dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    annotated = []
    for row in samples:
        match_id = int(row["match_id"])
        info = match_info_by_id[match_id]
        row["dataset"] = "opendota_pro_tig_v4_quality"
        row["team_won"] = v3.team_won(row)
        row["team_result"] = "win" if row["team_won"] else "loss"
        row["match_quality"] = info["quality"]
        row["match_quality_details"] = info
        row["action_success"] = v3.action_success(row)
        quality, weight, reasons, keep = label_quality(row, info, args)
        row["label_quality"] = quality
        row["sample_weight"] = weight
        row["quality_reasons"] = reasons
        row["sample_keep"] = keep
        annotated.append(row)
    return annotated


def build_split(
    *,
    split: str,
    rows: list[dict[str, Any]],
    action_names: list[str],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    for row in rows:
        raw_path = Path(row["raw_path"])
        if not raw_path.is_absolute():
            raw_path = Path.cwd() / raw_path
        match = json.loads(raw_path.read_text(encoding="utf-8"))
        duration = int(match.get("duration") or row.get("duration") or 0)
        times = v2.sample_times(duration, args.start_time, args.sample_interval, args.future_window)
        objectives = v2.iter_objectives(match)
        teamfights = v2.iter_teamfights(match)
        for team in TEAMS:
            label_buckets = build_label_candidates(
                match=match,
                team=team,
                sample_times=times,
                objectives=objectives,
                teamfights=teamfights,
                args=args,
            )
            for t in times:
                primary, secondary, evidence, candidates, confidence = choose_labels(
                    label_buckets[t],
                    args.max_secondary_actions,
                    args.allow_support_primary,
                )
                if primary not in action_names:
                    raise ValueError(f"Unknown action {primary!r}")
                secondary = [action for action in secondary if action in action_names and action != primary]
                if confidence < args.min_confidence:
                    continue
                samples.append(
                    build_sample(
                        split=split,
                        manifest_row=row,
                        match=match,
                        team=team,
                        t=t,
                        action_names=action_names,
                        sample_interval=args.sample_interval,
                        future_window=args.future_window,
                        history_window=args.history_window,
                        delta_window=args.delta_window,
                        primary_action=primary,
                        secondary_actions=secondary,
                        label_evidence=evidence,
                        all_label_candidates=candidates,
                        label_confidence=confidence,
                    )
                )
    return samples


def split_train_val(train_rows: list[dict[str, Any]], val_ratio: float, seed: int, min_val_matches: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = sorted(train_rows, key=lambda row: int(row["match_id"]))
    rng = random.Random(seed)
    rng.shuffle(rows)
    val_count = int(round(len(rows) * val_ratio)) if val_ratio > 0 else 0
    if val_ratio > 0:
        val_count = max(min_val_matches, val_count)
    val_count = min(max(0, val_count), max(0, len(rows) - 1))
    val_ids = {int(row["match_id"]) for row in rows[:val_count]}
    train = [row for row in train_rows if int(row["match_id"]) not in val_ids]
    val = [row for row in train_rows if int(row["match_id"]) in val_ids]
    return train, val


def summarize_samples(samples: list[dict[str, Any]]) -> dict[str, Any]:
    primary = Counter(row["primary_action"] for row in samples)
    secondary = Counter(action for row in samples for action in row.get("secondary_actions", []))
    result = Counter(row.get("team_result") for row in samples)
    match_quality_counts = Counter(row.get("match_quality") for row in samples)
    label_quality_counts = Counter(row.get("label_quality") for row in samples)
    action_success_counts = Counter(row.get("action_success") for row in samples)
    keep_counts = Counter("keep" if row.get("sample_keep") else "drop" for row in samples)
    return {
        "num_samples": len(samples),
        "primary_action_counts": dict(sorted(primary.items())),
        "secondary_action_counts": dict(sorted(secondary.items())),
        "team_result_counts": dict(sorted(result.items())),
        "match_quality_counts": dict(sorted(match_quality_counts.items())),
        "label_quality_counts": dict(sorted(label_quality_counts.items())),
        "action_success_counts": dict(sorted(action_success_counts.items())),
        "sample_keep_counts": dict(sorted(keep_counts.items())),
    }


def balanced_training_rows(rows: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.balance_target_per_action <= 0:
        return list(rows)
    rng = random.Random(args.seed)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["primary_action"]].append(row)

    balanced: list[dict[str, Any]] = []
    for action in sorted(groups):
        group = list(groups[action])
        if len(group) >= args.balance_target_per_action:
            balanced.extend(rng.sample(group, args.balance_target_per_action))
            continue
        balanced.extend(group)
        if len(group) < args.min_upsample_action_count:
            continue
        need = args.balance_target_per_action - len(group)
        for idx in range(need):
            source = rng.choice(group)
            copied = dict(source)
            copied["source_sample_id"] = source["sample_id"]
            copied["sample_id"] = f"{source['sample_id']}_bal{idx:04d}"
            copied["balance_repeat"] = True
            balanced.append(copied)
    rng.shuffle(balanced)
    return balanced


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build V4 quality-focused TiG-style OpenDota samples.")
    parser.add_argument("--dataset_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--action_space", default="configs/action_space_opendota_v2.yaml")
    parser.add_argument("--sample_interval", type=int, default=60)
    parser.add_argument("--future_window", type=int, default=120)
    parser.add_argument("--history_window", type=int, default=180)
    parser.add_argument("--delta_window", type=int, default=180)
    parser.add_argument("--start_time", type=int, default=300)
    parser.add_argument("--min_teamfight_deaths", type=int, default=3)
    parser.add_argument("--high_conf_teamfight_deaths", type=int, default=4)
    parser.add_argument("--max_secondary_actions", type=int, default=1)
    parser.add_argument("--min_confidence", type=float, default=0.0)
    parser.add_argument("--min_label_confidence", type=float, default=0.38)
    parser.add_argument("--high_label_confidence", type=float, default=0.62)
    parser.add_argument("--allow_support_primary", action="store_true", default=True)
    parser.add_argument("--demote_late_runes", action="store_true", default=True)
    parser.add_argument("--max_primary_rune_time", type=int, default=15 * 60)
    parser.add_argument("--pickoff_cluster_window", type=int, default=25)
    parser.add_argument("--max_pickoff_cluster_deaths", type=int, default=2)
    parser.add_argument("--max_pickoff_team_kills", type=int, default=2)
    parser.add_argument("--pickoff_teamfight_margin", type=int, default=20)
    parser.add_argument("--pickoff_exclude_teamfight_deaths", type=int, default=2)
    parser.add_argument("--pickoff_objective_margin", type=int, default=35)
    parser.add_argument("--min_duration", type=int, default=1200)
    parser.add_argument("--max_duration", type=int, default=3300)
    parser.add_argument("--min_teamfights_per_match", type=int, default=4)
    parser.add_argument("--min_objectives_per_match", type=int, default=10)
    parser.add_argument("--max_stomp_ratio", type=float, default=0.55)
    parser.add_argument("--min_score_for_stomp", type=int, default=20)
    parser.add_argument("--allow_medium_matches", action="store_true")
    parser.add_argument("--max_total_barracks_lost", type=int, default=4)
    parser.add_argument("--stomp_state_after_time", type=int, default=20 * 60)
    parser.add_argument("--max_abs_gold_advantage", type=int, default=18000)
    parser.add_argument("--drop_ancient_samples", action="store_true", default=True)
    parser.add_argument("--val_ratio", type=float, default=0.10)
    parser.add_argument("--min_val_matches", type=int, default=12)
    parser.add_argument("--balance_target_per_action", type=int, default=600)
    parser.add_argument("--min_upsample_action_count", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.strict_match_filter = not args.allow_medium_matches
    dataset_dir = Path(args.dataset_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    action_names = v2.load_action_names(Path(args.action_space))

    for stale in output_dir.glob("sft_*.jsonl"):
        stale.unlink()

    base_train_rows = v2.read_jsonl(dataset_dir / "splits" / "train.jsonl")
    base_test_rows = v2.read_jsonl(dataset_dir / "splits" / "test.jsonl")
    train_rows, val_rows = split_train_val(base_train_rows, args.val_ratio, args.seed, args.min_val_matches)
    split_rows = {"train": train_rows, "val": val_rows, "test": base_test_rows}

    summary: dict[str, Any] = {
        "dataset_dir": str(dataset_dir),
        "output_dir": str(output_dir),
        "action_names": action_names,
        "base_builder": "scripts/04_build_tig_style_samples_v2.py",
        "policy": {
            "format": "TiG-style <think>...</think> followed by <answer>...</answer>",
            "primary_rule": "Core objective/fight/pickoff actions outrank support actions; Vision/Rune become primary only when no core action covers the point.",
            "pickoff_rule": "Pickoff must be isolated from teamfights, nearby objectives, and multi-kill clusters.",
            "farm_rule": "Farm is fallback only when no core or support event covers the point.",
            "split_rule": "train/val/test are split by match_id with no overlap.",
            "balanced_train_file": "sft_train_balanced.jsonl",
        },
        "args": vars(args),
        "splits": {},
        "positive_subset": {},
        "balanced_train": {},
        "dropped_matches": {},
    }

    total_samples: list[dict[str, Any]] = []
    total_positive: list[dict[str, Any]] = []

    for split, rows in split_rows.items():
        if not rows:
            raise FileNotFoundError(f"No rows found for split {split!r}")
        match_infos = {int(row["match_id"]): v3.match_quality(row, args) for row in rows}
        keep_rows = [row for row in rows if match_infos[int(row["match_id"])]["keep"]]
        drop_rows = [row for row in rows if not match_infos[int(row["match_id"])]["keep"]]

        samples = build_split(split=split, rows=keep_rows, action_names=action_names, args=args)
        annotated = annotate_samples(samples, match_infos, args)
        positive = [row for row in annotated if row.get("sample_keep") and row["label_quality"] in {"high", "medium"}]

        v2.write_jsonl(output_dir / f"sft_{split}.jsonl", annotated)
        v2.write_jsonl(output_dir / f"sft_{split}_positive.jsonl", positive)

        summary["splits"][split] = {
            **summarize_samples(annotated),
            "num_matches_input": len(rows),
            "num_matches_kept": len(keep_rows),
            "num_matches_dropped": len(drop_rows),
            "match_ids": sorted(int(row["match_id"]) for row in keep_rows),
        }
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

    balanced_train = balanced_training_rows(v2.read_jsonl(output_dir / "sft_train_positive.jsonl"), args)
    v2.write_jsonl(output_dir / "sft_train_balanced.jsonl", balanced_train)
    summary["balanced_train"] = summarize_samples(balanced_train)
    summary["totals"] = summarize_samples(total_samples)
    summary["positive_totals"] = summarize_samples(total_positive)
    summary["total_samples"] = len(total_samples)
    summary["total_positive_samples"] = len(total_positive)

    split_id_sets = {
        split: set(summary["splits"][split]["match_ids"])
        for split in ("train", "val", "test")
    }
    summary["split_overlap"] = {
        "train_val": sorted(split_id_sets["train"] & split_id_sets["val"]),
        "train_test": sorted(split_id_sets["train"] & split_id_sets["test"]),
        "val_test": sorted(split_id_sets["val"] & split_id_sets["test"]),
    }

    (output_dir / "build_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
