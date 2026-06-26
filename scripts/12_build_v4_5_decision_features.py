from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any


LANES = ("top", "mid", "bot")
LANE_TITLE = {"top": "Top", "mid": "Mid", "bot": "Bot"}
SUPPORT_ACTIONS = {"Vision", "Rune"}
FALLBACK_ACTIONS = {"Farm"}

ACTION_PRIORITY = {
    "Defend Ancient": 100,
    "Push Ancient": 98,
    "Defend Barracks": 92,
    "Push Barracks": 90,
    "Roshan": 84,
    "Team Fight": 82,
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


def load_v44_module() -> Any:
    path = Path(__file__).with_name("11_build_v4_4_current_intent.py")
    spec = importlib.util.spec_from_file_location("tig_v44_builder", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load V4.4 builder from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


v44 = load_v44_module()
v43 = v44.v43
v2 = v44.v2


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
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


def clean_none(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: clean_none(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [clean_none(v) for v in value]
    return value


def as_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        out = float(value)
        if math.isnan(out) or math.isinf(out):
            return default
        return out
    except (TypeError, ValueError):
        return default


def event_time(event: dict[str, Any], default: float = 0.0, key: str = "time") -> float:
    return as_float(event.get(key), default)


def visible_recent(events: list[dict[str, Any]], t: float, window: float | None = None, key: str = "time") -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for event in events:
        if not isinstance(event, dict):
            continue
        et = event_time(event, t, key)
        age = t - et
        if age < 0:
            continue
        if window is not None and age > window:
            continue
        out.append(event)
    return out


def event_age(t: float, event: dict[str, Any], key: str = "time") -> float:
    return max(0.0, t - event_time(event, t, key))


def confidence_decay(base: float, age: float, window: float, floor: float = 0.25) -> float:
    if window <= 0:
        return round(max(floor, base), 3)
    return round(max(floor, base - 0.25 * min(1.0, age / window)), 3)


def other_team(team: str) -> str:
    return "Dire" if team == "Radiant" else "Radiant"


def candidate(
    action: str,
    *,
    source: str,
    confidence: float,
    description: str,
    t: float,
    event_time_value: float | None = None,
    details: dict[str, Any] | None = None,
    priority: int | None = None,
) -> dict[str, Any]:
    return {
        "action": action,
        "source": source,
        "confidence": round(float(confidence), 3),
        "priority": int(ACTION_PRIORITY.get(action, 0) if priority is None else priority),
        "time": int(t),
        "event_time": int(event_time_value if event_time_value is not None else t),
        "description": description,
        "details": details or {},
    }


def action_from_objective(team: str, obj: dict[str, Any]) -> str | None:
    kind = obj.get("kind")
    owner = obj.get("building_owner")
    lane = obj.get("lane")
    if kind == "roshan":
        return "Roshan" if obj.get("actor") == team else None
    if owner not in {"Radiant", "Dire"}:
        return None
    verb = "Push" if owner == other_team(team) else "Defend"
    if kind == "ancient":
        return f"{verb} Ancient"
    if kind == "barracks":
        return f"{verb} Barracks"
    if kind in {"tower", "building"} and lane in LANE_TITLE:
        return f"{verb} {LANE_TITLE[lane]} Tower"
    return None


def state_time_team(row: dict[str, Any]) -> tuple[dict[str, Any], float, str]:
    state = row.get("state") or {}
    t = as_float(state.get("time_sec"), as_float(row.get("t")))
    team = str(state.get("perspective_team") or row.get("team") or "")
    return state, t, team


def team_stats(state: dict[str, Any], side: str) -> dict[str, float]:
    stats = state.get(f"{side}_stats") or {}
    heroes = [hero for hero in stats.get("heroes") or [] if isinstance(hero, dict)]
    return {
        "recent_gold_delta": as_float(stats.get("recent_gold_delta")),
        "recent_xp_delta": as_float(stats.get("recent_xp_delta")),
        "recent_lh_delta": as_float(stats.get("recent_lh_delta")),
        "total_gold": as_float(stats.get("total_gold"), sum(as_float(hero.get("gold")) for hero in heroes)),
        "total_xp": as_float(stats.get("total_xp"), sum(as_float(hero.get("xp")) for hero in heroes)),
        "top_gold": max([as_float(hero.get("gold")) for hero in heroes] or [0.0]),
        "top_xp": max([as_float(hero.get("xp")) for hero in heroes] or [0.0]),
    }


def building_counts(state: dict[str, Any], team: str) -> tuple[dict[str, Any], dict[str, Any]]:
    counts = state.get("map_objective_counts") or {}
    own = counts.get(team.lower()) or {}
    enemy = counts.get(other_team(team).lower()) or {}
    return own, enemy


def meaningful_objectives(row: dict[str, Any], window: float | None = None) -> list[dict[str, Any]]:
    state, t, team = state_time_team(row)
    out: list[dict[str, Any]] = []
    for obj in visible_recent(state.get("recent_objectives") or [], t, window):
        if action_from_objective(team, obj) is not None:
            out.append(obj)
    return out


def completed_teamfights(row: dict[str, Any], window: float | None = None) -> list[dict[str, Any]]:
    state, t, _ = state_time_team(row)
    out: list[dict[str, Any]] = []
    for tf in state.get("recent_teamfights") or []:
        if not isinstance(tf, dict):
            continue
        end = as_float(tf.get("end"), -1.0)
        if end < 0 or end > t:
            continue
        if window is not None and t - end > window:
            continue
        out.append(tf)
    return out


def kill_counts(row: dict[str, Any]) -> dict[str, int]:
    state, t, _ = state_time_team(row)
    team_kills_30 = len(visible_recent(state.get("recent_team_kills") or [], t, 30))
    team_kills_45 = len(visible_recent(state.get("recent_team_kills") or [], t, 45))
    team_kills_90 = len(visible_recent(state.get("recent_team_kills") or [], t, 90))
    enemy_kills_30 = len(visible_recent(state.get("recent_enemy_kills") or [], t, 30))
    enemy_kills_45 = len(visible_recent(state.get("recent_enemy_kills") or [], t, 45))
    enemy_kills_90 = len(visible_recent(state.get("recent_enemy_kills") or [], t, 90))
    return {
        "team_kills_30": team_kills_30,
        "team_kills_45": team_kills_45,
        "team_kills_90": team_kills_90,
        "enemy_kills_30": enemy_kills_30,
        "enemy_kills_45": enemy_kills_45,
        "enemy_kills_90": enemy_kills_90,
        "total_kills_30": team_kills_30 + enemy_kills_30,
        "total_kills_45": team_kills_45 + enemy_kills_45,
        "total_kills_90": team_kills_90 + enemy_kills_90,
    }


def farm_growth_score(state: dict[str, Any]) -> float:
    stats = team_stats(state, "team")
    return stats["recent_gold_delta"] + 0.7 * stats["recent_xp_delta"] + 50.0 * stats["recent_lh_delta"]


def lane_pressure_features(row: dict[str, Any]) -> dict[str, Any]:
    state, _, team = state_time_team(row)
    own, enemy = building_counts(state, team)
    lanes: dict[str, Any] = {}
    for lane in LANES:
        own_lost = int(as_float(own.get(f"{lane}_towers_lost")))
        enemy_lost = int(as_float(enemy.get(f"{lane}_towers_lost")))
        diff = enemy_lost - own_lost
        if diff > 0:
            status = "push_window"
            action = f"Push {LANE_TITLE[lane]} Tower"
        elif diff < 0:
            status = "defense_pressure"
            action = f"Defend {LANE_TITLE[lane]} Tower"
        else:
            status = "even"
            action = None
        lanes[lane] = {
            "own_towers_lost": own_lost,
            "enemy_towers_lost": enemy_lost,
            "diff_enemy_minus_own": diff,
            "status": status,
            "suggested_action_if_strong": action,
        }
    return lanes


def roshan_signal(row: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    state, t, team = state_time_team(row)
    counts = kill_counts(row)
    gold = as_float(state.get("team_gold_advantage"))
    xp = as_float(state.get("team_xp_advantage"))
    recent_roshan = [
        obj
        for obj in meaningful_objectives(row, args.current_roshan_window)
        if obj.get("kind") == "roshan" and obj.get("actor") == team
    ]
    advantage_window = (
        t >= args.min_roshan_time
        and (gold >= args.roshan_gold_threshold or xp >= args.roshan_xp_threshold)
        and counts["team_kills_90"] >= counts["enemy_kills_90"] + args.roshan_kill_diff_threshold
        and counts["team_kills_90"] >= 2
    )
    return {
        "recent_roshan_taken": bool(recent_roshan),
        "advantage_roshan_window": bool(advantage_window),
        "min_time_met": bool(t >= args.min_roshan_time),
        "gold_adv": round(gold, 3),
        "xp_adv": round(xp, 3),
        "team_kills_90": counts["team_kills_90"],
        "enemy_kills_90": counts["enemy_kills_90"],
    }


def fight_signal(row: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    state, t, _ = state_time_team(row)
    counts = kill_counts(row)
    fights_60 = completed_teamfights(row, args.current_fight_window)
    fights_90 = completed_teamfights(row, 90)
    deaths_60 = sum(int(as_float(tf.get("deaths"))) for tf in fights_60)
    recent_completed = bool(fights_60)
    kill_cluster = counts["total_kills_45"] >= args.current_teamfight_kill_cluster
    traded_kills = counts["team_kills_45"] > 0 and counts["enemy_kills_45"] > 0
    if recent_completed or kill_cluster:
        strength = "team_fight"
    elif traded_kills or counts["total_kills_45"] >= 2:
        strength = "skirmish"
    else:
        strength = "none"
    latest_completed_end_age = None
    if fights_90:
        latest = max(fights_90, key=lambda item: as_float(item.get("end"), 0.0))
        latest_completed_end_age = int(max(0.0, t - as_float(latest.get("end"), t)))
    return {
        "strength": strength,
        "completed_teamfights_60": len(fights_60),
        "completed_teamfights_90": len(fights_90),
        "completed_deaths_60": deaths_60,
        "kill_cluster_45": bool(kill_cluster),
        "traded_kills_45": bool(traded_kills),
        "latest_completed_end_age_sec": latest_completed_end_age,
        **counts,
    }


def pickoff_signal(row: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    counts = kill_counts(row)
    objectives_60 = meaningful_objectives(row, 60)
    fights_60 = completed_teamfights(row, args.current_fight_window)
    blocked: list[str] = []
    if not (1 <= counts["team_kills_45"] <= 2):
        blocked.append("team_kills_45_not_1_or_2")
    if counts["enemy_kills_45"] != 0:
        blocked.append("enemy_kills_45_not_0")
    if objectives_60:
        blocked.append("objective_60")
    if fights_60:
        blocked.append("completed_teamfight_60")
    return {
        "is_candidate": not blocked,
        "blocked_by": blocked,
        "rule": "Pickoff only when team_kills_45 is 1-2, enemy_kills_45 is 0, and no completed fight/objective exists in 60s.",
        "team_kills_45": counts["team_kills_45"],
        "enemy_kills_45": counts["enemy_kills_45"],
        "objectives_60": len(objectives_60),
        "completed_teamfights_60": len(fights_60),
    }


def decision_features(row: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    state, t, _ = state_time_team(row)
    counts = kill_counts(row)
    objectives_60 = meaningful_objectives(row, 60)
    objectives_90 = meaningful_objectives(row, 90)
    core_activity = (
        counts["total_kills_45"] > 0
        or bool(objectives_60)
        or bool(completed_teamfights(row, args.current_fight_window))
    )
    growth = farm_growth_score(state)
    return clean_none(
        {
            "visibility": {
                "time_sec": int(t),
                "uses_only_events_at_or_before_current_time": True,
                "teamfight_summaries_are_included_only_after_their_end_time": True,
                "raw_future_teamfight_end_or_final_deaths_are_not_prompt_features": True,
            },
            "recent_counts": {
                **counts,
                "meaningful_objectives_60": len(objectives_60),
                "meaningful_objectives_90": len(objectives_90),
                "vision_events_45": len(visible_recent(state.get("recent_vision_events") or [], t, 45)),
                "rune_events_45": len(visible_recent(state.get("recent_rune_events") or [], t, 45)),
            },
            "fight_signal": fight_signal(row, args),
            "pickoff_signal": pickoff_signal(row, args),
            "objective_pressure": {
                "lanes": lane_pressure_features(row),
                "roshan": roshan_signal(row, args),
                "base": state.get("team_building_pressure") or {},
            },
            "farm_signal": {
                "is_fallback_candidate": not core_activity,
                "resource_growth_score": round(growth, 3),
                "recent_gold_delta": team_stats(state, "team")["recent_gold_delta"],
                "recent_xp_delta": team_stats(state, "team")["recent_xp_delta"],
                "recent_lh_delta": team_stats(state, "team")["recent_lh_delta"],
                "rule": "Farm when no current fight, objective, Roshan, lane/base pressure, or valid pickoff signal dominates.",
            },
            "boundary_rules": {
                "team_fight": "Use Team Fight for completed recent fights or observed 45s kill clusters; it overrides speculative lane/Roshan windows.",
                "pickoff": "Use Pickoff only for isolated recent team kills without enemy trade, completed teamfight, or objective.",
                "farm": "Use Farm for quiet or resource-growth states; older kills outside the 45s pickoff window should not become Pickoff.",
                "objective": "Use lane/base/Roshan actions when the objective signal is actual recent objective or strong pressure without an overriding fight.",
            },
        }
    )


def compact_visible_events(row: dict[str, Any]) -> dict[str, Any]:
    state, t, _ = state_time_team(row)
    safe_teamfights = []
    for tf in completed_teamfights(row, None):
        safe_teamfights.append(
            clean_none(
                {
                    "start": int(as_float(tf.get("start"), t)),
                    "end": int(as_float(tf.get("end"), t)),
                    "age_sec": int(event_age(t, tf, "end")),
                    "deaths": int(as_float(tf.get("deaths"))),
                    "team_deaths": int(as_float(tf.get("team_deaths"))),
                    "enemy_deaths": int(as_float(tf.get("enemy_deaths"))),
                }
            )
        )
    return clean_none(
        {
            "recent_objectives": visible_recent(state.get("recent_objectives") or [], t)[-8:],
            "recent_completed_teamfights": safe_teamfights[-5:],
            "recent_team_kills": visible_recent(state.get("recent_team_kills") or [], t)[-8:],
            "recent_enemy_kills": visible_recent(state.get("recent_enemy_kills") or [], t)[-8:],
            "recent_vision_events": visible_recent(state.get("recent_vision_events") or [], t)[-8:],
            "recent_rune_events": visible_recent(state.get("recent_rune_events") or [], t)[-6:],
        }
    )


def build_tig_rich_state(row: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    rich = v43.build_tig_rich_state(row)
    rich["recent_history"] = compact_visible_events(row)
    rich["decision_features"] = decision_features(row, args)
    rich["decision_hints"] = {
        "candidate_actions_are_finite": True,
        "labels_are_current_intent_from_visible_state": True,
        "support_actions_are_secondary_when_core_action_exists": True,
        "team_fight_overrides_speculative_objective_windows_when_recent_fight_signal_is_strong": True,
        "pickoff_requires_isolated_45s_kill_window": True,
        "farm_is_fallback_without_stronger_signal": True,
    }
    return clean_none(rich)


def build_prompt(rich_state: dict[str, Any], action_names: list[str], max_secondary: int) -> str:
    state_json = json.dumps(rich_state, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return (
        "You are a Dota 2 macro-strategy policy model. Given the current game state JSON, "
        "choose the best macro action for the perspective team.\n\n"
        "# Current game state\n"
        f"<game_state>\n{state_json}\n</game_state>\n\n"
        "# Thinking focus\n"
        "Use decision_features first: fight_signal, pickoff_signal, objective_pressure, and farm_signal. "
        "Respect the boundary_rules when signals overlap, then choose only from the finite action list.\n\n"
        "# Valid actions\n"
        f"<action_candidates>\n{', '.join(action_names)}\n</action_candidates>\n\n"
        "# Output format\n"
        f"Return a concise <think> with at most 2 sentences, then <answer> with 1-{max_secondary + 1} "
        "comma-separated actions from the valid list. The first action is the primary action."
    )


def add_recent_objective_candidates(row: dict[str, Any], out: list[dict[str, Any]], args: argparse.Namespace) -> None:
    state, t, team = state_time_team(row)
    for obj in visible_recent(state.get("recent_objectives") or [], t):
        action = action_from_objective(team, obj)
        if action is None:
            continue
        age = event_age(t, obj)
        kind = obj.get("kind")
        if action == "Roshan":
            window = args.current_roshan_window
            base = 0.82
        elif kind in {"barracks", "ancient"}:
            window = args.current_barracks_window
            base = 0.83
        else:
            window = args.current_tower_window
            base = 0.68
        if age > window:
            continue
        out.append(
            candidate(
                action,
                source=f"recent_{kind}",
                confidence=confidence_decay(base, age, window),
                description=f"Visible recent objective supports {action}: {obj.get('description')}",
                t=t,
                event_time_value=as_float(obj.get("time"), t),
                details=obj,
            )
        )


def add_fight_candidates(row: dict[str, Any], out: list[dict[str, Any]], args: argparse.Namespace) -> None:
    state, t, _ = state_time_team(row)
    team_kills_45 = visible_recent(state.get("recent_team_kills") or [], t, 45)
    enemy_kills_45 = visible_recent(state.get("recent_enemy_kills") or [], t, 45)
    objectives_60 = meaningful_objectives(row, 60)

    for tf in completed_teamfights(row, args.current_fight_window):
        deaths = int(as_float(tf.get("deaths")))
        if deaths < args.current_teamfight_deaths:
            continue
        age = event_age(t, tf, "end")
        out.append(
            candidate(
                "Team Fight",
                source="recent_completed_teamfight",
                confidence=confidence_decay(0.76 if deaths >= 4 else 0.68, age, args.current_fight_window),
                description=f"Visible completed fight with {deaths} deaths supports Team Fight.",
                t=t,
                event_time_value=as_float(tf.get("start"), t),
                details={
                    "start": int(as_float(tf.get("start"), t)),
                    "end": int(as_float(tf.get("end"), t)),
                    "deaths": deaths,
                    "team_deaths": int(as_float(tf.get("team_deaths"))),
                    "enemy_deaths": int(as_float(tf.get("enemy_deaths"))),
                },
            )
        )

    total_kills = len(team_kills_45) + len(enemy_kills_45)
    if total_kills >= args.current_teamfight_kill_cluster and not any(item["action"] == "Team Fight" for item in out):
        out.append(
            candidate(
                "Team Fight",
                source="recent_observed_kill_cluster",
                confidence=0.62,
                description="Observed kills in the last 45 seconds form a current fight cluster.",
                t=t,
                details={"team_kills_45": len(team_kills_45), "enemy_kills_45": len(enemy_kills_45)},
            )
        )

    if (
        1 <= len(team_kills_45) <= 2
        and len(enemy_kills_45) == 0
        and not objectives_60
        and not completed_teamfights(row, args.current_fight_window)
        and not any(item["action"] == "Team Fight" and item["confidence"] >= 0.55 for item in out)
    ):
        out.append(
            candidate(
                "Pickoff",
                source="strict_recent_isolated_kill",
                confidence=0.62 if len(team_kills_45) == 1 else 0.58,
                description="A 45-second isolated team kill without enemy trade, objective, or completed fight supports Pickoff.",
                t=t,
                event_time_value=as_float(team_kills_45[-1].get("time"), t),
                details={"recent_team_kills_45": team_kills_45},
            )
        )


def add_map_pressure_candidates(row: dict[str, Any], out: list[dict[str, Any]], args: argparse.Namespace) -> None:
    state, t, team = state_time_team(row)
    own, enemy = building_counts(state, team)
    gold = as_float(state.get("team_gold_advantage"))
    xp = as_float(state.get("team_xp_advantage"))
    counts = kill_counts(row)
    recent_objectives_90 = len(meaningful_objectives(row, 90))

    own_barracks = as_float(own.get("barracks_lost"))
    enemy_barracks = as_float(enemy.get("barracks_lost"))
    if enemy_barracks > own_barracks and (
        gold >= args.base_gold_threshold
        or xp >= args.base_xp_threshold
        or counts["team_kills_90"] >= counts["enemy_kills_90"] + 2
    ):
        out.append(
            candidate(
                "Push Barracks",
                source="current_base_pressure",
                confidence=0.58 + min(0.18, max(gold, xp) / 80000),
                description="Enemy barracks damage plus current advantage suggests continued high-ground pressure.",
                t=t,
                details={"own_barracks_lost": own_barracks, "enemy_barracks_lost": enemy_barracks, "gold_adv": gold, "xp_adv": xp},
            )
        )
    if own_barracks > enemy_barracks and (
        gold <= -args.base_gold_threshold
        or xp <= -args.base_xp_threshold
        or counts["enemy_kills_90"] >= counts["team_kills_90"] + 2
    ):
        out.append(
            candidate(
                "Defend Barracks",
                source="current_base_pressure",
                confidence=0.58 + min(0.18, max(abs(gold), abs(xp)) / 80000),
                description="Own barracks damage plus current disadvantage suggests high-ground defense.",
                t=t,
                details={"own_barracks_lost": own_barracks, "enemy_barracks_lost": enemy_barracks, "gold_adv": gold, "xp_adv": xp},
            )
        )

    for lane in LANES:
        own_lost = as_float(own.get(f"{lane}_towers_lost"))
        enemy_lost = as_float(enemy.get(f"{lane}_towers_lost"))
        diff = enemy_lost - own_lost
        if diff >= 1 and (
            gold >= args.lane_gold_threshold
            or xp >= args.lane_xp_threshold
            or counts["team_kills_90"] >= counts["enemy_kills_90"] + args.lane_kill_diff_threshold
            or recent_objectives_90 > 0
        ):
            action = f"Push {LANE_TITLE[lane]} Tower"
            out.append(
                candidate(
                    action,
                    source="current_lane_pressure",
                    confidence=0.46 + min(0.14, max(gold, xp) / 90000) + min(0.08, max(0, diff - 1) * 0.04),
                    description=f"Current {lane} lane structure state favors pressure on enemy towers.",
                    t=t,
                    details={"lane": lane, "own_towers_lost": own_lost, "enemy_towers_lost": enemy_lost, "gold_adv": gold, "xp_adv": xp},
                )
            )
        if diff <= -1 and (
            gold <= -args.lane_gold_threshold
            or xp <= -args.lane_xp_threshold
            or counts["enemy_kills_90"] >= counts["team_kills_90"] + args.lane_kill_diff_threshold
            or recent_objectives_90 > 0
        ):
            action = f"Defend {LANE_TITLE[lane]} Tower"
            out.append(
                candidate(
                    action,
                    source="current_lane_pressure",
                    confidence=0.46 + min(0.14, max(abs(gold), abs(xp)) / 90000) + min(0.08, max(0, abs(diff) - 1) * 0.04),
                    description=f"Current {lane} lane structure state indicates defensive pressure.",
                    t=t,
                    details={"lane": lane, "own_towers_lost": own_lost, "enemy_towers_lost": enemy_lost, "gold_adv": gold, "xp_adv": xp},
                )
            )


def add_roshan_candidate(row: dict[str, Any], out: list[dict[str, Any]], args: argparse.Namespace) -> None:
    state, t, _ = state_time_team(row)
    sig = roshan_signal(row, args)
    if sig["recent_roshan_taken"]:
        return
    if not sig["advantage_roshan_window"]:
        return
    if any(item["action"] == "Team Fight" and item["confidence"] >= args.fight_blocks_roshan_confidence for item in out):
        return
    gold = as_float(state.get("team_gold_advantage"))
    xp = as_float(state.get("team_xp_advantage"))
    out.append(
        candidate(
            "Roshan",
            source="current_roshan_window",
            confidence=0.5 + min(0.12, max(gold, xp) / 120000),
            priority=args.current_roshan_priority,
            description="Current advantage and recent kill edge create a visible but non-objective Roshan window.",
            t=t,
            details=sig,
        )
    )


def add_support_candidates(row: dict[str, Any], out: list[dict[str, Any]], args: argparse.Namespace) -> None:
    state, t, _ = state_time_team(row)
    vision_45 = visible_recent(state.get("recent_vision_events") or [], t, 45)
    vision_90 = visible_recent(state.get("recent_vision_events") or [], t, 90)
    runes_45 = visible_recent(state.get("recent_rune_events") or [], t, 45)
    if vision_45:
        out.append(
            candidate(
                "Vision",
                source="recent_vision_activity",
                confidence=min(0.58, 0.36 + 0.04 * len(vision_45)),
                description="Recent visible ward or deward activity supports Vision as a support action.",
                t=t,
                event_time_value=as_float(vision_45[-1].get("time"), t),
                details={"events_45": vision_45[-5:], "events_90_count": len(vision_90)},
            )
        )
    if runes_45:
        out.append(
            candidate(
                "Rune",
                source="recent_rune_activity",
                confidence=min(0.52, 0.36 + 0.05 * len(runes_45)),
                description="Recent visible rune activity supports Rune as a support action.",
                t=t,
                event_time_value=as_float(runes_45[-1].get("time"), t),
                details={"events_45": runes_45[-5:]},
            )
        )


def add_farm_fallback(row: dict[str, Any], out: list[dict[str, Any]]) -> None:
    state, t, _ = state_time_team(row)
    stats = team_stats(state, "team")
    growth = farm_growth_score(state)
    confidence = 0.42 + min(0.16, max(0.0, growth) / 30000.0)
    out.append(
        candidate(
            "Farm",
            source="current_farm_fallback",
            confidence=confidence,
            description="No stronger current objective, fight, or pressure signal dominates; prioritize resource growth.",
            t=t,
            details={
                "recent_gold_delta": stats["recent_gold_delta"],
                "recent_xp_delta": stats["recent_xp_delta"],
                "recent_lh_delta": stats["recent_lh_delta"],
                "resource_growth_score": round(growth, 3),
            },
        )
    )


def sort_candidates(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(candidates, key=lambda item: (item["priority"], item["confidence"], item["event_time"]), reverse=True)


def choose_labels(candidates: list[dict[str, Any]], args: argparse.Namespace) -> tuple[str, list[str], dict[str, Any], list[dict[str, Any]], float, str]:
    ordered = sort_candidates(candidates)
    core = [item for item in ordered if item["action"] not in SUPPORT_ACTIONS | FALLBACK_ACTIONS]
    support = [item for item in ordered if item["action"] in SUPPORT_ACTIONS]
    fallback = [item for item in ordered if item["action"] in FALLBACK_ACTIONS]

    label_mode = "core"
    if core:
        primary_item = core[0]
    elif args.allow_support_primary and support and support[0]["confidence"] >= args.min_support_primary_confidence:
        primary_item = support[0]
        label_mode = "support_primary"
    else:
        primary_item = fallback[0] if fallback else ordered[0]
        label_mode = "fallback"

    primary = str(primary_item["action"])
    secondary: list[str] = []
    for item in support + [x for x in core if x["action"] != primary]:
        action = str(item["action"])
        if action != primary and action not in secondary and item["confidence"] >= args.min_secondary_confidence:
            secondary.append(action)
        if len(secondary) >= args.max_secondary_actions:
            break

    return primary, secondary, primary_item, ordered[:12], float(primary_item["confidence"]), label_mode


def build_candidates(row: dict[str, Any], args: argparse.Namespace) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    add_recent_objective_candidates(row, candidates, args)
    add_fight_candidates(row, candidates, args)
    add_map_pressure_candidates(row, candidates, args)
    add_roshan_candidate(row, candidates, args)
    add_support_candidates(row, candidates, args)
    add_farm_fallback(row, candidates)
    return sort_candidates(candidates)


def label_quality(confidence: float, label_mode: str, primary: str) -> tuple[str, float, bool, list[str]]:
    reasons: list[str] = []
    if label_mode == "fallback":
        reasons.append("fallback_current_intent")
    if primary in SUPPORT_ACTIONS:
        reasons.append("support_action_as_primary")
    if confidence >= 0.68 and label_mode == "core":
        return "high", 1.0, True, reasons
    if confidence >= 0.5:
        return "medium", 0.75 if label_mode == "core" else 0.55, True, reasons
    return "low", 0.35, True, reasons + ["low_confidence_current_intent"]


def answer_text(primary: str, secondary: list[str]) -> str:
    return ", ".join([primary] + secondary)


def boundary_summary(out: dict[str, Any], evidence: dict[str, Any]) -> str:
    features = ((out.get("tig_rich_state") or {}).get("decision_features") or {})
    fight = features.get("fight_signal") or {}
    pickoff = features.get("pickoff_signal") or {}
    farm = features.get("farm_signal") or {}
    action = str(evidence.get("action") or "")
    if action == "Pickoff":
        return f"pickoff_ok={pickoff.get('is_candidate')}, team_kills_45={pickoff.get('team_kills_45')}, enemy_kills_45={pickoff.get('enemy_kills_45')}"
    if action == "Farm":
        return f"farm_fallback={farm.get('is_fallback_candidate')}, pickoff_blocked={pickoff.get('blocked_by')}, fight={fight.get('strength')}"
    if action == "Team Fight":
        return f"fight={fight.get('strength')}, kills45={fight.get('total_kills_45')}, completed_fights60={fight.get('completed_teamfights_60')}"
    if action == "Roshan":
        roshan = ((features.get("objective_pressure") or {}).get("roshan") or {})
        return f"roshan_recent={roshan.get('recent_roshan_taken')}, roshan_window={roshan.get('advantage_roshan_window')}, fight={fight.get('strength')}"
    return f"source={evidence.get('source')}, fight={fight.get('strength')}, pickoff_ok={pickoff.get('is_candidate')}"


def short_think(out: dict[str, Any], evidence: dict[str, Any], secondary: list[str]) -> str:
    state = out.get("state") or {}
    action = evidence.get("action")
    source = evidence.get("source")
    secondary_text = f" Secondary action: {', '.join(secondary)}." if secondary else ""
    return (
        f"The current-intent action is {action}, using visible source {source}; "
        f"gold_adv={state.get('team_gold_advantage')}, xp_adv={state.get('team_xp_advantage')}. "
        f"Boundary check: {boundary_summary(out, evidence)}."
        f"{secondary_text}"
    )


def transform_row(row: dict[str, Any], action_names: list[str], args: argparse.Namespace) -> dict[str, Any]:
    candidates = build_candidates(row, args)
    primary, secondary, evidence, top_candidates, confidence, mode = choose_labels(candidates, args)
    quality, weight, keep, reasons = label_quality(confidence, mode, primary)

    out = dict(row)
    for key in ("future_summary", "label_evidence", "all_label_candidates", "all_clean_label_candidates"):
        out.pop(key, None)
    out["dataset"] = "opendota_pro_tig_v4_5_decision_features"
    out["v4_5_policy"] = {
        "reference": "V4.5 decision-feature prompt plus stricter current-intent label boundaries.",
        "input_state": "V4.3 rich state plus V4.5 decision_features; teamfight summaries are prompt-visible only after their end time.",
        "label_rule": "Primary and secondary actions are generated from current and recent visible state only.",
        "boundary_changes": [
            "Pickoff requires a strict 45-second isolated-kill window.",
            "Team Fight uses completed current fights or observed kill clusters, not future teamfight final summaries.",
            "Speculative Roshan windows are lower priority than strong current fight signals.",
            "Lane pressure thresholds are slightly stricter to reduce tower-vs-fight ambiguity.",
        ],
        "support_policy": "Vision and Rune are secondary by default and become primary only when no core action is visible.",
    }
    out["primary_action"] = primary
    out["secondary_actions"] = secondary
    out["gt_action"] = primary
    out["gt_actions"] = [primary] + secondary
    out["label_evidence_clean"] = evidence
    out["all_clean_label_candidates"] = top_candidates
    out["label_confidence"] = round(confidence, 3)
    out["label_quality"] = quality
    out["sample_weight"] = weight
    out["sample_keep"] = keep
    out["quality_reasons"] = reasons
    out["action_success"] = "current_intent_label_v4_5"
    out["tig_rich_state"] = build_tig_rich_state(out, args)
    out["prompt"] = build_prompt(out["tig_rich_state"], action_names, max_secondary=args.max_secondary_actions)
    target = f"<think>{short_think(out, evidence, secondary)}</think>\n<answer>{answer_text(primary, secondary)}</answer>"
    out["messages"] = [
        {"role": "user", "content": out["prompt"]},
        {"role": "assistant", "content": target},
    ]
    return out


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "rows": len(rows),
        "primary_action_counts": dict(sorted(Counter(row.get("primary_action") for row in rows).items())),
        "secondary_action_counts": dict(sorted(Counter(action for row in rows for action in row.get("secondary_actions") or []).items())),
        "label_quality_counts": dict(sorted(Counter(row.get("label_quality") for row in rows).items())),
        "label_source_counts": dict(sorted(Counter((row.get("label_evidence_clean") or {}).get("source") for row in rows).items())),
    }


def balanced_sample(rows: list[dict[str, Any]], per_action: int, seed: int) -> list[dict[str, Any]]:
    if per_action <= 0:
        return list(rows)
    rng = random.Random(seed)
    buckets: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        buckets.setdefault(str(row.get("primary_action")), []).append(row)
    out: list[dict[str, Any]] = []
    for action in sorted(buckets):
        bucket = buckets[action]
        if len(bucket) >= per_action:
            out.extend(rng.sample(bucket, per_action))
        else:
            out.extend(bucket)
            out.extend(rng.choice(bucket) for _ in range(per_action - len(bucket)))
    rng.shuffle(out)
    return out


def token_stats(path: Path, model_name_or_path: str, max_rows: int) -> dict[str, Any]:
    if not model_name_or_path:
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
    parser = argparse.ArgumentParser(description="Build V4.5 decision-feature current-intent labels from clean visible state.")
    parser.add_argument("--input_dir", type=Path, default=Path("data_tig/opendota_pro_200_tig_v4_3_clean_rich_state"))
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--action_space", type=Path, default=Path("configs/action_space_opendota_v2.yaml"))
    parser.add_argument("--max_secondary_actions", type=int, default=1)
    parser.add_argument("--balance_per_action", type=int, default=600)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow_support_primary", action="store_true", help="Allow Vision/Rune as primary when no core action is visible. Default keeps them secondary-only.")
    parser.add_argument("--min_support_primary_confidence", type=float, default=0.48)
    parser.add_argument("--min_secondary_confidence", type=float, default=0.34)
    parser.add_argument("--current_tower_window", type=int, default=75)
    parser.add_argument("--current_barracks_window", type=int, default=120)
    parser.add_argument("--current_roshan_window", type=int, default=120)
    parser.add_argument("--current_fight_window", type=int, default=60)
    parser.add_argument("--current_teamfight_deaths", type=int, default=2)
    parser.add_argument("--current_teamfight_kill_cluster", type=int, default=3)
    parser.add_argument("--min_roshan_time", type=int, default=900)
    parser.add_argument("--lane_gold_threshold", type=float, default=2000)
    parser.add_argument("--lane_xp_threshold", type=float, default=3000)
    parser.add_argument("--lane_kill_diff_threshold", type=int, default=1)
    parser.add_argument("--base_gold_threshold", type=float, default=2500)
    parser.add_argument("--base_xp_threshold", type=float, default=4000)
    parser.add_argument("--roshan_gold_threshold", type=float, default=6000)
    parser.add_argument("--roshan_xp_threshold", type=float, default=8500)
    parser.add_argument("--roshan_kill_diff_threshold", type=int, default=2)
    parser.add_argument("--fight_blocks_roshan_confidence", type=float, default=0.62)
    parser.add_argument("--current_roshan_priority", type=int, default=76)
    parser.add_argument("--tokenizer_model", default="")
    parser.add_argument("--token_check_rows", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    action_names = v2.load_action_names(args.action_space)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for stale in args.output_dir.glob("sft_*.jsonl"):
        stale.unlink()

    file_map = {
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
        "policy": {
            "name": "V4.5-decision-features",
            "no_future_backfill": True,
            "prompt_changes": [
                "Adds decision_features for fight/pickoff/objective/farm boundaries.",
                "Sanitizes prompt-visible teamfight summaries to completed fights only.",
                "Exposes explicit boundary_rules without exposing label candidates.",
            ],
            "label_changes": [
                "Strict Pickoff 45-second isolated kill boundary.",
                "Team Fight no longer uses future teamfight end/death summaries.",
                "Speculative Roshan and lane-pressure labels are less likely to override strong fight signals.",
            ],
        },
        "files": {},
        "token_stats": {},
    }

    for key, name in file_map.items():
        src = args.input_dir / name
        if not src.exists():
            continue
        rows = [transform_row(row, action_names, args) for row in read_jsonl(src)]
        transformed[key] = rows
        dst = args.output_dir / name
        write_jsonl(dst, rows)
        summary["files"][key] = {"source": str(src), "path": str(dst), **summarize(rows)}
        if args.tokenizer_model and args.token_check_rows != 0:
            summary["token_stats"][key] = token_stats(dst, args.tokenizer_model, args.token_check_rows)

    if "train_positive" in transformed:
        balanced = balanced_sample(transformed["train_positive"], args.balance_per_action, args.seed)
        dst = args.output_dir / "sft_train_balanced.jsonl"
        write_jsonl(dst, balanced)
        summary["files"]["train_balanced"] = {
            "source": "rebalance(sft_train_positive.jsonl)",
            "path": str(dst),
            "balance_per_action": args.balance_per_action,
            **summarize(balanced),
        }
        if args.tokenizer_model and args.token_check_rows != 0:
            summary["token_stats"]["train_balanced"] = token_stats(dst, args.tokenizer_model, args.token_check_rows)

    (args.output_dir / "build_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
