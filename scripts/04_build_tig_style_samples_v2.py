from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml


TEAMS = ("Radiant", "Dire")
TEAM_TO_DOTA_ID = {"Radiant": 2, "Dire": 3}
LANES = ("top", "mid", "bot")
CRITICAL_ITEMS = {
    "aegis",
    "aghanims_shard",
    "ultimate_scepter",
    "black_king_bar",
    "blink",
    "butterfly",
    "desolator",
    "diffusal_blade",
    "force_staff",
    "glimmer_cape",
    "greater_crit",
    "heart",
    "heavens_halberd",
    "hurricane_pike",
    "lesser_crit",
    "lotus_orb",
    "manta",
    "monkey_king_bar",
    "orchid",
    "pipe",
    "refresher",
    "satanic",
    "sheepstick",
    "shivas_guard",
    "sphere",
    "travel_boots",
    "travel_boots_2",
}

HERO_NAMES = {
    1: "Anti-Mage",
    2: "Axe",
    3: "Bane",
    4: "Bloodseeker",
    5: "Crystal Maiden",
    6: "Drow Ranger",
    7: "Earthshaker",
    8: "Juggernaut",
    9: "Mirana",
    10: "Morphling",
    11: "Shadow Fiend",
    12: "Phantom Lancer",
    13: "Puck",
    14: "Pudge",
    15: "Razor",
    16: "Sand King",
    17: "Storm Spirit",
    18: "Sven",
    19: "Tiny",
    20: "Vengeful Spirit",
    21: "Windranger",
    22: "Zeus",
    23: "Kunkka",
    25: "Lina",
    26: "Lion",
    27: "Shadow Shaman",
    28: "Slardar",
    29: "Tidehunter",
    30: "Witch Doctor",
    31: "Lich",
    32: "Riki",
    33: "Enigma",
    34: "Tinker",
    35: "Sniper",
    36: "Necrophos",
    37: "Warlock",
    38: "Beastmaster",
    39: "Queen of Pain",
    40: "Venomancer",
    41: "Faceless Void",
    42: "Wraith King",
    43: "Death Prophet",
    44: "Phantom Assassin",
    45: "Pugna",
    46: "Templar Assassin",
    47: "Viper",
    48: "Luna",
    49: "Dragon Knight",
    50: "Dazzle",
    51: "Clockwerk",
    52: "Leshrac",
    53: "Nature's Prophet",
    54: "Lifestealer",
    55: "Dark Seer",
    56: "Clinkz",
    57: "Omniknight",
    58: "Enchantress",
    59: "Huskar",
    60: "Night Stalker",
    61: "Broodmother",
    62: "Bounty Hunter",
    63: "Weaver",
    64: "Jakiro",
    65: "Batrider",
    66: "Chen",
    67: "Spectre",
    68: "Ancient Apparition",
    69: "Doom",
    70: "Ursa",
    71: "Spirit Breaker",
    72: "Gyrocopter",
    73: "Alchemist",
    74: "Invoker",
    75: "Silencer",
    76: "Outworld Devourer",
    77: "Lycan",
    78: "Brewmaster",
    79: "Shadow Demon",
    80: "Lone Druid",
    81: "Chaos Knight",
    82: "Meepo",
    83: "Treant Protector",
    84: "Ogre Magi",
    85: "Undying",
    86: "Rubick",
    87: "Disruptor",
    88: "Nyx Assassin",
    89: "Naga Siren",
    90: "Keeper of the Light",
    91: "Io",
    92: "Visage",
    93: "Slark",
    94: "Medusa",
    95: "Troll Warlord",
    96: "Centaur Warrunner",
    97: "Magnus",
    98: "Timbersaw",
    99: "Bristleback",
    100: "Tusk",
    101: "Skywrath Mage",
    102: "Abaddon",
    103: "Elder Titan",
    104: "Legion Commander",
    105: "Techies",
    106: "Ember Spirit",
    107: "Earth Spirit",
    108: "Underlord",
    109: "Terrorblade",
    110: "Phoenix",
    111: "Oracle",
    112: "Winter Wyvern",
    113: "Arc Warden",
    114: "Monkey King",
    119: "Dark Willow",
    120: "Pangolier",
    121: "Grimstroke",
    123: "Hoodwink",
    126: "Void Spirit",
    128: "Snapfire",
    129: "Mars",
    131: "Ring Master",
    135: "Dawnbreaker",
    136: "Marci",
    137: "Primal Beast",
    138: "Muerta",
    145: "Kez",
    155: "Largo",
}

SPECIAL_NPC_HERO_NAMES = {
    "npc_dota_hero_antimage": "Anti-Mage",
    "npc_dota_hero_nevermore": "Shadow Fiend",
    "npc_dota_hero_vengefulspirit": "Vengeful Spirit",
    "npc_dota_hero_windrunner": "Windranger",
    "npc_dota_hero_zuus": "Zeus",
    "npc_dota_hero_necrolyte": "Necrophos",
    "npc_dota_hero_skeleton_king": "Wraith King",
    "npc_dota_hero_rattletrap": "Clockwerk",
    "npc_dota_hero_furion": "Nature's Prophet",
    "npc_dota_hero_life_stealer": "Lifestealer",
    "npc_dota_hero_doom_bringer": "Doom",
    "npc_dota_hero_obsidian_destroyer": "Outworld Devourer",
    "npc_dota_hero_wisp": "Io",
    "npc_dota_hero_centaur": "Centaur Warrunner",
    "npc_dota_hero_magnataur": "Magnus",
    "npc_dota_hero_shredder": "Timbersaw",
    "npc_dota_hero_abyssal_underlord": "Underlord",
}

ITEM_ALIASES = {
    "aegis": "Aegis",
    "aghanims_shard": "Aghanim's Shard",
    "ultimate_scepter": "Aghanim's Scepter",
    "black_king_bar": "Black King Bar",
    "blink": "Blink Dagger",
    "greater_crit": "Daedalus",
    "heavens_halberd": "Heaven's Halberd",
    "lesser_crit": "Crystalys",
    "monkey_king_bar": "Monkey King Bar",
    "pipe": "Pipe of Insight",
    "sheepstick": "Scythe of Vyse",
    "shivas_guard": "Shiva's Guard",
    "sphere": "Linken's Sphere",
    "travel_boots": "Boots of Travel",
    "travel_boots_2": "Boots of Travel 2",
}

RUNE_NAMES = {
    "0": "double damage rune",
    "1": "haste rune",
    "2": "illusion rune",
    "3": "invisibility rune",
    "4": "regeneration rune",
    "5": "bounty rune",
    "6": "arcane rune",
    "7": "water rune",
}


ACTION_PRIORITY = {
    "Defend Ancient": 100,
    "Push Ancient": 98,
    "Defend Barracks": 92,
    "Push Barracks": 90,
    "Roshan": 84,
    "Team Fight": 78,
    "Defend Mid Tower": 72,
    "Defend Top Tower": 70,
    "Defend Bot Tower": 70,
    "Push Mid Tower": 66,
    "Push Top Tower": 64,
    "Push Bot Tower": 64,
    "Pickoff": 54,
    "Vision": 42,
    "Rune": 34,
    "Farm": 10,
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
    "Pickoff": 45,
    "Vision": 30,
    "Rune": 30,
}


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


def load_action_names(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return [item["name"] for item in cfg["actions"]]


def other_team(team: str) -> str:
    return "Dire" if team == "Radiant" else "Radiant"


def side_from_player_slot(value: Any) -> str | None:
    if value is None:
        return None
    try:
        slot = int(value)
    except (TypeError, ValueError):
        return None
    if 0 <= slot <= 4:
        return "Radiant"
    if 5 <= slot <= 9 or slot >= 128:
        return "Dire"
    return None


def side_from_team_id(value: Any) -> str | None:
    try:
        team_id = int(value)
    except (TypeError, ValueError):
        return None
    if team_id == TEAM_TO_DOTA_ID["Radiant"]:
        return "Radiant"
    if team_id == TEAM_TO_DOTA_ID["Dire"]:
        return "Dire"
    return None


def team_players(match: dict[str, Any], team: str) -> list[dict[str, Any]]:
    rows = []
    for player in match.get("players") or []:
        if not isinstance(player, dict):
            continue
        is_radiant = bool(player.get("isRadiant"))
        if (team == "Radiant" and is_radiant) or (team == "Dire" and not is_radiant):
            rows.append(player)
    return rows


def team_hero_ids(match: dict[str, Any], team: str) -> list[int]:
    ids = []
    for player in team_players(match, team):
        hero_id = player.get("hero_id")
        if isinstance(hero_id, int):
            ids.append(hero_id)
    return ids


def player_slot_to_index(value: Any) -> int | None:
    try:
        slot = int(value)
    except (TypeError, ValueError):
        return None
    if 0 <= slot <= 4:
        return slot
    if 5 <= slot <= 9:
        return slot
    if 128 <= slot <= 132:
        return slot - 123
    return None


def minute_value(values: Any, t: int) -> int | float | None:
    if not isinstance(values, list) or not values:
        return None
    idx = max(0, min(len(values) - 1, int(t // 60)))
    value = values[idx]
    if isinstance(value, (int, float)):
        return value
    return None


def series_delta(values: Any, t: int, window: int) -> int | float | None:
    if not isinstance(values, list) or not values:
        return None
    cur = minute_value(values, t)
    prev = minute_value(values, max(0, t - window))
    if isinstance(cur, (int, float)) and isinstance(prev, (int, float)):
        return cur - prev
    return None


def team_signed(value: int | float | None, team: str) -> int | float | None:
    if value is None:
        return None
    return value if team == "Radiant" else -value


def objective_kind(obj: dict[str, Any]) -> str:
    text = " ".join(str(obj.get(key, "")) for key in ("type", "key", "unit")).lower()
    if "roshan" in text:
        return "roshan"
    if "fort" in text:
        return "ancient"
    if "rax" in text or "barracks" in text:
        return "barracks"
    if "building_kill" in text or "tower" in text:
        if "tower" in text:
            return "tower"
        return "building"
    if "firstblood" in text:
        return "first_blood"
    return str(obj.get("type", "objective"))


def building_owner(obj: dict[str, Any]) -> str | None:
    key = str(obj.get("key", "")).lower()
    if "badguys" in key:
        return "Dire"
    if "goodguys" in key:
        return "Radiant"
    return None


def building_lane(obj: dict[str, Any]) -> str | None:
    key = str(obj.get("key", "")).lower()
    for lane in LANES:
        if f"_{lane}" in key:
            return lane
    return None


def objective_actor(obj: dict[str, Any]) -> str | None:
    side = side_from_team_id(obj.get("team"))
    if side is not None:
        return side
    for key in ("player_slot", "slot"):
        side = side_from_player_slot(obj.get(key))
        if side is not None:
            return side
    owner = building_owner(obj)
    if owner is not None:
        return other_team(owner)
    return None


def objective_description(obj: dict[str, Any]) -> str:
    kind = obj.get("_kind") or objective_kind(obj)
    actor = objective_actor(obj) or "Unknown"
    key = obj.get("key")
    if kind in {"tower", "barracks", "ancient", "building"}:
        owner = building_owner(obj) or "Unknown"
        return f"{actor} destroyed {owner} {kind}: {key}"
    if kind == "roshan":
        return f"{actor} secured Roshan-related objective"
    return f"{kind}: {key or obj.get('type')}"


def compact_objective(obj: dict[str, Any]) -> dict[str, Any]:
    return {
        "time": obj["_time"],
        "kind": obj["_kind"],
        "actor": obj.get("_actor"),
        "building_owner": obj.get("_building_owner"),
        "lane": obj.get("_lane"),
        "description": obj.get("_description"),
    }


def iter_objectives(match: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for obj in match.get("objectives") or []:
        if not isinstance(obj, dict):
            continue
        try:
            t = int(obj.get("time"))
        except (TypeError, ValueError):
            continue
        item = dict(obj)
        item["_time"] = t
        item["_kind"] = objective_kind(item)
        item["_actor"] = objective_actor(item)
        item["_building_owner"] = building_owner(item)
        item["_lane"] = building_lane(item)
        item["_description"] = objective_description(item)
        rows.append(item)
    return sorted(rows, key=lambda x: x["_time"])


def summarize_teamfight(tf: dict[str, Any]) -> dict[str, Any]:
    players = tf.get("players") if isinstance(tf.get("players"), list) else []
    radiant_players = players[:5]
    dire_players = players[5:10]

    def total(items: list[dict[str, Any]], key: str) -> int | float:
        value = 0
        for item in items:
            if isinstance(item, dict) and isinstance(item.get(key), (int, float)):
                value += item[key]
        return value

    return {
        "start": int(tf.get("start") or 0),
        "end": int(tf.get("end") or tf.get("start") or 0),
        "deaths": int(tf.get("deaths") or 0),
        "radiant_deaths": int(total(radiant_players, "deaths")),
        "dire_deaths": int(total(dire_players, "deaths")),
        "radiant_gold_delta": int(total(radiant_players, "gold_delta")),
        "dire_gold_delta": int(total(dire_players, "gold_delta")),
        "radiant_xp_delta": int(total(radiant_players, "xp_delta")),
        "dire_xp_delta": int(total(dire_players, "xp_delta")),
    }


def iter_teamfights(match: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for tf in match.get("teamfights") or []:
        if not isinstance(tf, dict):
            continue
        try:
            start = int(tf.get("start"))
        except (TypeError, ValueError):
            continue
        item = summarize_teamfight(tf)
        item["start"] = start
        rows.append(item)
    return sorted(rows, key=lambda x: x["start"])


def event_side(event: dict[str, Any]) -> str | None:
    if event.get("team") in TEAMS:
        return str(event["team"])
    return side_from_player_slot(event.get("player_slot") or event.get("slot"))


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


def action_from_building(team: str, obj: dict[str, Any]) -> str | None:
    owner = obj.get("_building_owner")
    kind = obj.get("_kind")
    lane = obj.get("_lane")
    if owner is None or kind not in {"tower", "barracks", "ancient", "building"}:
        return None
    verb = "Push" if owner == other_team(team) else "Defend"
    if kind == "ancient":
        return f"{verb} Ancient"
    if kind == "barracks":
        return f"{verb} Barracks"
    if kind in {"tower", "building"}:
        lane_name = {"top": "Top", "mid": "Mid", "bot": "Bot"}.get(lane)
        if lane_name is None:
            return None
        return f"{verb} {lane_name} Tower"
    return None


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


def player_recent_kills(player: dict[str, Any], start: int, end: int) -> list[dict[str, Any]]:
    rows = []
    for item in player.get("kills_log") or []:
        if not isinstance(item, dict):
            continue
        try:
            t = int(item.get("time"))
        except (TypeError, ValueError):
            continue
        if start <= t < end:
            rows.append({"time": t, "victim": item.get("key")})
    return rows


def team_recent_kill_events(match: dict[str, Any], team: str, start: int, end: int) -> list[dict[str, Any]]:
    rows = []
    for player in team_players(match, team):
        hero_id = player.get("hero_id")
        for item in player_recent_kills(player, start, end):
            item["killer_hero_id"] = hero_id
            rows.append(item)
    return sorted(rows, key=lambda x: x["time"])


def team_recent_logs(match: dict[str, Any], team: str, key: str, start: int, end: int) -> list[dict[str, Any]]:
    rows = []
    for player in team_players(match, team):
        hero_id = player.get("hero_id")
        for item in player.get(key) or []:
            if not isinstance(item, dict):
                continue
            try:
                t = int(item.get("time"))
            except (TypeError, ValueError):
                continue
            if start <= t < end:
                compact = {k: item.get(k) for k in ("time", "key", "x", "y", "type", "attackername") if k in item}
                compact["hero_id"] = hero_id
                rows.append(compact)
    return sorted(rows, key=lambda x: x["time"])


def build_label_candidates(
    *,
    match: dict[str, Any],
    team: str,
    sample_times: list[int],
    objectives: list[dict[str, Any]],
    teamfights: list[dict[str, Any]],
    min_teamfight_deaths: int,
    min_pickoff_kills: int,
) -> dict[int, list[dict[str, Any]]]:
    bucket: dict[int, list[dict[str, Any]]] = defaultdict(list)

    for obj in objectives:
        event_time = obj["_time"]
        if event_time < 0:
            continue
        if obj["_kind"] == "roshan":
            actor = obj.get("_actor")
            action_team = actor if actor in TEAMS else team
            if action_team == team:
                add_candidate(
                    bucket,
                    action="Roshan",
                    event_time=event_time,
                    sample_times=sample_times,
                    source="future_roshan",
                    team=team,
                    description=obj["_description"],
                    details=compact_objective(obj),
                )
            continue

        action = action_from_building(team, obj)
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
            details=compact_objective(obj),
        )

    for tf in teamfights:
        if tf["deaths"] < min_teamfight_deaths:
            continue
        event_time = tf["start"]
        add_candidate(
            bucket,
            action="Team Fight",
            event_time=event_time,
            sample_times=sample_times,
            source="future_teamfight",
            team=team,
            description=f"Team fight with {tf['deaths']} deaths",
            details=tf,
            confidence=0.82,
        )

    for player in team_players(match, team):
        for kill in player.get("kills_log") or []:
            if not isinstance(kill, dict):
                continue
            try:
                event_time = int(kill.get("time"))
            except (TypeError, ValueError):
                continue
            in_large_tf = any(tf["start"] <= event_time <= tf["end"] and tf["deaths"] >= min_teamfight_deaths for tf in teamfights)
            if event_time < 0 or in_large_tf:
                continue
            add_candidate(
                bucket,
                action="Pickoff",
                event_time=event_time,
                sample_times=sample_times,
                source="future_pickoff",
                team=team,
                description=f"Isolated kill by hero {player.get('hero_id')}",
                details={"time": event_time, "killer_hero_id": player.get("hero_id"), "victim": kill.get("key")},
                confidence=0.68,
            )

    for log_key, source in (("obs_log", "future_observer_ward"), ("sen_log", "future_sentry_ward"), ("obs_left_log", "future_deward"), ("sen_left_log", "future_deward")):
        for event in team_recent_logs(match, team, log_key, 0, int(match.get("duration") or 0) + 1):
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
                description=f"Vision event: {source}",
                details=event,
                confidence=0.52,
            )

    for event in team_recent_logs(match, team, "runes_log", 0, int(match.get("duration") or 0) + 1):
        event_time = int(event["time"])
        if event_time < 0:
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
            confidence=0.48,
        )

    for t in sample_times:
        if bucket.get(t):
            continue
        bucket[t].append(
            {
                "time": t,
                "action": "Farm",
                "source": "default_no_higher_priority_event",
                "team": team,
                "priority": ACTION_PRIORITY["Farm"],
                "event_time": t,
                "fill_start": t,
                "fill_window": 0,
                "confidence": 0.45,
                "description": "No higher-priority objective, fight, vision, or rune event dominates this decision point.",
            }
        )

    return bucket


def choose_labels(candidates: list[dict[str, Any]], max_secondary: int) -> tuple[str, list[str], dict[str, Any], list[dict[str, Any]], float]:
    sorted_candidates = sorted(
        candidates,
        key=lambda x: (
            int(x.get("priority") or 0),
            float(x.get("confidence") or 0),
            -abs(int(x.get("event_time") or 0) - int(x.get("time") or 0)),
        ),
        reverse=True,
    )
    primary = sorted_candidates[0]["action"] if sorted_candidates else "Farm"
    secondary: list[str] = []
    for item in sorted_candidates[1:]:
        action = item["action"]
        if action != primary and action not in secondary:
            secondary.append(action)
        if len(secondary) >= max_secondary:
            break
    evidence = compact_event(sorted_candidates[0]) if sorted_candidates else {}
    confidence = float(sorted_candidates[0].get("confidence") or 0.0) if sorted_candidates else 0.0
    return primary, secondary, evidence, [compact_event(item) for item in sorted_candidates[:8]], confidence


def count_buildings(objectives: list[dict[str, Any]], t: int) -> dict[str, Any]:
    counts: dict[str, Any] = {
        "radiant": {"top_towers_lost": 0, "mid_towers_lost": 0, "bot_towers_lost": 0, "barracks_lost": 0, "ancient_lost": 0},
        "dire": {"top_towers_lost": 0, "mid_towers_lost": 0, "bot_towers_lost": 0, "barracks_lost": 0, "ancient_lost": 0},
        "roshan_kills": 0,
    }
    for obj in objectives:
        if obj["_time"] >= t:
            continue
        if obj["_kind"] == "roshan":
            counts["roshan_kills"] += 1
            continue
        owner = obj.get("_building_owner")
        if owner not in TEAMS:
            continue
        side = owner.lower()
        if obj["_kind"] == "tower":
            lane = obj.get("_lane")
            if lane in LANES:
                counts[side][f"{lane}_towers_lost"] += 1
        elif obj["_kind"] == "barracks":
            counts[side]["barracks_lost"] += 1
        elif obj["_kind"] == "ancient":
            counts[side]["ancient_lost"] += 1
    return counts


def side_building_pressure(buildings: dict[str, Any], team: str) -> dict[str, Any]:
    own = buildings[team.lower()]
    enemy = buildings[other_team(team).lower()]
    return {
        "own_towers_lost": own["top_towers_lost"] + own["mid_towers_lost"] + own["bot_towers_lost"],
        "enemy_towers_lost": enemy["top_towers_lost"] + enemy["mid_towers_lost"] + enemy["bot_towers_lost"],
        "own_barracks_lost": own["barracks_lost"],
        "enemy_barracks_lost": enemy["barracks_lost"],
        "own_ancient_lost": own["ancient_lost"],
        "enemy_ancient_lost": enemy["ancient_lost"],
    }


def player_snapshot(player: dict[str, Any], t: int, delta_window: int) -> dict[str, Any]:
    purchases = []
    for item in player.get("purchase_log") or []:
        if not isinstance(item, dict):
            continue
        try:
            item_time = int(item.get("time"))
        except (TypeError, ValueError):
            continue
        key = item.get("key")
        if item_time <= t and key in CRITICAL_ITEMS:
            purchases.append({"item": key, "time": item_time})
    purchases = sorted(purchases, key=lambda x: x["time"])[-6:]
    return {
        "hero_id": player.get("hero_id"),
        "lane": player.get("lane"),
        "lane_role": player.get("lane_role"),
        "gold": minute_value(player.get("gold_t"), t),
        "xp": minute_value(player.get("xp_t"), t),
        "last_hits": minute_value(player.get("lh_t"), t),
        "gold_delta_recent": series_delta(player.get("gold_t"), t, delta_window),
        "xp_delta_recent": series_delta(player.get("xp_t"), t, delta_window),
        "lh_delta_recent": series_delta(player.get("lh_t"), t, delta_window),
        "critical_items": purchases,
        "total_kills_so_far": len([x for x in player.get("kills_log") or [] if isinstance(x, dict) and int(x.get("time") or -1) <= t]),
        "buybacks_so_far": len([x for x in player.get("buyback_log") or [] if isinstance(x, dict) and int(x.get("time") or -1) <= t]),
    }


def team_snapshot(match: dict[str, Any], team: str, t: int, delta_window: int) -> dict[str, Any]:
    players = [player_snapshot(player, t, delta_window) for player in team_players(match, team)]

    def total(key: str) -> int | float:
        return sum(value for item in players if isinstance((value := item.get(key)), (int, float)))

    return {
        "heroes": players,
        "total_gold": total("gold"),
        "total_xp": total("xp"),
        "total_last_hits": total("last_hits"),
        "recent_gold_delta": total("gold_delta_recent"),
        "recent_xp_delta": total("xp_delta_recent"),
        "recent_lh_delta": total("lh_delta_recent"),
        "recent_critical_item_pickups": [
            item
            for player in players
            for item in player.get("critical_items", [])
            if t - delta_window <= item["time"] <= t
        ][-10:],
    }


def game_phase(t: int) -> str:
    if t < 12 * 60:
        return "early"
    if t < 30 * 60:
        return "mid"
    return "late"


def compact_teamfight_for_team(tf: dict[str, Any], team: str) -> dict[str, Any]:
    return {
        "start": tf["start"],
        "end": tf["end"],
        "deaths": tf["deaths"],
        "team_deaths": tf["radiant_deaths"] if team == "Radiant" else tf["dire_deaths"],
        "enemy_deaths": tf["dire_deaths"] if team == "Radiant" else tf["radiant_deaths"],
        "team_gold_delta": tf["radiant_gold_delta"] if team == "Radiant" else tf["dire_gold_delta"],
        "enemy_gold_delta": tf["dire_gold_delta"] if team == "Radiant" else tf["radiant_gold_delta"],
        "team_xp_delta": tf["radiant_xp_delta"] if team == "Radiant" else tf["dire_xp_delta"],
        "enemy_xp_delta": tf["dire_xp_delta"] if team == "Radiant" else tf["radiant_xp_delta"],
    }


def advantage_bucket(value: int | float | None) -> str:
    if value is None:
        return "unknown"
    if value >= 10000:
        return "overwhelming lead"
    if value >= 5000:
        return "large lead"
    if value >= 1500:
        return "moderate lead"
    if value > -1500:
        return "roughly even"
    if value > -5000:
        return "moderate deficit"
    if value > -10000:
        return "large deficit"
    return "overwhelming deficit"


def magnitude_bucket(value: int | float | None, *, medium: int = 1500, large: int = 5000) -> str:
    if value is None:
        return "unknown"
    value = abs(value)
    if value >= large:
        return "very high"
    if value >= medium:
        return "high"
    if value > 0:
        return "modest"
    return "none"


def count_bucket(count: int | float | None, singular: str, plural: str | None = None) -> str:
    plural = plural or f"{singular}s"
    try:
        value = int(count or 0)
    except (TypeError, ValueError):
        value = 0
    if value <= 0:
        return f"no recent {plural}"
    if value == 1:
        return f"one recent {singular}"
    if value <= 3:
        return f"a few recent {plural}"
    return f"many recent {plural}"


def roshan_history(count: int | float | None) -> str:
    try:
        value = int(count or 0)
    except (TypeError, ValueError):
        value = 0
    if value <= 0:
        return "Roshan has not been secured yet"
    if value == 1:
        return "Roshan has been secured once"
    return "Roshan has been secured multiple times"


def casualty_trade_bucket(value: int | float | None) -> str:
    try:
        diff = int(value or 0)
    except (TypeError, ValueError):
        return "unknown"
    if diff >= 2:
        return "strongly favorable casualty trade"
    if diff == 1:
        return "slightly favorable casualty trade"
    if diff == 0:
        return "even casualty trade"
    if diff == -1:
        return "slightly unfavorable casualty trade"
    return "strongly unfavorable casualty trade"


def kills_so_far_bucket(value: int | float | None) -> str:
    try:
        count = int(value or 0)
    except (TypeError, ValueError):
        return "unknown kill involvement"
    if count <= 0:
        return "no kills so far"
    if count == 1:
        return "one kill so far"
    if count <= 3:
        return "a few kills so far"
    return "many kills so far"


def hero_name(value: Any) -> str:
    try:
        hero_id = int(value)
    except (TypeError, ValueError):
        return "Unknown hero"
    return HERO_NAMES.get(hero_id, f"Hero {hero_id}")


def npc_hero_name(value: Any) -> str:
    if not isinstance(value, str) or not value:
        return "Unknown hero"
    if value in SPECIAL_NPC_HERO_NAMES:
        return SPECIAL_NPC_HERO_NAMES[value]
    prefix = "npc_dota_hero_"
    if not value.startswith(prefix):
        return value
    return value[len(prefix) :].replace("_", " ").title()


def item_name(value: Any) -> str:
    if not isinstance(value, str) or not value:
        return "unknown item"
    return ITEM_ALIASES.get(value, value.replace("_", " ").title())


def rune_name(value: Any) -> str:
    text = str(value)
    return RUNE_NAMES.get(text, f"rune type {text}")


def map_area(value: Any) -> str:
    if not isinstance(value, str):
        return "unknown map area"
    try:
        x_text, y_text = value.strip("[]").split(",", 1)
        x = float(x_text)
        y = float(y_text)
    except (ValueError, TypeError):
        return "unknown map area"

    vertical = "north" if y >= 128 else "south"
    horizontal = "east" if x >= 128 else "west"
    if 110 <= x <= 146 and 110 <= y <= 146:
        return "river or central map area"
    if vertical == "north" and horizontal == "west":
        return "north-west jungle or top-side area"
    if vertical == "north" and horizontal == "east":
        return "north-east jungle or top-side area"
    if vertical == "south" and horizontal == "west":
        return "south-west jungle or bottom-side area"
    return "south-east jungle or bottom-side area"


def lane_role_name(value: Any) -> str:
    mapping = {
        1: "safe-lane/core-side role",
        2: "mid role",
        3: "off-lane/side-lane role",
        4: "roaming/support role",
    }
    try:
        return mapping.get(int(value), "unknown role")
    except (TypeError, ValueError):
        return "unknown role"


def lane_name(value: Any) -> str:
    mapping = {1: "top", 2: "mid", 3: "bottom"}
    try:
        return mapping.get(int(value), "unknown")
    except (TypeError, ValueError):
        return "unknown"


def describe_hero_pool(ids: Any) -> list[str]:
    if not isinstance(ids, list):
        return []
    return [hero_name(hero_id) for hero_id in ids]


def describe_hero(row: dict[str, Any], *, strength_key: str | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "hero": hero_name(row.get("hero_id")),
        "lane": lane_name(row.get("lane")),
        "role": lane_role_name(row.get("lane_role")),
        "key_items": [item_name(item.get("item")) for item in row.get("critical_items", [])[-3:]],
    }
    if strength_key == "gold":
        out["development"] = magnitude_bucket(row.get("gold"), medium=8000, large=18000)
    elif strength_key == "last_hits":
        out["farm_level"] = magnitude_bucket(row.get("last_hits"), medium=120, large=260)
    kills = row.get("total_kills_so_far")
    if isinstance(kills, (int, float)) and kills > 0:
        out["kill_involvement"] = kills_so_far_bucket(kills)
    buybacks = row.get("buybacks_so_far")
    if isinstance(buybacks, (int, float)) and buybacks > 0:
        out["buyback_note"] = "has already used buyback"
    return out


def top_heroes_by(rows: list[dict[str, Any]], key: str, n: int = 2) -> list[dict[str, Any]]:
    sorted_rows = sorted(
        [row for row in rows if isinstance(row.get(key), (int, float))],
        key=lambda row: row[key],
        reverse=True,
    )
    return [describe_hero(row, strength_key=key) for row in sorted_rows[:n]]


def side_building_counts(buildings: dict[str, Any], side: Any) -> dict[str, int]:
    counts = buildings.get(str(side).lower(), {}) if isinstance(buildings, dict) else {}

    def count(key: str) -> int:
        try:
            return int(counts.get(key) or 0)
        except (TypeError, ValueError):
            return 0

    return {
        "top_towers_lost": count("top_towers_lost"),
        "mid_towers_lost": count("mid_towers_lost"),
        "bot_towers_lost": count("bot_towers_lost"),
        "barracks_lost": count("barracks_lost"),
        "ancient_lost": count("ancient_lost"),
    }


def compact_lane_pressure(buildings: dict[str, Any], team: str) -> dict[str, str]:
    own = side_building_counts(buildings, team)
    enemy = side_building_counts(buildings, other_team(team))
    out = {}
    for lane in LANES:
        own_lost = own[f"{lane}_towers_lost"]
        enemy_lost = enemy[f"{lane}_towers_lost"]
        out[lane] = f"own_lost={own_lost}, enemy_lost={enemy_lost}"
    return out


def compact_lane_pressure_text(buildings: dict[str, Any], team: str) -> str:
    pressure = compact_lane_pressure(buildings, team)
    return "; ".join(f"{lane}: {pressure[lane]}" for lane in LANES)


def hero_power_line(row: dict[str, Any]) -> str:
    parts = [
        hero_name(row.get("hero_id")),
        lane_name(row.get("lane")),
    ]
    if isinstance(row.get("gold"), (int, float)):
        parts.append(f"G{int(row['gold'])}")
    if isinstance(row.get("last_hits"), (int, float)):
        parts.append(f"LH{int(row['last_hits'])}")
    if isinstance(row.get("total_kills_so_far"), (int, float)):
        parts.append(f"K{int(row['total_kills_so_far'])}")
    if isinstance(row.get("gold_delta_recent"), (int, float)):
        parts.append(f"dG{int(row['gold_delta_recent']):+d}")
    items = [item_name(item.get("item")) for item in row.get("critical_items", [])[-2:]]
    if items:
        parts.append("items=" + "/".join(items))
    return " ".join(parts)


def key_hero_lines(rows: list[dict[str, Any]], n: int = 2) -> list[str]:
    sorted_rows = sorted(
        [row for row in rows if isinstance(row.get("gold"), (int, float))],
        key=lambda row: (row.get("gold") or 0, row.get("last_hits") or 0),
        reverse=True,
    )
    return [hero_power_line(row) for row in sorted_rows[:n]]


def compact_scoreboard_text(state: dict[str, Any]) -> str:
    gold_adv = state.get("team_gold_advantage")
    xp_adv = state.get("team_xp_advantage")
    gold_text = int(gold_adv) if isinstance(gold_adv, (int, float)) else "unknown"
    xp_text = int(xp_adv) if isinstance(xp_adv, (int, float)) else "unknown"
    return f"gold_adv={gold_text} ({advantage_bucket(gold_adv)}); xp_adv={xp_text} ({advantage_bucket(xp_adv)})"


def recent_activity_counts(state: dict[str, Any]) -> dict[str, int]:
    return {
        "recent_objectives": len(state.get("recent_objectives") or []),
        "recent_teamfights": len(state.get("recent_teamfights") or []),
        "recent_team_kills": len(state.get("recent_team_kills") or []),
        "recent_enemy_kills": len(state.get("recent_enemy_kills") or []),
        "recent_vision_events": len(state.get("recent_vision_events") or []),
        "recent_rune_events": len(state.get("recent_rune_events") or []),
    }


def tempo_summary(counts: dict[str, int]) -> str:
    combat_events = counts.get("recent_teamfights", 0) + counts.get("recent_team_kills", 0) + counts.get("recent_enemy_kills", 0)
    objective_events = counts.get("recent_objectives", 0)
    if combat_events >= 5:
        return "high recent combat tempo"
    if objective_events >= 2:
        return "recent objective-heavy map movement"
    if combat_events == 0 and objective_events == 0:
        return "quiet map state with no strong recent fight or objective pressure"
    return "moderate recent map activity"


def recent_activity_text(counts: dict[str, int]) -> str:
    return (
        f"{tempo_summary(counts)}; objectives={counts.get('recent_objectives', 0)}, "
        f"fights={counts.get('recent_teamfights', 0)}, kills_for={counts.get('recent_team_kills', 0)}, "
        f"kills_against={counts.get('recent_enemy_kills', 0)}, vision={counts.get('recent_vision_events', 0)}, "
        f"runes={counts.get('recent_rune_events', 0)}"
    )


def live_snapshot(
    state: dict[str, Any],
    team_stats: dict[str, Any],
    enemy_stats: dict[str, Any],
    team_heroes: list[dict[str, Any]],
    enemy_heroes: list[dict[str, Any]],
) -> dict[str, Any]:
    counts = recent_activity_counts(state)
    buildings = state.get("map_objective_counts") or {}
    team = str(state.get("perspective_team") or "Radiant")
    return {
        "economy": compact_scoreboard_text(state),
        "tower_pressure": compact_lane_pressure_text(buildings, team),
        "team_key_heroes": key_hero_lines(team_heroes),
        "enemy_key_heroes": key_hero_lines(enemy_heroes),
        "recent_activity": recent_activity_text(counts),
    }


def summarize_building_pressure(pressure: dict[str, Any]) -> list[str]:
    notes = []
    own_towers = int(pressure.get("own_towers_lost") or 0)
    enemy_towers = int(pressure.get("enemy_towers_lost") or 0)
    own_barracks = int(pressure.get("own_barracks_lost") or 0)
    enemy_barracks = int(pressure.get("enemy_barracks_lost") or 0)
    if enemy_barracks > own_barracks:
        notes.append("the perspective team has already damaged enemy barracks more than its own")
    elif own_barracks > enemy_barracks:
        notes.append("the perspective team's barracks are under heavier damage")
    if enemy_towers > own_towers:
        notes.append("the perspective team has removed more enemy towers")
    elif own_towers > enemy_towers:
        notes.append("the perspective team has lost more towers")
    else:
        notes.append("tower losses are even")
    if own_barracks == 0 and enemy_barracks == 0:
        notes.append("no barracks have fallen yet")
    return notes


def summarize_recent_fight(fights: list[dict[str, Any]]) -> dict[str, Any]:
    if not fights:
        return {"summary": "no recent team fight in the history window"}
    fight = fights[-1]
    team_deaths = int(fight.get("team_deaths") or 0)
    enemy_deaths = int(fight.get("enemy_deaths") or 0)
    team_gold = int(fight.get("team_gold_delta") or 0)
    enemy_gold = int(fight.get("enemy_gold_delta") or 0)
    if enemy_deaths > team_deaths or team_gold > enemy_gold:
        outcome = "favorable"
    elif enemy_deaths == team_deaths and abs(team_gold - enemy_gold) <= 250:
        outcome = "even"
    else:
        outcome = "unfavorable"
    return {
        "summary": f"last recent fight was {outcome}",
        "casualty_trade": casualty_trade_bucket(enemy_deaths - team_deaths),
        "gold_trade": advantage_bucket(team_gold - enemy_gold),
    }


def summarize_events(events: list[dict[str, Any]], key: str, max_items: int = 4) -> list[Any]:
    values = []
    for event in events[-max_items:]:
        if key in event:
            values.append(event[key])
        elif "description" in event:
            values.append(event["description"])
        else:
            values.append(event)
    return values


def summarize_hero_events(events: list[dict[str, Any]], key: str, max_items: int = 4) -> list[str]:
    return [npc_hero_name(value) for value in summarize_events(events, key, max_items)]


def summarize_objective_events(events: list[dict[str, Any]], max_items: int = 5) -> list[str]:
    summaries = []
    for event in events[-max_items:]:
        text = str(event.get("description") or "")
        text = text.replace("CHAT_MESSAGE_AEGIS: CHAT_MESSAGE_AEGIS", "Aegis was claimed")
        text = text.replace("CHAT_MESSAGE_COURIER_LOST: CHAT_MESSAGE_COURIER_LOST", "a courier was killed")
        summaries.append(text)
    return summaries


def summarize_vision_events(events: list[dict[str, Any]]) -> dict[str, Any]:
    latest = []
    type_names = {
        "obs_log": "observer ward placed",
        "sen_log": "sentry ward placed",
        "obs_left_log": "observer ward removed or expired",
        "sen_left_log": "sentry ward removed or expired",
    }
    for event in events[-5:]:
        latest.append(
            {
                "event": type_names.get(str(event.get("type")), str(event.get("type") or "vision event")),
                "hero": hero_name(event.get("hero_id")),
                "area": map_area(event.get("key")),
            }
        )
    return {
        "summary": count_bucket(len(events), "ward or deward event", "ward or deward events"),
        "latest_events": latest,
    }


def summarize_rune_events(events: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "summary": count_bucket(len(events), "rune pickup", "rune pickups"),
        "latest_runes": [rune_name(value) for value in summarize_events(events, "key", 5)],
    }


def build_semantic_state(state: dict[str, Any]) -> dict[str, Any]:
    team_stats = state.get("team_stats", {})
    enemy_stats = state.get("enemy_stats", {})
    team_heroes = team_stats.get("heroes", []) if isinstance(team_stats.get("heroes"), list) else []
    enemy_heroes = enemy_stats.get("heroes", []) if isinstance(enemy_stats.get("heroes"), list) else []
    pressure = state.get("team_building_pressure", {})
    recent_objectives = state.get("recent_objectives", [])
    recent_vision = state.get("recent_vision_events", [])
    recent_runes = state.get("recent_rune_events", [])
    recent_team_kills = state.get("recent_team_kills", [])
    recent_enemy_kills = state.get("recent_enemy_kills", [])
    return {
        "match": {
            "match_id": state.get("match_id"),
            "time": f"{state.get('time_min')} minutes",
            "phase": state.get("game_phase"),
            "perspective_team": state.get("perspective_team"),
            "enemy_team": state.get("enemy_team"),
        },
        "overall_situation": {
            "gold_status": advantage_bucket(state.get("team_gold_advantage")),
            "xp_status": advantage_bucket(state.get("team_xp_advantage")),
            "building_notes": summarize_building_pressure(pressure),
            "roshan_history": roshan_history((state.get("map_objective_counts") or {}).get("roshan_kills")),
        },
        "team_profile": {
            "heroes": describe_hero_pool(state.get("team_hero_ids")),
            "strongest_gold_heroes": top_heroes_by(team_heroes, "gold"),
            "most_farmed_heroes": top_heroes_by(team_heroes, "last_hits"),
            "recent_critical_items": [
                item_name(item) for item in summarize_events(team_stats.get("recent_critical_item_pickups", []), "item", 5)
            ],
            "recent_growth": {
                "gold": advantage_bucket(team_stats.get("recent_gold_delta")),
                "xp": advantage_bucket(team_stats.get("recent_xp_delta")),
                "farm": magnitude_bucket(team_stats.get("recent_lh_delta"), medium=30, large=70),
            },
        },
        "enemy_profile": {
            "heroes": describe_hero_pool(state.get("enemy_hero_ids")),
            "strongest_gold_heroes": top_heroes_by(enemy_heroes, "gold"),
            "most_farmed_heroes": top_heroes_by(enemy_heroes, "last_hits"),
            "recent_critical_items": [
                item_name(item) for item in summarize_events(enemy_stats.get("recent_critical_item_pickups", []), "item", 5)
            ],
        },
        "recent_map_events": {
            "recent_objectives": summarize_objective_events(recent_objectives, 5),
            "recent_team_kills": summarize_hero_events(recent_team_kills, "victim", 5),
            "recent_enemy_kills": summarize_hero_events(recent_enemy_kills, "victim", 5),
            "recent_fight": summarize_recent_fight(state.get("recent_teamfights", [])),
            "vision_activity": summarize_vision_events(recent_vision),
            "rune_activity": summarize_rune_events(recent_runes),
        },
        "live_snapshot": live_snapshot(state, team_stats, enemy_stats, team_heroes, enemy_heroes),
        "decision_context": [
            "Use only the visible historical state above.",
            "Prefer objectives after favorable fights or map-control gains.",
            "Respect defensive pressure when own structures are threatened.",
            "Use Vision or Rune as secondary actions when they support the main plan.",
        ],
    }


def build_state(
    *,
    match: dict[str, Any],
    team: str,
    t: int,
    objectives: list[dict[str, Any]],
    teamfights: list[dict[str, Any]],
    history_window: int,
    delta_window: int,
) -> dict[str, Any]:
    start = max(0, t - history_window)
    buildings = count_buildings(objectives, t)
    recent_objectives = [compact_objective(obj) for obj in objectives if start <= obj["_time"] < t]
    recent_teamfights = [compact_teamfight_for_team(tf, team) for tf in teamfights if start <= tf["start"] < t]
    recent_team_kills = team_recent_kill_events(match, team, start, t)
    recent_enemy_kills = team_recent_kill_events(match, other_team(team), start, t)
    recent_vision = (
        team_recent_logs(match, team, "obs_log", start, t)
        + team_recent_logs(match, team, "sen_log", start, t)
        + team_recent_logs(match, team, "obs_left_log", start, t)
        + team_recent_logs(match, team, "sen_left_log", start, t)
    )
    recent_runes = team_recent_logs(match, team, "runes_log", start, t)
    gold_adv = minute_value(match.get("radiant_gold_adv"), t)
    xp_adv = minute_value(match.get("radiant_xp_adv"), t)
    team_stats = team_snapshot(match, team, t, delta_window)
    enemy_stats = team_snapshot(match, other_team(team), t, delta_window)
    return {
        "match_id": match.get("match_id"),
        "time_sec": t,
        "time_min": round(t / 60.0, 1),
        "game_phase": game_phase(t),
        "perspective_team": team,
        "enemy_team": other_team(team),
        "radiant_win": match.get("radiant_win"),
        "team_hero_ids": team_hero_ids(match, team),
        "enemy_hero_ids": team_hero_ids(match, other_team(team)),
        "team_gold_advantage": team_signed(gold_adv, team),
        "team_xp_advantage": team_signed(xp_adv, team),
        "team_stats": team_stats,
        "enemy_stats": enemy_stats,
        "map_objective_counts": buildings,
        "team_building_pressure": side_building_pressure(buildings, team),
        "num_past_teamfights": len([tf for tf in teamfights if tf["start"] < t]),
        "recent_objectives": recent_objectives[-8:],
        "recent_teamfights": recent_teamfights[-5:],
        "recent_team_kills": recent_team_kills[-8:],
        "recent_enemy_kills": recent_enemy_kills[-8:],
        "recent_vision_events": sorted(recent_vision, key=lambda x: x["time"])[-10:],
        "recent_rune_events": recent_runes[-8:],
    }


def future_summary(
    *,
    team: str,
    t: int,
    future_window: int,
    objectives: list[dict[str, Any]],
    teamfights: list[dict[str, Any]],
    match: dict[str, Any],
) -> dict[str, Any]:
    end = t + future_window
    return {
        "window": [t, end],
        "perspective_team": team,
        "objectives": [compact_objective(obj) for obj in objectives if t <= obj["_time"] < end][:10],
        "teamfights": [compact_teamfight_for_team(tf, team) for tf in teamfights if t <= tf["start"] < end][:5],
        "team_kills": team_recent_kill_events(match, team, t, end)[:10],
        "enemy_kills": team_recent_kill_events(match, other_team(team), t, end)[:10],
    }


def build_prompt(state: dict[str, Any], action_names: list[str], max_secondary: int) -> str:
    action_text = ", ".join(action_names)
    semantic_state = build_semantic_state(state)
    state_json = json.dumps(semantic_state, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return (
        "Given the real-time Dota 2 game state, act as the macro-strategy assistant for the perspective team "
        "and provide a decision suggestion.\n\n"
        "# Game State\n"
        f"<game_state>\n{state_json}\n</game_state>\n\n"
        "# Thinking Aspects\n"
        "Analyze map state, hero development, economy, tower status, objective timing, vision, recent fights, "
        "team composition, risk-reward balance, and special scenarios such as advantage, disadvantage, "
        "Roshan contest, high-ground defense, and base race.\n\n"
        "# Decision Selection\n"
        "After reasoning, choose the closest 1-2 non-mutually-exclusive actions from the candidate actions. "
        "Put reasoning inside <think></think>. Put action suggestions separated by \",\" inside <answer></answer>.\n\n"
        f"<action_candidates>\n{action_text}\n</action_candidates>"
    )


def action_reason_hint(primary: str) -> str:
    if primary == "Roshan":
        return "Objective timing and recent map control make Roshan the highest-value neutral objective."
    if primary.startswith("Push"):
        return "The current structure pressure favors converting map control into building damage."
    if primary.startswith("Defend"):
        return "The current structure pressure favors stabilizing the base and protecting key buildings."
    if primary == "Team Fight":
        return "Recent combat tempo and map pressure suggest grouping or preparing for a fight."
    if primary == "Pickoff":
        return "The current tempo suggests looking for an isolated enemy hero before larger objectives."
    if primary == "Vision":
        return "The team should improve information control before committing to a larger objective."
    if primary == "Rune":
        return "The timing favors controlling runes as a low-cost way to improve the next move."
    return "No higher-priority objective signal dominates, so resource growth is the safest macro plan."


def build_think_stub(primary: str, secondary: list[str], evidence: dict[str, Any], state: dict[str, Any]) -> str:
    semantic = build_semantic_state(state)
    match = semantic["match"]
    situation = semantic["overall_situation"]
    recent = semantic["recent_map_events"]
    team_profile = semantic["team_profile"]
    secondary_text = f" Secondary pressure also suggests {', '.join(secondary)}." if secondary else ""
    building_text = "; ".join(situation.get("building_notes", []))
    fight_text = recent.get("recent_fight", {}).get("summary", "recent fight information is limited")
    vision_text = recent.get("vision_activity", {}).get("summary", "vision information is limited")
    growth = team_profile.get("recent_growth", {})
    return (
        f"In the {match.get('phase')} game, the best macro action is {primary}. "
        f"{action_reason_hint(primary)} The perspective team has a {situation.get('gold_status')} in gold "
        f"and a {situation.get('xp_status')} in experience. Building context: {building_text}. "
        f"Recent fight context: {fight_text}. Vision context: {vision_text}. "
        f"Recent team growth is {growth.get('gold')} in gold and {growth.get('xp')} in experience."
        f"{secondary_text}"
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
    objectives = iter_objectives(match)
    teamfights = iter_teamfights(match)
    state = build_state(
        match=match,
        team=team,
        t=t,
        objectives=objectives,
        teamfights=teamfights,
        history_window=history_window,
        delta_window=delta_window,
    )
    prompt = build_prompt(state, action_names, max_secondary=len(secondary_actions) or 1)
    think = build_think_stub(primary_action, secondary_actions, label_evidence, state)
    answer_actions = ", ".join([primary_action] + secondary_actions)
    answer = f"<think>{think}</think>\n<answer>{answer_actions}</answer>"
    match_id = int(match["match_id"])
    sample_id = f"opendota_v2_{match_id}_{team.lower()}_t{t:05d}"
    return {
        "sample_id": sample_id,
        "dataset": "opendota_pro_tig_v2",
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
        "future_summary": future_summary(
            team=team,
            t=t,
            future_window=future_window,
            objectives=objectives,
            teamfights=teamfights,
            match=match,
        ),
        "state": state,
        "semantic_state": build_semantic_state(state),
        "prompt": prompt,
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer},
        ],
    }


def sample_times(duration: int, start_time: int, sample_interval: int, future_window: int) -> list[int]:
    last = max(start_time, duration - future_window)
    return list(range(start_time, last + 1, sample_interval))


def build_split(
    *,
    split: str,
    rows: list[dict[str, Any]],
    action_names: list[str],
    sample_interval: int,
    future_window: int,
    history_window: int,
    delta_window: int,
    start_time: int,
    min_teamfight_deaths: int,
    min_pickoff_kills: int,
    max_secondary_actions: int,
    min_confidence: float,
) -> tuple[list[dict[str, Any]], Counter[str], Counter[str]]:
    samples: list[dict[str, Any]] = []
    primary_counts: Counter[str] = Counter()
    secondary_counts: Counter[str] = Counter()
    for row in rows:
        raw_path = Path(row["raw_path"])
        if not raw_path.is_absolute():
            raw_path = Path.cwd() / raw_path
        match = json.loads(raw_path.read_text(encoding="utf-8"))
        duration = int(match.get("duration") or row.get("duration") or 0)
        times = sample_times(duration, start_time, sample_interval, future_window)
        objectives = iter_objectives(match)
        teamfights = iter_teamfights(match)
        for team in TEAMS:
            label_buckets = build_label_candidates(
                match=match,
                team=team,
                sample_times=times,
                objectives=objectives,
                teamfights=teamfights,
                min_teamfight_deaths=min_teamfight_deaths,
                min_pickoff_kills=min_pickoff_kills,
            )
            for t in times:
                primary, secondary, evidence, candidates, confidence = choose_labels(label_buckets[t], max_secondary_actions)
                if primary not in action_names:
                    raise ValueError(f"Unknown action {primary!r}")
                secondary = [action for action in secondary if action in action_names and action != primary]
                if confidence < min_confidence:
                    continue
                sample = build_sample(
                    split=split,
                    manifest_row=row,
                    match=match,
                    team=team,
                    t=t,
                    action_names=action_names,
                    sample_interval=sample_interval,
                    future_window=future_window,
                    history_window=history_window,
                    delta_window=delta_window,
                    primary_action=primary,
                    secondary_actions=secondary,
                    label_evidence=evidence,
                    all_label_candidates=candidates,
                    label_confidence=confidence,
                )
                samples.append(sample)
                primary_counts[primary] += 1
                for action in secondary:
                    secondary_counts[action] += 1
    return samples, primary_counts, secondary_counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build richer TiG-style macro-action samples from frozen OpenDota matches.")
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
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_dir = Path(args.dataset_dir)
    output_dir = Path(args.output_dir)
    action_names = load_action_names(Path(args.action_space))

    output_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "dataset_dir": str(dataset_dir),
        "output_dir": str(output_dir),
        "action_names": action_names,
        "sample_interval": args.sample_interval,
        "future_window": args.future_window,
        "history_window": args.history_window,
        "delta_window": args.delta_window,
        "start_time": args.start_time,
        "min_teamfight_deaths": args.min_teamfight_deaths,
        "min_pickoff_kills": args.min_pickoff_kills,
        "max_secondary_actions": args.max_secondary_actions,
        "min_confidence": args.min_confidence,
        "labeling": {
            "priority": ACTION_PRIORITY,
            "backward_fill_windows": ACTION_FILL_WINDOWS,
            "fallback": "Farm is emitted only when no higher-priority event candidate covers the sample time.",
        },
        "splits": {},
        "total_samples": 0,
        "total_primary_action_counts": {},
        "total_secondary_action_counts": {},
    }

    total_primary: Counter[str] = Counter()
    total_secondary: Counter[str] = Counter()
    split_names = [item.strip() for item in args.splits.split(",") if item.strip()]
    if not split_names:
        raise ValueError("--splits must contain at least one split name")

    for stale in output_dir.glob("sft_*.jsonl"):
        stale.unlink()

    for split in split_names:
        rows = read_jsonl(dataset_dir / "splits" / f"{split}.jsonl")
        if not rows:
            raise FileNotFoundError(f"No rows found for split {split!r} under {dataset_dir / 'splits'}")
        samples, primary_counts, secondary_counts = build_split(
            split=split,
            rows=rows,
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
        write_jsonl(output_dir / f"sft_{split}.jsonl", samples)
        summary["splits"][split] = {
            "num_matches": len(rows),
            "num_samples": len(samples),
            "primary_action_counts": dict(sorted(primary_counts.items())),
            "secondary_action_counts": dict(sorted(secondary_counts.items())),
        }
        summary["total_samples"] += len(samples)
        total_primary.update(primary_counts)
        total_secondary.update(secondary_counts)

    summary["total_primary_action_counts"] = dict(sorted(total_primary.items()))
    summary["total_secondary_action_counts"] = dict(sorted(total_secondary.items()))
    (output_dir / "build_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
