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


def load_v43_module() -> Any:
    path = Path(__file__).with_name("09_build_v4_3_tig_rich_state.py")
    spec = importlib.util.spec_from_file_location("tig_v43_builder", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load V4.3 builder from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


v43 = load_v43_module()
v2 = v43.v2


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


def recent(events: list[dict[str, Any]], t: float, window: float) -> list[dict[str, Any]]:
    out = []
    for event in events:
        if not isinstance(event, dict):
            continue
        event_time = as_float(event.get("time"), t)
        if 0 <= t - event_time <= window:
            out.append(event)
    return out


def event_age(t: float, event: dict[str, Any], key: str = "time") -> float:
    return max(0.0, t - as_float(event.get(key), t))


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
    event_time: float | None = None,
    details: dict[str, Any] | None = None,
    priority: int | None = None,
) -> dict[str, Any]:
    return {
        "action": action,
        "source": source,
        "confidence": round(float(confidence), 3),
        "priority": int(ACTION_PRIORITY.get(action, 0) if priority is None else priority),
        "time": int(t),
        "event_time": int(event_time if event_time is not None else t),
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


def add_recent_objective_candidates(row: dict[str, Any], out: list[dict[str, Any]], args: argparse.Namespace) -> None:
    state = row.get("state") or {}
    team = str(state.get("perspective_team") or row.get("team") or "")
    t = as_float(state.get("time_sec"), as_float(row.get("t")))
    for obj in state.get("recent_objectives") or []:
        if not isinstance(obj, dict):
            continue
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
                event_time=as_float(obj.get("time"), t),
                details=obj,
            )
        )


def add_map_pressure_candidates(row: dict[str, Any], out: list[dict[str, Any]], args: argparse.Namespace) -> None:
    state = row.get("state") or {}
    team = str(state.get("perspective_team") or row.get("team") or "")
    t = as_float(state.get("time_sec"), as_float(row.get("t")))
    own, enemy = building_counts(state, team)
    gold = as_float(state.get("team_gold_advantage"))
    xp = as_float(state.get("team_xp_advantage"))
    team_kills_90 = len(recent(state.get("recent_team_kills") or [], t, 90))
    enemy_kills_90 = len(recent(state.get("recent_enemy_kills") or [], t, 90))
    recent_objectives_60 = len(recent(state.get("recent_objectives") or [], t, 60))

    own_barracks = as_float(own.get("barracks_lost"))
    enemy_barracks = as_float(enemy.get("barracks_lost"))
    if enemy_barracks > own_barracks and (gold >= 2500 or xp >= 4000 or team_kills_90 >= enemy_kills_90 + 2):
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
    if own_barracks > enemy_barracks and (gold <= -2500 or xp <= -4000 or enemy_kills_90 >= team_kills_90 + 2):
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
        if diff >= 1 and (gold >= 1500 or xp >= 2500 or team_kills_90 > enemy_kills_90 or recent_objectives_60 > 0):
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
        if diff <= -1 and (gold <= -1500 or xp <= -2500 or enemy_kills_90 >= team_kills_90 or recent_objectives_60 > 0):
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


def add_fight_candidates(row: dict[str, Any], out: list[dict[str, Any]], args: argparse.Namespace) -> None:
    state = row.get("state") or {}
    t = as_float(state.get("time_sec"), as_float(row.get("t")))
    fights = [tf for tf in state.get("recent_teamfights") or [] if isinstance(tf, dict)]
    team_kills_45 = recent(state.get("recent_team_kills") or [], t, 45)
    enemy_kills_45 = recent(state.get("recent_enemy_kills") or [], t, 45)
    objectives_60 = recent(state.get("recent_objectives") or [], t, 60)

    for tf in fights:
        end_age = max(0.0, t - as_float(tf.get("end"), t))
        start_age = max(0.0, t - as_float(tf.get("start"), t))
        deaths = int(as_float(tf.get("deaths")))
        if deaths >= args.current_teamfight_deaths and (end_age <= args.current_fight_window or start_age <= args.current_fight_window):
            out.append(
                candidate(
                    "Team Fight",
                    source="recent_teamfight",
                    confidence=confidence_decay(0.74 if deaths >= 4 else 0.66, min(end_age, start_age), args.current_fight_window),
                    description=f"Visible recent fight with {deaths} deaths supports Team Fight.",
                    t=t,
                    event_time=as_float(tf.get("start"), t),
                    details=tf,
                )
            )

    total_kills = len(team_kills_45) + len(enemy_kills_45)
    if total_kills >= args.current_teamfight_kill_cluster and not any(item["action"] == "Team Fight" for item in out):
        out.append(
            candidate(
                "Team Fight",
                source="recent_kill_cluster",
                confidence=0.6,
                description="Recent visible kill cluster suggests a fight is the current macro context.",
                t=t,
                details={"team_kills_45": len(team_kills_45), "enemy_kills_45": len(enemy_kills_45)},
            )
        )

    if (
        len(team_kills_45) >= 1
        and len(team_kills_45) <= 2
        and len(enemy_kills_45) == 0
        and not objectives_60
        and not any(item["action"] == "Team Fight" and item["confidence"] >= 0.55 for item in out)
    ):
        out.append(
            candidate(
                "Pickoff",
                source="recent_isolated_kill",
                confidence=0.61 if len(team_kills_45) == 1 else 0.57,
                description="Recent visible isolated kill without nearby objective or fight context supports Pickoff.",
                t=t,
                event_time=as_float(team_kills_45[-1].get("time"), t),
                details={"recent_team_kills_45": team_kills_45},
            )
        )


def add_roshan_candidate(row: dict[str, Any], out: list[dict[str, Any]], args: argparse.Namespace) -> None:
    state = row.get("state") or {}
    t = as_float(state.get("time_sec"), as_float(row.get("t")))
    gold = as_float(state.get("team_gold_advantage"))
    xp = as_float(state.get("team_xp_advantage"))
    team_kills_90 = len(recent(state.get("recent_team_kills") or [], t, 90))
    enemy_kills_90 = len(recent(state.get("recent_enemy_kills") or [], t, 90))
    if t >= args.min_roshan_time and (gold >= 5000 or xp >= 7000) and team_kills_90 >= enemy_kills_90 + 1 and team_kills_90 >= 2:
        out.append(
            candidate(
                "Roshan",
                source="current_roshan_window",
                confidence=0.49 + min(0.12, max(gold, xp) / 120000),
                description="Current advantage and recent kills create a visible Roshan window.",
                t=t,
                details={"gold_adv": gold, "xp_adv": xp, "team_kills_90": team_kills_90, "enemy_kills_90": enemy_kills_90},
            )
        )


def add_support_candidates(row: dict[str, Any], out: list[dict[str, Any]], args: argparse.Namespace) -> None:
    state = row.get("state") or {}
    t = as_float(state.get("time_sec"), as_float(row.get("t")))
    vision_45 = recent(state.get("recent_vision_events") or [], t, 45)
    vision_90 = recent(state.get("recent_vision_events") or [], t, 90)
    runes_45 = recent(state.get("recent_rune_events") or [], t, 45)
    if vision_45:
        out.append(
            candidate(
                "Vision",
                source="recent_vision_activity",
                confidence=min(0.58, 0.36 + 0.04 * len(vision_45)),
                description="Recent visible ward or deward activity supports Vision as a support action.",
                t=t,
                event_time=as_float(vision_45[-1].get("time"), t),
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
                event_time=as_float(runes_45[-1].get("time"), t),
                details={"events_45": runes_45[-5:]},
            )
        )


def add_farm_fallback(row: dict[str, Any], out: list[dict[str, Any]]) -> None:
    state = row.get("state") or {}
    t = as_float(state.get("time_sec"), as_float(row.get("t")))
    stats = team_stats(state, "team")
    growth = stats["recent_gold_delta"] + 0.7 * stats["recent_xp_delta"] + 50.0 * stats["recent_lh_delta"]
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
    add_map_pressure_candidates(row, candidates, args)
    add_fight_candidates(row, candidates, args)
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


def short_think(row: dict[str, Any], evidence: dict[str, Any], secondary: list[str]) -> str:
    state = row.get("state") or {}
    pressure = state.get("team_building_pressure") or {}
    gold = state.get("team_gold_advantage")
    xp = state.get("team_xp_advantage")
    action = evidence.get("action")
    source = evidence.get("source")
    secondary_text = f" Secondary action: {', '.join(secondary)}." if secondary else ""
    return (
        f"The current-intent action is {action}, supported by visible signal {source}. "
        f"Economy is gold_adv={gold}, xp_adv={xp}; tower pressure is own={pressure.get('own_towers_lost')} "
        f"enemy={pressure.get('enemy_towers_lost')}; evidence: {evidence.get('description')}."
        f"{secondary_text}"
    )


def transform_row(row: dict[str, Any], action_names: list[str], args: argparse.Namespace) -> dict[str, Any]:
    candidates = build_candidates(row, args)
    primary, secondary, evidence, top_candidates, confidence, mode = choose_labels(candidates, args)
    quality, weight, keep, reasons = label_quality(confidence, mode, primary)

    out = dict(row)
    for key in ("future_summary", "label_evidence", "all_label_candidates", "all_clean_label_candidates"):
        out.pop(key, None)
    out["dataset"] = "opendota_pro_tig_v4_4_current_intent"
    out["v4_4_policy"] = {
        "reference": "V4.4 current-intent relabeling; no future event backfill.",
        "input_state": "V4.3 clean TiG-style rich state.",
        "label_rule": "Primary and secondary actions are generated from current and recent visible state only.",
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
    out["action_success"] = "current_intent_label"
    out["tig_rich_state"] = v43.build_tig_rich_state(out)
    out["prompt"] = v43.build_prompt(out, action_names, max_secondary=args.max_secondary_actions)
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
    parser = argparse.ArgumentParser(description="Build V4.4 current-intent labels from V4.3 clean visible state.")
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
            "name": "V4.4-current-intent",
            "no_future_backfill": True,
            "rule_inputs": "state only: current map/economy plus recent objective/fight/kill/vision/rune histories.",
            "support_policy": "Vision/Rune secondary by default; support primary only if no core action is visible.",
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
