from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import yaml


TEAMS = ("Radiant", "Dire")
TEAM_TO_DOTA_ID = {"Radiant": 2, "Dire": 3}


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


def other_team(team: str) -> str:
    return "Dire" if team == "Radiant" else "Radiant"


def minute_value(values: Any, t: int) -> int | float | None:
    if not isinstance(values, list) or not values:
        return None
    idx = max(0, min(len(values) - 1, int(t // 60)))
    value = values[idx]
    if isinstance(value, (int, float)):
        return value
    return None


def objective_kind(obj: dict[str, Any]) -> str:
    text = " ".join(str(obj.get(key, "")) for key in ("type", "key", "unit")).lower()
    if "roshan" in text:
        return "roshan"
    if "building_kill" in text or "tower" in text or "barracks" in text:
        if "tower" in text:
            return "tower"
        if "barracks" in text:
            return "barracks"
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
    kind = objective_kind(obj)
    actor = objective_actor(obj) or "Unknown"
    key = obj.get("key")
    if kind in {"tower", "barracks", "building"}:
        owner = building_owner(obj) or "Unknown"
        return f"{actor} destroyed {owner} {kind}: {key}"
    if kind == "roshan":
        return f"{actor} killed Roshan"
    return f"{kind}: {key or obj.get('type')}"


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


def event_in_window(event_time: int, t: int, future_window: int) -> bool:
    return t <= event_time < t + future_window


def label_action(
    *,
    team: str,
    t: int,
    future_window: int,
    objectives: list[dict[str, Any]],
    teamfights: list[dict[str, Any]],
    min_teamfight_deaths: int,
) -> tuple[str, dict[str, Any]]:
    future_objectives = [obj for obj in objectives if event_in_window(obj["_time"], t, future_window)]
    future_teamfights = [tf for tf in teamfights if event_in_window(tf["start"], t, future_window) and tf["deaths"] >= min_teamfight_deaths]

    roshan = [obj for obj in future_objectives if obj["_kind"] == "roshan"]
    if roshan:
        return "Roshan", {"source": "future_roshan", "events": [compact_objective(obj) for obj in roshan[:3]]}

    building_events = [obj for obj in future_objectives if obj["_kind"] in {"tower", "barracks", "building"}]
    push_events = [obj for obj in building_events if obj.get("_building_owner") == other_team(team)]
    defend_events = [obj for obj in building_events if obj.get("_building_owner") == team]
    if push_events:
        return "Push Tower", {"source": "future_enemy_building_kill", "events": [compact_objective(obj) for obj in push_events[:3]]}
    if defend_events:
        return "Defend Tower", {"source": "future_own_building_loss", "events": [compact_objective(obj) for obj in defend_events[:3]]}

    if future_teamfights:
        return "Team Fight", {"source": "future_teamfight", "events": future_teamfights[:3]}

    return "Farm", {"source": "no_major_future_event", "events": []}


def compact_objective(obj: dict[str, Any]) -> dict[str, Any]:
    return {
        "time": obj["_time"],
        "kind": obj["_kind"],
        "actor": obj.get("_actor"),
        "building_owner": obj.get("_building_owner"),
        "description": obj.get("_description"),
    }


def team_signed(value: int | float | None, team: str) -> int | float | None:
    if value is None:
        return None
    return value if team == "Radiant" else -value


def count_buildings(objectives: list[dict[str, Any]], t: int) -> dict[str, int]:
    counts = {
        "radiant_towers_lost": 0,
        "dire_towers_lost": 0,
        "radiant_barracks_lost": 0,
        "dire_barracks_lost": 0,
        "roshan_kills": 0,
    }
    for obj in objectives:
        if obj["_time"] >= t:
            continue
        if obj["_kind"] == "roshan":
            counts["roshan_kills"] += 1
        owner = obj.get("_building_owner")
        if obj["_kind"] == "tower" and owner:
            counts[f"{owner.lower()}_towers_lost"] += 1
        if obj["_kind"] == "barracks" and owner:
            counts[f"{owner.lower()}_barracks_lost"] += 1
    return counts


def team_hero_ids(match: dict[str, Any], team: str) -> list[int]:
    ids = []
    for player in match.get("players") or []:
        if not isinstance(player, dict):
            continue
        is_radiant = bool(player.get("isRadiant"))
        if (team == "Radiant" and is_radiant) or (team == "Dire" and not is_radiant):
            hero_id = player.get("hero_id")
            if isinstance(hero_id, int):
                ids.append(hero_id)
    return ids


def build_state(
    *,
    match: dict[str, Any],
    team: str,
    t: int,
    objectives: list[dict[str, Any]],
    teamfights: list[dict[str, Any]],
    history_window: int,
) -> dict[str, Any]:
    gold_adv = minute_value(match.get("radiant_gold_adv"), t)
    xp_adv = minute_value(match.get("radiant_xp_adv"), t)
    recent_objectives = [compact_objective(obj) for obj in objectives if max(0, t - history_window) <= obj["_time"] < t]
    recent_teamfights = [tf for tf in teamfights if max(0, t - history_window) <= tf["start"] < t]
    past_teamfights = [tf for tf in teamfights if tf["start"] < t]
    building_counts = count_buildings(objectives, t)
    return {
        "match_id": match.get("match_id"),
        "time_sec": t,
        "time_min": round(t / 60.0, 1),
        "perspective_team": team,
        "enemy_team": other_team(team),
        "team_hero_ids": team_hero_ids(match, team),
        "enemy_hero_ids": team_hero_ids(match, other_team(team)),
        "team_gold_advantage": team_signed(gold_adv, team),
        "team_xp_advantage": team_signed(xp_adv, team),
        "map_objective_counts": building_counts,
        "num_past_teamfights": len(past_teamfights),
        "recent_objectives": recent_objectives[-6:],
        "recent_teamfights": recent_teamfights[-4:],
    }


def future_summary(
    *,
    team: str,
    t: int,
    future_window: int,
    objectives: list[dict[str, Any]],
    teamfights: list[dict[str, Any]],
) -> dict[str, Any]:
    future_objectives = [compact_objective(obj) for obj in objectives if event_in_window(obj["_time"], t, future_window)]
    future_teamfights = [tf for tf in teamfights if event_in_window(tf["start"], t, future_window)]
    return {
        "window": [t, t + future_window],
        "perspective_team": team,
        "objectives": future_objectives[:8],
        "teamfights": future_teamfights[:4],
    }


def build_prompt(state: dict[str, Any], action_names: list[str]) -> str:
    action_text = ", ".join(action_names)
    state_json = json.dumps(state, ensure_ascii=False, indent=2, sort_keys=True)
    return (
        "You are a Dota 2 macro-strategy planner. Given the current game state, "
        "choose the best high-level action for the perspective team.\n\n"
        f"Valid actions: {action_text}\n\n"
        "# Current game state\n"
        f"<game_state>\n{state_json}\n</game_state>\n\n"
        "Return exactly one action in this format:\n"
        "<answer>Action Name</answer>"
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
    min_teamfight_deaths: int,
) -> dict[str, Any]:
    objectives = iter_objectives(match)
    teamfights = iter_teamfights(match)
    gt_action, evidence = label_action(
        team=team,
        t=t,
        future_window=future_window,
        objectives=objectives,
        teamfights=teamfights,
        min_teamfight_deaths=min_teamfight_deaths,
    )
    if gt_action not in action_names:
        raise ValueError(f"Unknown action {gt_action!r}")
    state = build_state(
        match=match,
        team=team,
        t=t,
        objectives=objectives,
        teamfights=teamfights,
        history_window=history_window,
    )
    prompt = build_prompt(state, action_names)
    answer = f"<answer>{gt_action}</answer>"
    match_id = int(match["match_id"])
    sample_id = f"opendota_{match_id}_{team.lower()}_t{t:05d}"
    return {
        "sample_id": sample_id,
        "dataset": "opendota_pro",
        "split": split,
        "match_id": match_id,
        "raw_path": manifest_row["raw_path"],
        "t": t,
        "team": team,
        "sample_interval": sample_interval,
        "future_window": future_window,
        "history_window": history_window,
        "gt_action": gt_action,
        "label_evidence": evidence,
        "future_summary": future_summary(
            team=team,
            t=t,
            future_window=future_window,
            objectives=objectives,
            teamfights=teamfights,
        ),
        "state": state,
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
    start_time: int,
    min_teamfight_deaths: int,
) -> tuple[list[dict[str, Any]], Counter[str]]:
    samples: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    for row in rows:
        raw_path = Path(row["raw_path"])
        match = json.loads(raw_path.read_text(encoding="utf-8"))
        duration = int(match.get("duration") or row.get("duration") or 0)
        for t in sample_times(duration, start_time, sample_interval, future_window):
            for team in TEAMS:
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
                    min_teamfight_deaths=min_teamfight_deaths,
                )
                samples.append(sample)
                counts[sample["gt_action"]] += 1
    return samples, counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build TiG-style macro-action samples from frozen OpenDota matches.")
    parser.add_argument("--dataset_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--action_space", default="configs/action_space_opendota.yaml")
    parser.add_argument("--sample_interval", type=int, default=60)
    parser.add_argument("--future_window", type=int, default=120)
    parser.add_argument("--history_window", type=int, default=180)
    parser.add_argument("--start_time", type=int, default=300)
    parser.add_argument("--min_teamfight_deaths", type=int, default=2)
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
        "start_time": args.start_time,
        "min_teamfight_deaths": args.min_teamfight_deaths,
        "splits": {},
        "total_samples": 0,
        "total_action_counts": {},
    }

    total_counts: Counter[str] = Counter()
    split_names = [item.strip() for item in args.splits.split(",") if item.strip()]
    if not split_names:
        raise ValueError("--splits must contain at least one split name")

    for stale in output_dir.glob("sft_*.jsonl"):
        stale.unlink()

    for split in split_names:
        rows = read_jsonl(dataset_dir / "splits" / f"{split}.jsonl")
        if not rows:
            raise FileNotFoundError(f"No rows found for split {split!r} under {dataset_dir / 'splits'}")
        samples, counts = build_split(
            split=split,
            rows=rows,
            action_names=action_names,
            sample_interval=args.sample_interval,
            future_window=args.future_window,
            history_window=args.history_window,
            start_time=args.start_time,
            min_teamfight_deaths=args.min_teamfight_deaths,
        )
        write_jsonl(output_dir / f"sft_{split}.jsonl", samples)
        summary["splits"][split] = {
            "num_matches": len(rows),
            "num_samples": len(samples),
            "action_counts": dict(sorted(counts.items())),
        }
        summary["total_samples"] += len(samples)
        total_counts.update(counts)

    summary["total_action_counts"] = dict(sorted(total_counts.items()))
    (output_dir / "build_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
