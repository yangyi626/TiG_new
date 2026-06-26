from __future__ import annotations

import argparse
import importlib.util
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any


def load_v4_module() -> Any:
    path = Path(__file__).with_name("06_build_tig_style_samples_v4.py")
    spec = importlib.util.spec_from_file_location("tig_v4_builder", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load v4 builder from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


v4 = load_v4_module()
v2 = v4.v2

GAME_STATE_RE = re.compile(r"(<game_state>\n)(.*?)(\n</game_state>)", re.DOTALL)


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


def clean_none(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: clean_none(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [clean_none(v) for v in value]
    return value


def lane_name(value: Any) -> str:
    try:
        lane = int(value)
    except (TypeError, ValueError):
        return "unknown"
    return {1: "top", 2: "mid", 3: "bot"}.get(lane, "unknown")


def role_name(value: Any) -> str:
    try:
        role = int(value)
    except (TypeError, ValueError):
        return "unknown"
    return {1: "core", 2: "mid", 3: "offlane", 4: "soft_support", 5: "hard_support"}.get(role, f"role_{role}")


def hero_entry(hero: dict[str, Any]) -> dict[str, Any]:
    items = []
    for item in hero.get("critical_items") or []:
        if not isinstance(item, dict):
            continue
        items.append(
            {
                "name": v2.item_name(item.get("item")),
                "time": item.get("time"),
            }
        )
    return clean_none(
        {
            "hero": v2.hero_name(hero.get("hero_id")),
            "hero_id": hero.get("hero_id"),
            "lane": lane_name(hero.get("lane")),
            "role": role_name(hero.get("lane_role")),
            "gold": hero.get("gold"),
            "xp": hero.get("xp"),
            "last_hits": hero.get("last_hits"),
            "kills": hero.get("total_kills_so_far"),
            "buybacks": hero.get("buybacks_so_far"),
            "recent_delta": {
                "gold": hero.get("gold_delta_recent"),
                "xp": hero.get("xp_delta_recent"),
                "last_hits": hero.get("lh_delta_recent"),
            },
            "key_items": items[-4:],
        }
    )


def team_block(stats: dict[str, Any]) -> dict[str, Any]:
    heroes = [hero_entry(hero) for hero in stats.get("heroes") or [] if isinstance(hero, dict)]
    heroes.sort(key=lambda h: (int(h.get("gold") or 0), int(h.get("xp") or 0)), reverse=True)
    return clean_none(
        {
            "totals": {
                "gold": stats.get("total_gold"),
                "xp": stats.get("total_xp"),
                "last_hits": stats.get("total_last_hits"),
            },
            "recent_delta": {
                "gold": stats.get("recent_gold_delta"),
                "xp": stats.get("recent_xp_delta"),
                "last_hits": stats.get("recent_lh_delta"),
            },
            "heroes": heroes,
        }
    )


def lane_pressure(map_counts: dict[str, Any], team: str) -> dict[str, Any]:
    team_side = team.lower()
    enemy_side = v2.other_team(team).lower()
    own = map_counts.get(team_side) or {}
    enemy = map_counts.get(enemy_side) or {}
    lanes: dict[str, Any] = {}
    for lane in v2.LANES:
        own_lost = int(own.get(f"{lane}_towers_lost") or 0)
        enemy_lost = int(enemy.get(f"{lane}_towers_lost") or 0)
        if enemy_lost > own_lost:
            status = "push_window"
        elif own_lost > enemy_lost:
            status = "defense_pressure"
        else:
            status = "even"
        lanes[lane] = {
            "own_towers_lost": own_lost,
            "enemy_towers_lost": enemy_lost,
            "status": status,
        }
    return lanes


def compact_events(row: dict[str, Any]) -> dict[str, Any]:
    state = row.get("state") or {}
    return clean_none(
        {
            "recent_objectives": state.get("recent_objectives", [])[-8:],
            "recent_teamfights": state.get("recent_teamfights", [])[-5:],
            "recent_team_kills": state.get("recent_team_kills", [])[-8:],
            "recent_enemy_kills": state.get("recent_enemy_kills", [])[-8:],
            "recent_vision_events": state.get("recent_vision_events", [])[-8:],
            "recent_rune_events": state.get("recent_rune_events", [])[-6:],
        }
    )


def build_tig_rich_state(row: dict[str, Any]) -> dict[str, Any]:
    state = row.get("state") or {}
    team = str(state.get("perspective_team") or row.get("team") or "")
    map_counts = state.get("map_objective_counts") or {}
    semantic = row.get("semantic_state") or {}
    return clean_none(
        {
            "match": {
                "match_id": state.get("match_id") or row.get("match_id"),
                "time_sec": state.get("time_sec") or row.get("t"),
                "time_min": state.get("time_min"),
                "phase": state.get("game_phase"),
                "perspective_team": team,
                "enemy_team": state.get("enemy_team"),
            },
            "scoreboard": {
                "team_gold_advantage": state.get("team_gold_advantage"),
                "team_xp_advantage": state.get("team_xp_advantage"),
                "tempo": (semantic.get("overall_situation") or {}).get("gold_status"),
                "xp_tempo": (semantic.get("overall_situation") or {}).get("xp_status"),
                "team": team_block(state.get("team_stats") or {}),
                "enemy": team_block(state.get("enemy_stats") or {}),
            },
            "map": {
                "buildings": map_counts,
                "lane_pressure": lane_pressure(map_counts, team) if team in v2.TEAMS else {},
                "side_pressure": state.get("team_building_pressure"),
                "roshan_kills": map_counts.get("roshan_kills"),
                "past_teamfights": state.get("num_past_teamfights"),
            },
            "recent_history": compact_events(row),
            "decision_hints": {
                "candidate_actions_are_finite": True,
                "prefer_high_priority_objectives_when_overlapping": True,
                "support_actions_are_secondary_when_core_action_exists": True,
                "farm_is_fallback_without_stronger_signal": True,
            },
        }
    )


def build_prompt(row: dict[str, Any], action_names: list[str], max_secondary: int) -> str:
    rich_state = build_tig_rich_state(row)
    state_json = json.dumps(rich_state, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return (
        "You are a Dota 2 macro-strategy policy model. Given the current game state JSON, "
        "choose the best macro action for the perspective team.\n\n"
        "# Current game state\n"
        f"<game_state>\n{state_json}\n</game_state>\n\n"
        "# Thinking focus\n"
        "Consider economy, hero development, lane and tower pressure, recent fights, recent kills, "
        "vision/rune activity, Roshan/base timing, and the priority of overlapping macro actions.\n\n"
        "# Valid actions\n"
        f"<action_candidates>\n{', '.join(action_names)}\n</action_candidates>\n\n"
        "# Output format\n"
        f"Return a concise <think> with at most 2 sentences, then <answer> with 1-{max_secondary + 1} "
        "comma-separated actions from the valid list. The first action is the primary action."
    )


def short_think(row: dict[str, Any]) -> str:
    primary = str(row.get("primary_action") or "")
    secondary = [str(x) for x in row.get("secondary_actions") or []]
    state = row.get("state") or {}
    pressure = state.get("team_building_pressure") or {}
    gold = state.get("team_gold_advantage")
    xp = state.get("team_xp_advantage")
    recent_objectives = len(state.get("recent_objectives") or [])
    recent_fights = len(state.get("recent_teamfights") or [])
    recent_team_kills = len(state.get("recent_team_kills") or [])
    recent_enemy_kills = len(state.get("recent_enemy_kills") or [])
    secondary_text = f" Secondary action: {', '.join(secondary)}." if secondary else ""
    return (
        f"The selected macro action is {primary} based on the visible current and historical state. "
        f"Economy is gold_adv={gold}, xp_adv={xp}; tower pressure is own={pressure.get('own_towers_lost')} "
        f"enemy={pressure.get('enemy_towers_lost')}; recent history has objectives={recent_objectives}, "
        f"fights={recent_fights}, kills_for={recent_team_kills}, kills_against={recent_enemy_kills}."
        f"{secondary_text}"
    )


def answer_text(row: dict[str, Any]) -> str:
    actions = []
    if row.get("primary_action"):
        actions.append(str(row["primary_action"]))
    actions.extend(str(action) for action in row.get("secondary_actions") or [])
    return ", ".join(actions)


def transform_row(row: dict[str, Any], action_names: list[str], max_secondary: int) -> dict[str, Any]:
    out = dict(row)
    for metadata_key in ("future_summary", "label_evidence", "all_label_candidates"):
        out.pop(metadata_key, None)
    out["dataset"] = "opendota_pro_tig_v4_3_clean_rich_state"
    out["v4_3_policy"] = {
        "reference": "TiG.pdf: comprehensive JSON game state, finite action space, priority-based relabeling, concise answer supervision",
        "state_change": "prompt uses tig_rich_state instead of compact semantic_state",
        "output_change": "assistant think is capped to 1-2 sentences; answer remains parse-compatible",
        "clean_prompt": "future windows, relabel candidates, and label evidence are excluded from prompt-side game_state and removed from clean output rows.",
    }
    out["tig_rich_state"] = build_tig_rich_state(row)
    out["prompt"] = build_prompt(row, action_names, max_secondary=max_secondary)
    target = f"<think>{short_think(row)}</think>\n<answer>{answer_text(row)}</answer>"
    out["messages"] = [
        {"role": "user", "content": out["prompt"]},
        {"role": "assistant", "content": target},
    ]
    return out


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "rows": len(rows),
        "primary_action_counts": dict(sorted(Counter(row.get("primary_action") for row in rows).items())),
        "secondary_action_counts": dict(
            sorted(Counter(action for row in rows for action in row.get("secondary_actions") or []).items())
        ),
    }


def token_stats(path: Path, model_name_or_path: str, max_rows: int) -> dict[str, Any]:
    if not model_name_or_path:
        return {}
    from transformers import AutoTokenizer

    rows = read_jsonl(path)
    if max_rows and len(rows) > max_rows:
        rows = rows[:max_rows]
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True, use_fast=False)
    values = []
    for row in rows:
        messages = row.get("messages") or [
            {"role": "user", "content": row.get("prompt", "")},
            {"role": "assistant", "content": ""},
        ]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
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
        "over_2048": sum(v > 2048 for v in values),
        "over_3072": sum(v > 3072 for v in values),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build V4.3 TiG-style rich-state OpenDota samples from V4/V4.1 rows.")
    parser.add_argument("--input_dir", type=Path, default=Path("data_tig/opendota_pro_200_tig_v4_1_semantic"))
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--action_space", type=Path, default=Path("configs/action_space_opendota_v2.yaml"))
    parser.add_argument("--max_secondary_actions", type=int, default=1)
    parser.add_argument("--tokenizer_model", default="")
    parser.add_argument("--token_check_rows", type=int, default=0, help="0 skips token stats; positive values check the first N rows; negative checks all rows.")
    args = parser.parse_args()

    action_names = v2.load_action_names(args.action_space)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for stale in args.output_dir.glob("sft_*.jsonl"):
        stale.unlink()

    file_map = {
        "train_balanced": ("sft_train_balanced.jsonl", "sft_train_balanced.jsonl"),
        "train_positive": ("sft_train_positive.jsonl", "sft_train_positive.jsonl"),
        "val_positive": ("sft_val_positive.jsonl", "sft_val_positive.jsonl"),
        "test_positive": ("sft_test_positive.jsonl", "sft_test_positive.jsonl"),
        "train": ("sft_train.jsonl", "sft_train.jsonl"),
        "val": ("sft_val.jsonl", "sft_val.jsonl"),
        "test": ("sft_test.jsonl", "sft_test.jsonl"),
    }

    summary: dict[str, Any] = {
        "input_dir": str(args.input_dir),
        "output_dir": str(args.output_dir),
        "action_names": action_names,
        "policy": {
            "paper_reference": "docs/TiG.pdf",
            "kept_from_v4": "priority-based relabeling, quality filtering, train/val/test split, balanced train",
            "changed": "prompt uses richer TiG-style JSON state; assistant reasoning is concise and answer-only compatible",
            "no_llm_teacher": "This variant avoids V4.2 free-form teacher noise.",
        },
        "files": {},
        "token_stats": {},
    }

    for key, (src_name, dst_name) in file_map.items():
        src = args.input_dir / src_name
        if not src.exists():
            continue
        rows = [transform_row(row, action_names, args.max_secondary_actions) for row in read_jsonl(src)]
        dst = args.output_dir / dst_name
        write_jsonl(dst, rows)
        summary["files"][key] = {"source": str(src), "path": str(dst), **summarize(rows)}
        if args.tokenizer_model and args.token_check_rows != 0:
            summary["token_stats"][key] = token_stats(dst, args.tokenizer_model, args.token_check_rows)

    (args.output_dir / "build_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
