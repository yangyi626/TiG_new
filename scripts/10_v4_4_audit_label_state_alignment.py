from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


LANES = ("top", "mid", "bot")
ACTIONS = [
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
    "Vision",
    "Rune",
    "Farm",
]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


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


def safe_div(num: float, den: float) -> float:
    return num / den if den else 0.0


def lane_from_action(action: str) -> str | None:
    text = action.lower()
    for lane in LANES:
        if f" {lane} " in f" {text} ":
            return lane
    return None


def action_family(action: str) -> str:
    if action.startswith("Push"):
        return "Push"
    if action.startswith("Defend"):
        return "Defend"
    return action


def event_age(row_time: float, event: dict[str, Any]) -> float:
    return max(0.0, row_time - as_float(event.get("time"), row_time))


def count_recent(events: list[dict[str, Any]], row_time: float, window: float | None = None) -> int:
    if window is None:
        return len(events)
    return sum(1 for event in events if event_age(row_time, event) <= window)


def sum_recent(events: list[dict[str, Any]], row_time: float, window: float | None = None, key: str | None = None) -> float:
    total = 0.0
    for event in events:
        if window is not None and event_age(row_time, event) > window:
            continue
        total += as_float(event.get(key), 1.0) if key else 1.0
    return total


def team_totals(stats: dict[str, Any]) -> dict[str, float]:
    heroes = [hero for hero in stats.get("heroes") or [] if isinstance(hero, dict)]
    golds = [as_float(hero.get("gold")) for hero in heroes]
    xps = [as_float(hero.get("xp")) for hero in heroes]
    lhs = [as_float(hero.get("last_hits")) for hero in heroes]
    kills = [as_float(hero.get("total_kills_so_far")) for hero in heroes]
    return {
        "total_gold": as_float(stats.get("total_gold"), sum(golds)),
        "total_xp": as_float(stats.get("total_xp"), sum(xps)),
        "total_lh": as_float(stats.get("total_last_hits"), sum(lhs)),
        "recent_gold_delta": as_float(stats.get("recent_gold_delta")),
        "recent_xp_delta": as_float(stats.get("recent_xp_delta")),
        "recent_lh_delta": as_float(stats.get("recent_lh_delta")),
        "top_gold": max(golds) if golds else 0.0,
        "top_xp": max(xps) if xps else 0.0,
        "sum_kills": sum(kills),
        "hero_count": float(len(heroes)),
    }


def map_features(state: dict[str, Any], team: str) -> dict[str, float]:
    counts = state.get("map_objective_counts") or {}
    own_key = str(team).lower()
    enemy_key = "dire" if own_key == "radiant" else "radiant"
    own = counts.get(own_key) or {}
    enemy = counts.get(enemy_key) or {}
    out: dict[str, float] = {
        "roshan_kills": as_float(counts.get("roshan_kills")),
    }
    for lane in LANES:
        own_lost = as_float(own.get(f"{lane}_towers_lost"))
        enemy_lost = as_float(enemy.get(f"{lane}_towers_lost"))
        out[f"{lane}_own_towers_lost"] = own_lost
        out[f"{lane}_enemy_towers_lost"] = enemy_lost
        out[f"{lane}_tower_lost_diff_enemy_minus_own"] = enemy_lost - own_lost
        out[f"{lane}_push_window"] = float(enemy_lost > own_lost)
        out[f"{lane}_defense_pressure"] = float(own_lost > enemy_lost)
    for key in ("barracks_lost", "ancient_lost"):
        own_lost = as_float(own.get(key))
        enemy_lost = as_float(enemy.get(key))
        out[f"own_{key}"] = own_lost
        out[f"enemy_{key}"] = enemy_lost
        out[f"{key}_diff_enemy_minus_own"] = enemy_lost - own_lost
    return out


def row_features(row: dict[str, Any]) -> dict[str, float]:
    state = row.get("state") or {}
    team = str(state.get("perspective_team") or row.get("team") or "")
    t = as_float(state.get("time_sec"), as_float(row.get("t")))
    team_stats = team_totals(state.get("team_stats") or {})
    enemy_stats = team_totals(state.get("enemy_stats") or {})
    recent_objectives = [x for x in state.get("recent_objectives") or [] if isinstance(x, dict)]
    recent_teamfights = [x for x in state.get("recent_teamfights") or [] if isinstance(x, dict)]
    recent_team_kills = [x for x in state.get("recent_team_kills") or [] if isinstance(x, dict)]
    recent_enemy_kills = [x for x in state.get("recent_enemy_kills") or [] if isinstance(x, dict)]
    recent_vision = [x for x in state.get("recent_vision_events") or [] if isinstance(x, dict)]
    recent_runes = [x for x in state.get("recent_rune_events") or [] if isinstance(x, dict)]
    pressure = state.get("team_building_pressure") or {}

    feats: dict[str, float] = {
        "time_sec": t,
        "time_min": as_float(state.get("time_min")),
        "is_early": float(state.get("game_phase") == "early"),
        "is_mid": float(state.get("game_phase") == "mid"),
        "is_late": float(state.get("game_phase") == "late"),
        "team_gold_advantage": as_float(state.get("team_gold_advantage")),
        "team_xp_advantage": as_float(state.get("team_xp_advantage")),
        "team_gold_total": team_stats["total_gold"],
        "enemy_gold_total": enemy_stats["total_gold"],
        "team_xp_total": team_stats["total_xp"],
        "enemy_xp_total": enemy_stats["total_xp"],
        "team_lh_total": team_stats["total_lh"],
        "enemy_lh_total": enemy_stats["total_lh"],
        "team_recent_gold_delta": team_stats["recent_gold_delta"],
        "enemy_recent_gold_delta": enemy_stats["recent_gold_delta"],
        "team_recent_xp_delta": team_stats["recent_xp_delta"],
        "enemy_recent_xp_delta": enemy_stats["recent_xp_delta"],
        "team_recent_lh_delta": team_stats["recent_lh_delta"],
        "enemy_recent_lh_delta": enemy_stats["recent_lh_delta"],
        "team_top_gold": team_stats["top_gold"],
        "enemy_top_gold": enemy_stats["top_gold"],
        "team_top_xp": team_stats["top_xp"],
        "enemy_top_xp": enemy_stats["top_xp"],
        "team_kills_total": team_stats["sum_kills"],
        "enemy_kills_total": enemy_stats["sum_kills"],
        "recent_objectives": float(len(recent_objectives)),
        "recent_objectives_30": float(count_recent(recent_objectives, t, 30)),
        "recent_objectives_60": float(count_recent(recent_objectives, t, 60)),
        "recent_teamfights": float(len(recent_teamfights)),
        "recent_teamfights_45": float(count_recent(recent_teamfights, t, 45)),
        "recent_teamfights_90": float(count_recent(recent_teamfights, t, 90)),
        "recent_team_kills": float(len(recent_team_kills)),
        "recent_team_kills_45": float(count_recent(recent_team_kills, t, 45)),
        "recent_team_kills_90": float(count_recent(recent_team_kills, t, 90)),
        "recent_enemy_kills": float(len(recent_enemy_kills)),
        "recent_enemy_kills_45": float(count_recent(recent_enemy_kills, t, 45)),
        "recent_enemy_kills_90": float(count_recent(recent_enemy_kills, t, 90)),
        "recent_kill_diff": float(len(recent_team_kills) - len(recent_enemy_kills)),
        "recent_vision": float(len(recent_vision)),
        "recent_vision_45": float(count_recent(recent_vision, t, 45)),
        "recent_vision_90": float(count_recent(recent_vision, t, 90)),
        "recent_runes": float(len(recent_runes)),
        "recent_runes_45": float(count_recent(recent_runes, t, 45)),
        "recent_runes_90": float(count_recent(recent_runes, t, 90)),
        "num_past_teamfights": as_float(state.get("num_past_teamfights")),
        "own_towers_lost": as_float(pressure.get("own_towers_lost")),
        "enemy_towers_lost": as_float(pressure.get("enemy_towers_lost")),
        "own_barracks_lost": as_float(pressure.get("own_barracks_lost")),
        "enemy_barracks_lost": as_float(pressure.get("enemy_barracks_lost")),
        "own_ancient_lost": as_float(pressure.get("own_ancient_lost")),
        "enemy_ancient_lost": as_float(pressure.get("enemy_ancient_lost")),
    }
    feats["gold_adv_ratio"] = safe_div(feats["team_gold_advantage"], feats["team_gold_total"] + feats["enemy_gold_total"])
    feats["xp_adv_ratio"] = safe_div(feats["team_xp_advantage"], feats["team_xp_total"] + feats["enemy_xp_total"])
    feats["tower_lost_diff_enemy_minus_own"] = feats["enemy_towers_lost"] - feats["own_towers_lost"]
    feats.update(map_features(state, team))

    return feats


def matrix(rows: list[dict[str, Any]], feature_names: list[str] | None = None) -> tuple[np.ndarray, list[str]]:
    dicts = [row_features(row) for row in rows]
    if feature_names is None:
        feature_names = sorted({key for item in dicts for key in item})
    x = np.array([[item.get(name, 0.0) for name in feature_names] for item in dicts], dtype=np.float32)
    return x, feature_names


def labels(rows: list[dict[str, Any]], mode: str) -> list[str]:
    if mode == "primary":
        return [str(row.get("primary_action") or "") for row in rows]
    if mode == "family":
        return [action_family(str(row.get("primary_action") or "")) for row in rows]
    raise ValueError(f"unknown label mode: {mode}")


def model_metrics(model: Any, x_train: np.ndarray, y_train: list[str], x_test: np.ndarray, y_test: list[str], labels_order: list[str]) -> dict[str, Any]:
    model.fit(x_train, y_train)
    pred = model.predict(x_test)
    return {
        "accuracy": round(float(accuracy_score(y_test, pred)), 6),
        "macro_f1": round(float(f1_score(y_test, pred, labels=labels_order, average="macro", zero_division=0)), 6),
        "weighted_f1": round(float(f1_score(y_test, pred, labels=labels_order, average="weighted", zero_division=0)), 6),
        "pred_counts": dict(Counter(pred)),
        "report": classification_report(y_test, pred, labels=labels_order, output_dict=True, zero_division=0),
        "confusion": confusion_matrix(y_test, pred, labels=labels_order).tolist(),
    }


def summarize_features(rows: list[dict[str, Any]]) -> dict[str, Any]:
    buckets: dict[str, list[dict[str, float]]] = defaultdict(list)
    for row in rows:
        buckets[str(row.get("primary_action") or "")].append(row_features(row))
    selected = [
        "team_gold_advantage",
        "team_xp_advantage",
        "tower_lost_diff_enemy_minus_own",
        "recent_objectives_60",
        "recent_teamfights_90",
        "recent_team_kills_90",
        "recent_enemy_kills_90",
        "recent_vision_90",
        "recent_runes_90",
        "top_push_window",
        "mid_push_window",
        "bot_push_window",
        "top_defense_pressure",
        "mid_defense_pressure",
        "bot_defense_pressure",
    ]
    out: dict[str, Any] = {}
    for action, items in sorted(buckets.items()):
        row: dict[str, Any] = {"support": len(items)}
        for key in selected:
            vals = [item.get(key, 0.0) for item in items]
            row[key] = {
                "mean": round(float(np.mean(vals)), 4) if vals else 0.0,
                "p50": round(float(np.percentile(vals, 50)), 4) if vals else 0.0,
                "p90": round(float(np.percentile(vals, 90)), 4) if vals else 0.0,
            }
        out[action] = row
    return out


def metadata_by_sample(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        sid = str(row.get("sample_id") or row.get("source_sample_id") or "")
        if sid:
            out[sid] = row
    return out


def future_source_audit(clean_rows: list[dict[str, Any]], original_rows: list[dict[str, Any]]) -> dict[str, Any]:
    original = metadata_by_sample(original_rows)
    by_action: dict[str, Counter[str]] = defaultdict(Counter)
    by_family: dict[str, Counter[str]] = defaultdict(Counter)
    delays: dict[str, list[float]] = defaultdict(list)
    missing = 0
    for row in clean_rows:
        sid = str(row.get("source_sample_id") or row.get("sample_id") or "")
        old = original.get(sid)
        if not old:
            missing += 1
            continue
        evidence = old.get("label_evidence") or {}
        action = str(row.get("primary_action") or "")
        source = str(evidence.get("source") or "missing_source")
        by_action[action][source] += 1
        by_family[action_family(action)][source] += 1
        if evidence.get("event_time") is not None and evidence.get("time") is not None:
            delays[action].append(as_float(evidence.get("event_time")) - as_float(evidence.get("time")))
    delay_summary = {
        action: {
            "count": len(values),
            "mean_sec": round(float(np.mean(values)), 3) if values else 0.0,
            "p50_sec": round(float(np.percentile(values, 50)), 3) if values else 0.0,
            "p90_sec": round(float(np.percentile(values, 90)), 3) if values else 0.0,
        }
        for action, values in sorted(delays.items())
    }
    return {
        "missing_original_rows": missing,
        "primary_source_counts": {action: dict(counter) for action, counter in sorted(by_action.items())},
        "family_source_counts": {family: dict(counter) for family, counter in sorted(by_family.items())},
        "future_delay_by_action": delay_summary,
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    headers = list(rows[0].keys())
    lines = [",".join(headers)]
    for row in rows:
        values = []
        for header in headers:
            text = str(row.get(header, ""))
            if any(ch in text for ch in [",", "\"", "\n"]):
                text = "\"" + text.replace("\"", "\"\"") + "\""
            values.append(text)
        lines.append(",".join(values))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def report_rows(report: dict[str, Any], order: list[str]) -> list[dict[str, Any]]:
    rows = []
    for label in order:
        item = report.get(label) or {}
        rows.append(
            {
                "label": label,
                "precision": round(float(item.get("precision", 0.0)), 6),
                "recall": round(float(item.get("recall", 0.0)), 6),
                "f1": round(float(item.get("f1-score", 0.0)), 6),
                "support": int(item.get("support", 0)),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit whether V4 labels are predictable from clean visible state.")
    parser.add_argument("--clean_dir", type=Path, default=Path("data_tig/opendota_pro_200_tig_v4_3_clean_rich_state"))
    parser.add_argument("--original_dir", type=Path, default=Path("data_tig/opendota_pro_200_tig_v4_1_semantic"))
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/audit/v4_4_label_state_alignment"))
    args = parser.parse_args()

    train = read_jsonl(args.clean_dir / "sft_train_balanced.jsonl")
    train_positive = read_jsonl(args.clean_dir / "sft_train_positive.jsonl")
    val = read_jsonl(args.clean_dir / "sft_val_positive.jsonl")
    test = read_jsonl(args.clean_dir / "sft_test_positive.jsonl")
    original_train = read_jsonl(args.original_dir / "sft_train_balanced.jsonl") if args.original_dir else []
    original_test = read_jsonl(args.original_dir / "sft_test_positive.jsonl") if args.original_dir else []

    x_train, feature_names = matrix(train)
    x_train_positive, _ = matrix(train_positive, feature_names)
    x_val, _ = matrix(val, feature_names)
    x_test, _ = matrix(test, feature_names)

    summary: dict[str, Any] = {
        "clean_dir": str(args.clean_dir),
        "original_dir": str(args.original_dir),
        "counts": {
            "train_balanced": len(train),
            "train_positive": len(train_positive),
            "val_positive": len(val),
            "test_positive": len(test),
        },
        "target_counts": {
            "train_balanced_primary": dict(Counter(labels(train, "primary"))),
            "train_positive_primary": dict(Counter(labels(train_positive, "primary"))),
            "test_primary": dict(Counter(labels(test, "primary"))),
            "test_family": dict(Counter(labels(test, "family"))),
        },
        "feature_count": len(feature_names),
        "feature_names": feature_names,
        "models": {},
        "future_source_audit": {},
        "feature_summary_by_action": {
            "train_positive": summarize_features(train_positive),
            "test_positive": summarize_features(test),
        },
    }

    if original_train or original_test:
        summary["future_source_audit"] = {
            "train_balanced": future_source_audit(train, original_train),
            "test_positive": future_source_audit(test, original_test),
        }

    clean_source_counts = {
        "train_balanced": dict(Counter((row.get("label_evidence_clean") or {}).get("source") for row in train)),
        "test_positive": dict(Counter((row.get("label_evidence_clean") or {}).get("source") for row in test)),
    }
    summary["clean_source_counts"] = clean_source_counts

    primary_order = [action for action in ACTIONS if action in set(labels(train, "primary")) | set(labels(test, "primary"))]
    family_order = sorted(set(labels(train, "family")) | set(labels(test, "family")))

    model_specs = {
        "dummy_most_frequent": DummyClassifier(strategy="most_frequent"),
        "dummy_stratified": DummyClassifier(strategy="stratified", random_state=42),
        "logistic_balanced": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0, multi_class="auto", random_state=42),
        ),
        "random_forest_balanced": RandomForestClassifier(
            n_estimators=500,
            max_depth=10,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        ),
    }

    for mode, order in (("primary", primary_order), ("family", family_order)):
        y_train = labels(train, mode)
        y_train_positive = labels(train_positive, mode)
        y_val = labels(val, mode)
        y_test = labels(test, mode)
        summary["models"][mode] = {}
        for name, model in model_specs.items():
            train_x = x_train_positive if name.endswith("_positive") else x_train
            train_y = y_train_positive if name.endswith("_positive") else y_train
            metrics = model_metrics(model, train_x, train_y, x_test, y_test, order)
            summary["models"][mode][name] = metrics
            write_csv(args.output_dir / f"{mode}_{name}_per_label.csv", report_rows(metrics["report"], order))

        val_metrics = model_metrics(
            RandomForestClassifier(
                n_estimators=500,
                max_depth=10,
                min_samples_leaf=5,
                class_weight="balanced_subsample",
                random_state=7,
                n_jobs=-1,
            ),
            x_train,
            y_train,
            x_val,
            y_val,
            order,
        )
        summary["models"][mode]["random_forest_val_check"] = val_metrics
        write_csv(args.output_dir / f"{mode}_random_forest_val_check_per_label.csv", report_rows(val_metrics["report"], order))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")

    compact = {
        "counts": summary["counts"],
        "primary_models": {
            name: {k: metrics[k] for k in ("accuracy", "macro_f1", "weighted_f1")}
            for name, metrics in summary["models"]["primary"].items()
        },
        "family_models": {
            name: {k: metrics[k] for k in ("accuracy", "macro_f1", "weighted_f1")}
            for name, metrics in summary["models"]["family"].items()
        },
        "test_clean_sources": summary["clean_source_counts"]["test_positive"],
    }
    print(json.dumps(compact, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
