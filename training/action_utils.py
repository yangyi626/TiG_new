from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import yaml


DEFAULT_ACTIONS = [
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

ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.IGNORECASE | re.DOTALL)
SPLIT_RE = re.compile(r"[,，;；/、\n]+")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def load_action_names(path: str | Path | None = None) -> list[str]:
    if path is None:
        return list(DEFAULT_ACTIONS)
    with Path(path).open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return [item["name"] for item in cfg["actions"]]


def action_lookup(action_names: list[str]) -> dict[str, str]:
    lookup: dict[str, str] = {}
    for action in action_names:
        lookup[canonical_key(action)] = action
    return lookup


def canonical_key(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def extract_answer_text(text: str) -> tuple[str, bool]:
    matches = ANSWER_RE.findall(text or "")
    if matches:
        return matches[-1].strip(), True
    return (text or "").strip(), False


def parse_answer_actions(text: str, action_names: list[str]) -> dict[str, Any]:
    answer_text, has_tag = extract_answer_text(text)
    lookup = action_lookup(action_names)
    actions: list[str] = []
    unknown: list[str] = []

    for part in SPLIT_RE.split(answer_text):
        item = re.sub(r"<[^>]+>", "", part).strip().strip(".。")
        if not item:
            continue
        action = lookup.get(canonical_key(item))
        if action is None:
            unknown.append(item)
            continue
        if action not in actions:
            actions.append(action)

    valid = has_tag and 1 <= len(actions) <= 2 and not unknown
    return {
        "answer_text": answer_text,
        "has_answer_tag": has_tag,
        "actions": actions,
        "unknown_actions": unknown,
        "valid_format": valid,
    }


def target_actions_from_row(row: dict[str, Any], action_names: list[str]) -> list[str]:
    if isinstance(row.get("gt_actions"), list) and row["gt_actions"]:
        return [str(action) for action in row["gt_actions"]]
    actions = []
    if row.get("primary_action"):
        actions.append(str(row["primary_action"]))
    if isinstance(row.get("secondary_actions"), list):
        actions.extend(str(action) for action in row["secondary_actions"])
    if actions:
        return actions
    messages = row.get("messages")
    if isinstance(messages, list) and messages:
        parsed = parse_answer_actions(str(messages[-1].get("content", "")), action_names)
        return parsed["actions"]
    return []


def prompt_from_row(row: dict[str, Any]) -> str:
    if isinstance(row.get("prompt"), str):
        return row["prompt"]
    messages = row.get("messages")
    if isinstance(messages, list) and messages:
        for message in messages:
            if message.get("role") == "user":
                return str(message.get("content", ""))
    return ""


def target_text_from_row(row: dict[str, Any]) -> str:
    messages = row.get("messages")
    if isinstance(messages, list) and messages:
        for message in reversed(messages):
            if message.get("role") == "assistant":
                return str(message.get("content", ""))
    if isinstance(row.get("completion"), str):
        return row["completion"]
    if isinstance(row.get("target"), str):
        return row["target"]
    return ""


def prediction_text_from_row(row: dict[str, Any]) -> str:
    for key in ("generated_text", "output", "prediction", "response", "text", "completion"):
        if isinstance(row.get(key), str):
            return row[key]
    messages = row.get("messages")
    if isinstance(messages, list) and messages:
        return str(messages[-1].get("content", ""))
    return ""
