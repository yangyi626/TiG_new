from __future__ import annotations

import argparse
import copy
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


GAME_STATE_RE = re.compile(r"(<game_state>\n)(.*?)(\n</game_state>)", re.DOTALL)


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


def row_key(row: dict[str, Any]) -> str:
    return str(row.get("source_sample_id") or row.get("sample_id") or f"{row.get('match_id')}:{row.get('t')}:{row.get('team')}")


def dedupe_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for row in rows:
        key = row_key(row)
        if key in seen:
            continue
        seen.add(key)
        out.append(row)
    return out


def stratified_sample(rows: list[dict[str, Any]], n: int, seed: int) -> list[dict[str, Any]]:
    if n <= 0 or n >= len(rows):
        return list(rows)
    rng = random.Random(seed)
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        buckets[str(row.get("primary_action") or "<missing>")].append(row)
    for bucket in buckets.values():
        rng.shuffle(bucket)

    labels = sorted(buckets)
    selected: list[dict[str, Any]] = []
    while len(selected) < n and labels:
        progressed = False
        for label in list(labels):
            bucket = buckets[label]
            if not bucket:
                labels.remove(label)
                continue
            selected.append(bucket.pop())
            progressed = True
            if len(selected) >= n:
                break
        if not progressed:
            break
    rng.shuffle(selected)
    return selected


def compact_state_for_teacher(row: dict[str, Any]) -> dict[str, Any]:
    semantic = row.get("semantic_state") or {}
    state = row.get("state") or {}
    return {
        "sample_id": row.get("sample_id"),
        "match_id": row.get("match_id"),
        "t": row.get("t"),
        "team": row.get("team"),
        "semantic_state": semantic,
        "audit_state_slice": {
            "team_gold_advantage": state.get("team_gold_advantage"),
            "team_xp_advantage": state.get("team_xp_advantage"),
            "game_phase": state.get("game_phase"),
            "perspective_team": state.get("perspective_team"),
            "team_building_pressure": state.get("team_building_pressure"),
            "map_objective_counts": state.get("map_objective_counts"),
            "recent_objectives": state.get("recent_objectives"),
            "recent_teamfights": state.get("recent_teamfights"),
            "recent_team_kills": state.get("recent_team_kills"),
            "recent_enemy_kills": state.get("recent_enemy_kills"),
        },
    }


def parse_json_object(text: str) -> dict[str, Any] | None:
    cleaned = (text or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end < start:
        return None
    try:
        return json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError:
        return None


def sanitize_teacher_think(text: str) -> str:
    text = re.sub(r"</?think>", "", text or "", flags=re.IGNORECASE).strip()
    text = re.sub(r"</?answer>.*", "", text, flags=re.IGNORECASE | re.DOTALL).strip()
    text = re.sub(r"\s+", " ", text)
    return text[:1200]


def actions_text(row: dict[str, Any]) -> str:
    actions = []
    if row.get("primary_action"):
        actions.append(str(row["primary_action"]))
    actions.extend(str(item) for item in row.get("secondary_actions") or [])
    return ",".join(actions)


def inject_state_reading(row: dict[str, Any], state_reading: dict[str, Any]) -> dict[str, Any]:
    new_row = copy.deepcopy(row)
    semantic = copy.deepcopy(new_row.get("semantic_state") or {})
    semantic["llm_state_reading"] = state_reading
    new_row["semantic_state"] = semantic

    state_json = json.dumps(semantic, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    prompt = str(new_row.get("prompt") or "")
    def replace_match(match: re.Match[str]) -> str:
        return f"{match.group(1)}{state_json}{match.group(3)}"

    if GAME_STATE_RE.search(prompt):
        prompt = GAME_STATE_RE.sub(replace_match, prompt, count=1)
    else:
        messages = new_row.get("messages") or []
        for message in messages:
            if message.get("role") == "user":
                prompt = str(message.get("content") or "")
                prompt = GAME_STATE_RE.sub(replace_match, prompt, count=1)
                break
    new_row["prompt"] = prompt
    messages = new_row.get("messages") or []
    for message in messages:
        if message.get("role") == "user":
            message["content"] = prompt
    new_row["messages"] = messages
    return new_row


def replace_teacher_output(row: dict[str, Any], teacher_think: str) -> dict[str, Any]:
    new_row = copy.deepcopy(row)
    assistant = f"<think>{sanitize_teacher_think(teacher_think)}</think>\n<answer>{actions_text(new_row)}</answer>"
    messages = new_row.get("messages") or []
    found = False
    for message in messages:
        if message.get("role") == "assistant":
            message["content"] = assistant
            found = True
    if not found:
        messages.append({"role": "assistant", "content": assistant})
    new_row["messages"] = messages
    new_row["teacher_think"] = sanitize_teacher_think(teacher_think)
    new_row["v4_2_note"] = "llm_state_reading is generated without target labels; teacher_think is generated with target actions for SFT supervision."
    return new_row


class LocalTeacher:
    def __init__(self, model_name_or_path: str, *, bf16: bool, fp16: bool, max_input_tokens: int) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True, use_fast=False)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        dtype = torch.bfloat16 if bf16 else (torch.float16 if fp16 else "auto")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            trust_remote_code=True,
            torch_dtype=dtype,
            device_map="auto",
        )
        self.model.eval()
        self.max_input_tokens = max_input_tokens

    def chat_prompts(self, messages_list: list[list[dict[str, str]]]) -> list[str]:
        prompts: list[str] = []
        for messages in messages_list:
            if getattr(self.tokenizer, "chat_template", None):
                prompts.append(self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
            else:
                text = ""
                for message in messages:
                    text += f"{message['role'].title()}:\n{message['content']}\n\n"
                prompts.append(text + "Assistant:\n")
        return prompts

    def generate(self, messages_list: list[list[dict[str, str]]], *, max_new_tokens: int, temperature: float) -> list[str]:
        prompts = self.chat_prompts(messages_list)
        inputs = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_input_tokens,
        ).to(self.model.device)
        do_sample = temperature > 0
        with torch.no_grad():
            generated = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                temperature=temperature if do_sample else None,
                top_p=0.9 if do_sample else None,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        prompt_len = inputs["input_ids"].shape[-1]
        return [self.tokenizer.decode(ids[prompt_len:], skip_special_tokens=True).strip() for ids in generated]


def state_reading_messages(row: dict[str, Any], action_names: list[str]) -> list[dict[str, str]]:
    state_json = json.dumps(compact_state_for_teacher(row), ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    schema = {
        "tempo": "short assessment of advantage/even/behind and why",
        "phase_read": "early/mid/late game strategic read",
        "lane_pressure": {"top": "pushable/threatened/neutral + reason", "mid": "...", "bot": "..."},
        "fight_readiness": "strong/playable/weak + reason",
        "objective_windows": ["current objective windows if visible"],
        "map_risks": ["important risks from visible history"],
        "candidate_actions": [{"action": "one candidate action", "support": "strong|medium|weak", "reason": "visible evidence"}],
        "avoid_actions": [{"action": "one weak action", "reason": "why it is weak now"}],
        "key_signals": ["3-6 concrete signals from state"],
    }
    return [
        {
            "role": "system",
            "content": (
                "You are a Dota 2 macro strategy analyst. Output strict JSON only. "
                "Use only the current and historical state. Do not use future events, labels, replay outcomes, or hidden information. "
                "The JSON will be inserted into a model input, so do not reveal any ground-truth answer."
            ),
        },
        {
            "role": "user",
            "content": (
                "Read this Dota 2 state and convert it into compact tactical semantics.\n"
                f"Candidate actions: {', '.join(action_names)}\n"
                f"Required JSON schema: {json.dumps(schema, ensure_ascii=False)}\n"
                f"State:\n{state_json}"
            ),
        },
    ]


def teacher_think_messages(row: dict[str, Any], action_names: list[str]) -> list[dict[str, str]]:
    state_json = json.dumps(compact_state_for_teacher(row), ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    reading_json = json.dumps(row.get("semantic_state", {}).get("llm_state_reading", {}), ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return [
        {
            "role": "system",
            "content": (
                "You write concise teacher reasoning for supervised Dota 2 macro-strategy data. "
                "Output strict JSON only. Use visible evidence only. Do not mention labels, dataset construction, replay, or ground truth."
            ),
        },
        {
            "role": "user",
            "content": (
                "Write a high-quality <think> rationale for the target macro actions. "
                "The rationale should be 4-6 concise sentences, action-specific, and should explain why the primary action is better than tempting alternatives.\n"
                f"Candidate actions: {', '.join(action_names)}\n"
                f"Primary action to justify: {row.get('primary_action')}\n"
                f"Secondary actions to justify: {row.get('secondary_actions') or []}\n"
                "Return JSON: {\"teacher_think\":\"...\"}\n"
                f"LLM state reading:\n{reading_json}\n"
                f"Original visible state:\n{state_json}"
            ),
        },
    ]


def load_action_names(path: str | Path) -> list[str]:
    import yaml

    with Path(path).open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return [item["name"] for item in cfg["actions"]]


def fallback_state_reading(raw_text: str) -> dict[str, Any]:
    return {
        "tempo": "unknown from teacher fallback",
        "phase_read": "teacher output could not be parsed as JSON",
        "lane_pressure": {},
        "fight_readiness": "unknown",
        "objective_windows": [],
        "map_risks": [],
        "candidate_actions": [],
        "avoid_actions": [],
        "key_signals": [sanitize_teacher_think(raw_text)[:400]] if raw_text else [],
        "parse_fallback": True,
    }


def enrich_rows(
    *,
    rows: list[dict[str, Any]],
    teacher: LocalTeacher,
    action_names: list[str],
    batch_size: int,
    state_max_new_tokens: int,
    think_max_new_tokens: int,
    temperature: float,
    output_path: Path,
    split: str,
) -> list[dict[str, Any]]:
    enriched: list[dict[str, Any]] = []
    existing_by_key: dict[str, dict[str, Any]] = {}
    if output_path.exists():
        existing = read_jsonl(output_path)
        existing_by_key = {row_key(row): row for row in existing}
        enriched.extend(existing)

    remaining = [row for row in rows if row_key(row) not in existing_by_key]
    print(json.dumps({"split": split, "selected": len(rows), "already_done": len(existing_by_key), "remaining": len(remaining)}, ensure_ascii=False))
    for start in range(0, len(remaining), batch_size):
        batch = remaining[start : start + batch_size]
        state_outputs = teacher.generate(
            [state_reading_messages(row, action_names) for row in batch],
            max_new_tokens=state_max_new_tokens,
            temperature=temperature,
        )
        rows_with_reading: list[dict[str, Any]] = []
        for row, output in zip(batch, state_outputs, strict=True):
            parsed = parse_json_object(output)
            reading = parsed if isinstance(parsed, dict) else fallback_state_reading(output)
            enriched_row = inject_state_reading(row, reading)
            enriched_row["llm_state_reading_raw_preview"] = output[:500]
            rows_with_reading.append(enriched_row)

        think_outputs = teacher.generate(
            [teacher_think_messages(row, action_names) for row in rows_with_reading],
            max_new_tokens=think_max_new_tokens,
            temperature=temperature,
        )
        for row, output in zip(rows_with_reading, think_outputs, strict=True):
            parsed = parse_json_object(output)
            if isinstance(parsed, dict) and isinstance(parsed.get("teacher_think"), str):
                think = parsed["teacher_think"]
            else:
                think = output
            enriched.append(replace_teacher_output(row, think))

        write_jsonl(output_path, enriched)
        print(
            json.dumps(
                {
                    "split": split,
                    "done": len(enriched),
                    "selected": len(rows),
                    "output": str(output_path),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    return enriched


def select_rows(source_dir: Path, split: str, sample_count: int, seed: int) -> list[dict[str, Any]]:
    file_name = {
        "train": "sft_train_positive.jsonl",
        "val": "sft_val_positive.jsonl",
        "test": "sft_test_positive.jsonl",
    }[split]
    rows = dedupe_rows(read_jsonl(source_dir / file_name))
    return stratified_sample(rows, sample_count, seed)


def write_summary(output_dir: Path, selected: dict[str, list[dict[str, Any]]], args: argparse.Namespace) -> None:
    summary: dict[str, Any] = {
        "dataset": "opendota_pro_tig_v4_2_mini_llm_semantic",
        "source_dir": str(args.source_dir),
        "teacher_model": args.teacher_model,
        "seed": args.seed,
        "splits": {},
        "notes": [
            "llm_state_reading is generated before target actions are shown to the teacher.",
            "teacher_think is generated with target actions and used only in assistant-side SFT supervision.",
        ],
    }
    for split, rows in selected.items():
        counts: dict[str, int] = defaultdict(int)
        for row in rows:
            counts[str(row.get("primary_action"))] += 1
        summary["splits"][split] = {"rows": len(rows), "primary_counts": dict(sorted(counts.items()))}
    (output_dir / "build_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build V4.2-mini with LLM state reading and teacher think.")
    parser.add_argument("--source_dir", type=Path, default=Path("data_tig/opendota_pro_200_tig_v4_1_semantic"))
    parser.add_argument("--output_dir", type=Path, default=Path("data_tig/opendota_pro_200_tig_v4_2_mini_llm_semantic"))
    parser.add_argument("--action_space", type=Path, default=Path("configs/action_space_opendota_v2.yaml"))
    parser.add_argument("--teacher_model", required=True)
    parser.add_argument("--train_samples", type=int, default=480)
    parser.add_argument("--val_samples", type=int, default=120)
    parser.add_argument("--test_samples", type=int, default=240)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--state_max_new_tokens", type=int, default=448)
    parser.add_argument("--think_max_new_tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--max_input_tokens", type=int, default=4096)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--select_only", action="store_true")
    parser.add_argument("--only_split", choices=["all", "train", "val", "test"], default="all")
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_id", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.num_shards < 1:
        raise ValueError("--num_shards must be >= 1")
    if args.shard_id < 0 or args.shard_id >= args.num_shards:
        raise ValueError("--shard_id must be in [0, num_shards)")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    action_names = load_action_names(args.action_space)
    selected = {
        "train": select_rows(args.source_dir, "train", args.train_samples, args.seed),
        "val": select_rows(args.source_dir, "val", args.val_samples, args.seed + 1),
        "test": select_rows(args.source_dir, "test", args.test_samples, args.seed + 2),
    }
    write_summary(args.output_dir, selected, args)
    splits_to_process = ["train", "val", "test"] if args.only_split == "all" else [args.only_split]
    if args.num_shards > 1:
        selected = {
            split: [row for idx, row in enumerate(rows) if idx % args.num_shards == args.shard_id]
            for split, rows in selected.items()
        }
    if args.select_only:
        for split, rows in selected.items():
            write_jsonl(args.output_dir / f"selected_{split}.jsonl", rows)
        return

    teacher = LocalTeacher(
        args.teacher_model,
        bf16=args.bf16,
        fp16=args.fp16,
        max_input_tokens=args.max_input_tokens,
    )
    final_rows: dict[str, list[dict[str, Any]]] = {}
    shard_dir = args.output_dir / "shards"
    for split in splits_to_process:
        if args.num_shards > 1:
            output_name = f"{split}_shard_{args.shard_id:02d}_of_{args.num_shards:02d}.jsonl"
            output_path = shard_dir / output_name
        elif split == "train":
            output_path = args.output_dir / "sft_train_balanced.jsonl"
        else:
            output_path = args.output_dir / f"sft_{split}_positive.jsonl"
        final_rows[split] = enrich_rows(
            rows=selected[split],
            teacher=teacher,
            action_names=action_names,
            batch_size=args.batch_size,
            state_max_new_tokens=args.state_max_new_tokens,
            think_max_new_tokens=args.think_max_new_tokens,
            temperature=args.temperature,
            output_path=output_path,
            split=split,
        )
        if args.num_shards == 1 and split == "train":
            write_jsonl(args.output_dir / "sft_train_positive.jsonl", final_rows[split])
        if args.num_shards == 1 and split in {"val", "test"}:
            write_jsonl(args.output_dir / f"sft_{split}.jsonl", final_rows[split])
    if args.num_shards == 1 and args.only_split == "all":
        write_summary(args.output_dir, final_rows, args)


if __name__ == "__main__":
    main()
