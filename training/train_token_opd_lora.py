from __future__ import annotations

import argparse
import json
import os
import random
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from action_utils import load_action_names, parse_answer_actions, prompt_from_row, read_jsonl, target_actions_from_row


ANSWER_CONTENT_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.IGNORECASE | re.DOTALL)


def safe_div(num: float, den: float) -> float:
    return num / den if den else 0.0


class RowDataset(Dataset[dict[str, Any]]):
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.rows[idx]


def collate_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return rows


def maybe_limit(rows: list[dict[str, Any]], limit: int | None, seed: int) -> list[dict[str, Any]]:
    if limit is None or limit <= 0 or limit >= len(rows):
        return rows
    selected = list(rows)
    random.Random(seed).shuffle(selected)
    return selected[:limit]


def module_device(model: torch.nn.Module) -> torch.device:
    return next(model.parameters()).device


def device_map_for(device: str) -> dict[str, int] | dict[str, str]:
    if device.startswith("cuda:"):
        return {"": int(device.split(":", 1)[1])}
    return {"": device}


def disable_dropout(model: torch.nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0


def compact_json(value: Any, max_chars: int = 280) -> str:
    if value in (None, {}, []):
        return ""
    text = json.dumps(value, ensure_ascii=False, sort_keys=True)
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3] + "..."


def decision_features_from_row(row: dict[str, Any]) -> dict[str, Any]:
    if isinstance(row.get("decision_features"), dict):
        return row["decision_features"]
    rich = row.get("tig_rich_state")
    if isinstance(rich, dict) and isinstance(rich.get("decision_features"), dict):
        return rich["decision_features"]
    return {}


def candidate_lines(row: dict[str, Any], top_k: int = 4) -> list[str]:
    candidates = row.get("all_clean_label_candidates")
    if not isinstance(candidates, list):
        return []
    lines = []
    for cand in candidates[:top_k]:
        if not isinstance(cand, dict):
            continue
        action = cand.get("action", "?")
        source = cand.get("source", "?")
        confidence = cand.get("confidence", "?")
        desc = cand.get("description", "")
        lines.append(f"{action} from {source}, confidence={confidence}: {desc}")
    return lines


def feature_summary(row: dict[str, Any]) -> str:
    features = decision_features_from_row(row)
    if not features:
        return ""

    fight = features.get("fight_signal") if isinstance(features.get("fight_signal"), dict) else {}
    pickoff = features.get("pickoff_signal") if isinstance(features.get("pickoff_signal"), dict) else {}
    farm = features.get("farm_signal") if isinstance(features.get("farm_signal"), dict) else {}
    objective = features.get("objective_pressure") if isinstance(features.get("objective_pressure"), dict) else {}

    parts = []
    if fight:
        parts.append(
            "fight="
            + compact_json(
                {
                    "strength": fight.get("strength"),
                    "team_kills_45": fight.get("team_kills_45"),
                    "enemy_kills_45": fight.get("enemy_kills_45"),
                    "completed_teamfights_60": fight.get("completed_teamfights_60"),
                },
                220,
            )
        )
    if pickoff:
        parts.append(
            "pickoff="
            + compact_json(
                {
                    "is_candidate": pickoff.get("is_candidate"),
                    "blocked_by": pickoff.get("blocked_by"),
                    "recent_team_kill_without_trade": pickoff.get("recent_team_kill_without_trade"),
                },
                220,
            )
        )
    lanes = objective.get("lanes") if isinstance(objective.get("lanes"), dict) else {}
    if lanes:
        lane_bits = []
        for lane in ("top", "mid", "bot"):
            lane_state = lanes.get(lane)
            if isinstance(lane_state, dict):
                lane_bits.append(f"{lane}:{lane_state.get('status')}->{lane_state.get('suggested_action_if_strong')}")
        if lane_bits:
            parts.append("lanes=" + "; ".join(lane_bits))
    roshan = objective.get("roshan") if isinstance(objective.get("roshan"), dict) else {}
    if roshan:
        parts.append(
            "roshan="
            + compact_json(
                {
                    "advantage_roshan_window": roshan.get("advantage_roshan_window"),
                    "min_time_met": roshan.get("min_time_met"),
                    "recent_roshan_event": roshan.get("recent_roshan_event"),
                },
                180,
            )
        )
    if farm:
        parts.append(
            "farm="
            + compact_json(
                {
                    "is_fallback_candidate": farm.get("is_fallback_candidate"),
                    "resource_growth_score": farm.get("resource_growth_score"),
                },
                160,
            )
        )
    return " | ".join(part for part in parts if part)


def set_f1(pred_actions: list[str], target_actions: list[str]) -> float:
    pred = set(pred_actions)
    target = set(target_actions)
    if not pred and not target:
        return 1.0
    if not pred or not target:
        return 0.0
    overlap = len(pred & target)
    return safe_div(2.0 * overlap, len(pred) + len(target))


def action_metrics(prediction: str, target_actions: list[str], action_names: list[str]) -> dict[str, Any]:
    parsed = parse_answer_actions(prediction, action_names)
    pred_actions = parsed["actions"]
    return {
        "primary_correct": bool(pred_actions and target_actions and pred_actions[0] == target_actions[0]),
        "set_f1": set_f1(pred_actions, target_actions),
        "valid_format": bool(parsed["valid_format"]),
        "pred_actions": pred_actions,
        "unknown_actions": parsed["unknown_actions"],
    }


def build_hindsight_hint(
    row: dict[str, Any],
    action_names: list[str],
    student_text: str,
) -> tuple[str, dict[str, Any]]:
    target_actions = target_actions_from_row(row, action_names)
    metrics = action_metrics(student_text, target_actions, action_names)
    pred_actions = metrics["pred_actions"]
    secondary = target_actions[1:]

    evidence = row.get("label_evidence_clean") if isinstance(row.get("label_evidence_clean"), dict) else {}
    lines = [
        "Gold actions: primary="
        + (target_actions[0] if target_actions else "<missing>")
        + ", secondary="
        + (", ".join(secondary) if secondary else "none")
        + ".",
        "Student prediction: actions="
        + (", ".join(pred_actions) if pred_actions else "<none>")
        + f", valid_format={metrics['valid_format']}, "
        + f"primary_correct={metrics['primary_correct']}, set_f1={metrics['set_f1']:.3f}.",
    ]
    if evidence:
        lines.append(
            "Gold evidence: "
            + f"source={evidence.get('source')}, confidence={evidence.get('confidence')}, "
            + f"description={evidence.get('description')}, details={compact_json(evidence.get('details'), 360)}."
        )

    features = feature_summary(row)
    if features:
        lines.append("Boundary features: " + features + ".")

    candidates = candidate_lines(row)
    if candidates:
        lines.append("Top candidate labels: " + " || ".join(candidates) + ".")

    return "\n".join(lines), metrics


def build_chat_prompt(row: dict[str, Any], tokenizer: Any) -> str:
    prompt = prompt_from_row(row)
    messages = [{"role": "user", "content": prompt}]
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return f"User:\n{prompt}\n\nAssistant:\n"


def build_teacher_chat_prompt(row: dict[str, Any], tokenizer: Any, hint: str) -> str:
    prompt = prompt_from_row(row)
    teacher_prompt = (
        prompt
        + "\n\n# Teacher-only hindsight (not visible to the student at inference)\n"
        + hint
    )
    messages = [{"role": "user", "content": teacher_prompt}]
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return f"User:\n{teacher_prompt}\n\nAssistant:\n"


def encode_prompt(
    tokenizer: Any,
    text: str,
    max_prompt_length: int,
    device: torch.device,
    truncation_side: str | None = None,
) -> torch.Tensor:
    old_side = getattr(tokenizer, "truncation_side", "right")
    if truncation_side is not None:
        tokenizer.truncation_side = truncation_side
    try:
        encoded = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=max_prompt_length,
            add_special_tokens=False,
        )
    finally:
        if truncation_side is not None:
            tokenizer.truncation_side = old_side
    return encoded["input_ids"][0].to(device)


def pad_token_sequences(
    seqs: Sequence[torch.Tensor],
    pad_token_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(int(seq.numel()) for seq in seqs)
    ids = torch.full((len(seqs), max_len), pad_token_id, dtype=torch.long, device=device)
    mask = torch.zeros((len(seqs), max_len), dtype=torch.long, device=device)
    for idx, seq in enumerate(seqs):
        seq = seq.to(device=device, dtype=torch.long)
        length = int(seq.numel())
        ids[idx, :length] = seq
        mask[idx, :length] = 1
    return ids, mask


def pad_float_sequences(seqs: Sequence[torch.Tensor], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(int(seq.numel()) for seq in seqs)
    values = torch.zeros((len(seqs), max_len), dtype=torch.float32, device=device)
    mask = torch.zeros((len(seqs), max_len), dtype=torch.float32, device=device)
    for idx, seq in enumerate(seqs):
        seq = seq.to(device=device, dtype=torch.float32)
        length = int(seq.numel())
        values[idx, :length] = seq
        mask[idx, :length] = 1.0
    return values, mask


def answer_content_mask(
    tokenizer: Any,
    text: str,
    response_len: int,
    device: torch.device,
    fallback: str,
) -> torch.Tensor:
    mask = torch.zeros(response_len, dtype=torch.float32, device=device)
    matches = list(ANSWER_CONTENT_RE.finditer(text or ""))
    if not matches:
        if fallback == "all":
            mask.fill_(1.0)
        return mask

    match = matches[-1]
    content = match.group(1)
    stripped = content.strip()
    if not stripped:
        if fallback == "all":
            mask.fill_(1.0)
        return mask

    leading_ws = len(content) - len(content.lstrip())
    trailing_ws = len(content) - len(content.rstrip())
    start_char = match.start(1) + leading_ws
    end_char = match.end(1) - trailing_ws

    prefix_ids = tokenizer(text[:start_char], add_special_tokens=False)["input_ids"]
    content_ids = tokenizer(text[start_char:end_char], add_special_tokens=False)["input_ids"]
    start = min(len(prefix_ids), response_len)
    end = min(start + len(content_ids), response_len)
    if end > start:
        mask[start:end] = 1.0
    elif fallback == "all":
        mask.fill_(1.0)
    return mask


def response_loss_mask(
    tokenizer: Any,
    text: str,
    response_len: int,
    mode: str,
    fallback: str,
    device: torch.device,
) -> torch.Tensor:
    if mode == "all":
        return torch.ones(response_len, dtype=torch.float32, device=device)
    if mode == "answer":
        return answer_content_mask(tokenizer, text, response_len, device, fallback)
    raise ValueError(f"unknown loss_span: {mode}")


def response_token_logprobs(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_lens: list[int],
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs.logits[:, :-1, :]
    labels = input_ids[:, 1:]
    log_probs = F.log_softmax(logits, dim=-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)

    values: list[torch.Tensor] = []
    lengths: list[int] = []
    for idx, prompt_len in enumerate(prompt_lens):
        seq_len = int(attention_mask[idx].sum().item())
        response_len = max(0, seq_len - int(prompt_len))
        start = max(int(prompt_len) - 1, 0)
        token_log_probs = log_probs[idx, start : start + response_len]
        values.append(token_log_probs)
        lengths.append(response_len)

    max_response_len = max(lengths) if lengths else 0
    padded = log_probs.new_zeros((len(values), max_response_len))
    mask = log_probs.new_zeros((len(values), max_response_len))
    for idx, token_log_probs in enumerate(values):
        length = int(token_log_probs.numel())
        if length:
            padded[idx, :length] = token_log_probs
            mask[idx, :length] = 1.0
    return padded, mask, lengths


def teacher_logprobs_for_response(
    teacher: torch.nn.Module,
    tokenizer: Any,
    row: dict[str, Any],
    hint: str | None,
    response_ids: torch.Tensor,
    max_teacher_prompt_length: int,
    pad_token_id: int,
) -> torch.Tensor:
    teacher_device = module_device(teacher)
    if hint is None:
        teacher_prompt = build_chat_prompt(row, tokenizer)
    else:
        teacher_prompt = build_teacher_chat_prompt(row, tokenizer, hint)
    teacher_prompt_ids = encode_prompt(tokenizer, teacher_prompt, max_teacher_prompt_length, teacher_device, "left")
    response_ids = response_ids.to(device=teacher_device, dtype=torch.long)
    full_ids = torch.cat([teacher_prompt_ids, response_ids], dim=0)
    ids, mask = pad_token_sequences([full_ids], pad_token_id, teacher_device)
    with torch.no_grad():
        logps, _, lengths = response_token_logprobs(teacher, ids, mask, [int(teacher_prompt_ids.numel())])
    response_len = int(response_ids.numel())
    if not lengths or lengths[0] < response_len:
        padded = torch.zeros(response_len, dtype=torch.float32, device=teacher_device)
        if lengths and lengths[0] > 0:
            padded[-lengths[0] :] = logps[0, : lengths[0]].float()
        return padded
    return logps[0, :response_len].float()


def load_causal_lm(
    model_name_or_path: str,
    adapter_path: str | None,
    device: str,
    dtype: torch.dtype,
    trainable: bool,
    args: argparse.Namespace,
) -> torch.nn.Module:
    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        trust_remote_code=True,
        torch_dtype=dtype,
        device_map=device_map_for(device),
    )
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path, is_trainable=trainable)
    elif trainable:
        peft_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=[item.strip() for item in args.target_modules.split(",") if item.strip()],
        )
        model = get_peft_model(model, peft_config)

    if not trainable:
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)
    return model


def save_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TiG OpenClaw-style token-level OPD for LoRA adapters.")
    parser.add_argument("--model_name_or_path", required=True)
    parser.add_argument("--adapter_path", default=None, help="Student LoRA adapter to continue training.")
    parser.add_argument("--teacher_adapter_path", default=None, help="Frozen teacher adapter. Defaults to adapter_path.")
    parser.add_argument("--train_file", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--action_space", default="configs/action_space_opendota_v2.yaml")
    parser.add_argument("--max_train_samples", type=int, default=512)
    parser.add_argument("--max_prompt_length", type=int, default=4096)
    parser.add_argument("--max_teacher_prompt_length", type=int, default=6144)
    parser.add_argument("--max_new_tokens", type=int, default=160)
    parser.add_argument("--num_generations", type=int, default=1)
    parser.add_argument("--per_device_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--max_steps", type=int, default=40)
    parser.add_argument("--learning_rate", type=float, default=2e-6)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--clip_epsilon", type=float, default=0.2)
    parser.add_argument("--advantage_clip", type=float, default=3.0)
    parser.add_argument(
        "--advantage_mode",
        choices=["teacher_student", "teacher_delta"],
        default="teacher_student",
        help=(
            "teacher_student uses log p_teacher_hindsight - log p_old_student; "
            "teacher_delta uses log p_teacher_hindsight - log p_teacher_plain."
        ),
    )
    parser.add_argument("--loss_span", choices=["all", "answer"], default="all")
    parser.add_argument("--answer_mask_fallback", choices=["none", "all"], default="none")
    parser.add_argument("--normalize_advantages", action="store_true")
    parser.add_argument("--save_steps", type=int, default=20)
    parser.add_argument("--logging_steps", type=int, default=1)
    parser.add_argument("--seed", type=int, default=46)
    parser.add_argument("--student_device", default="cuda:0")
    parser.add_argument("--teacher_device", default="cuda:1")
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--target_modules", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--keep_dropout", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ.setdefault("WANDB_DISABLED", "true")
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logs_path = out_dir / "token_opd_rollout_logs.jsonl"

    action_names = load_action_names(args.action_space)
    rows = maybe_limit(read_jsonl(args.train_file), args.max_train_samples, args.seed)
    dataset = RowDataset(rows)
    dataloader = DataLoader(dataset, batch_size=args.per_device_batch_size, shuffle=True, collate_fn=collate_rows)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=True, use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    pad_token_id = int(tokenizer.pad_token_id)

    dtype = torch.bfloat16 if args.bf16 else (torch.float16 if args.fp16 else torch.float32)
    teacher_adapter_path = args.teacher_adapter_path if args.teacher_adapter_path is not None else args.adapter_path

    student = load_causal_lm(args.model_name_or_path, args.adapter_path, args.student_device, dtype, True, args)
    teacher = load_causal_lm(args.model_name_or_path, teacher_adapter_path, args.teacher_device, dtype, False, args)
    if not args.keep_dropout:
        disable_dropout(student)
        disable_dropout(teacher)

    if args.gradient_checkpointing:
        student.config.use_cache = False
        student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(student, "enable_input_require_grads"):
            student.enable_input_require_grads()
    student.train()

    trainable_params = [p for p in student.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.learning_rate)
    warmup_steps = max(1, int(args.max_steps * args.warmup_ratio))
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=args.max_steps)
    optimizer.zero_grad(set_to_none=True)

    step = 0
    micro_step = 0
    running: list[dict[str, float]] = []
    pending_logs: list[dict[str, Any]] = []

    while step < args.max_steps:
        for batch_rows in dataloader:
            if step >= args.max_steps:
                break

            batch_rollouts: list[dict[str, Any]] = []
            student_device = module_device(student)
            student.eval()
            for row in batch_rows:
                prompt_text = build_chat_prompt(row, tokenizer)
                prompt_ids = encode_prompt(tokenizer, prompt_text, args.max_prompt_length, student_device)
                prompt_len = int(prompt_ids.numel())
                prompt_inputs = {"input_ids": prompt_ids.unsqueeze(0), "attention_mask": torch.ones(1, prompt_len, dtype=torch.long, device=student_device)}

                with torch.no_grad():
                    generated = student.generate(
                        **prompt_inputs,
                        max_new_tokens=args.max_new_tokens,
                        do_sample=True,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        num_return_sequences=args.num_generations,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )

                target_actions = target_actions_from_row(row, action_names)
                row_logs = []
                for output_ids in generated:
                    output_ids = output_ids.detach()
                    response_ids = output_ids[prompt_len:].detach()
                    response_len = int(response_ids.numel())
                    if response_len <= 0:
                        continue

                    text = tokenizer.decode(response_ids, skip_special_tokens=True).strip()
                    hint, metrics = build_hindsight_hint(row, action_names, text)

                    ids, attention_mask = pad_token_sequences([output_ids], pad_token_id, student_device)
                    with torch.no_grad():
                        old_logps, _, old_lengths = response_token_logprobs(student, ids, attention_mask, [prompt_len])
                    if not old_lengths or old_lengths[0] != response_len:
                        continue
                    old_response_logps = old_logps[0, :response_len].detach().float()
                    teacher_response_logps = teacher_logprobs_for_response(
                        teacher,
                        tokenizer,
                        row,
                        hint,
                        response_ids,
                        args.max_teacher_prompt_length,
                        pad_token_id,
                    ).to(student_device)
                    teacher_plain_logps = None
                    if args.advantage_mode == "teacher_delta":
                        teacher_plain_logps = teacher_logprobs_for_response(
                            teacher,
                            tokenizer,
                            row,
                            None,
                            response_ids,
                            args.max_teacher_prompt_length,
                            pad_token_id,
                        ).to(student_device)

                    if args.advantage_mode == "teacher_delta":
                        if teacher_plain_logps is None:
                            raise RuntimeError("teacher_delta advantage requires teacher_plain_logps")
                        advantage = teacher_response_logps - teacher_plain_logps
                    else:
                        advantage = teacher_response_logps - old_response_logps
                    if args.advantage_clip > 0:
                        advantage = advantage.clamp(min=-args.advantage_clip, max=args.advantage_clip)
                    if args.normalize_advantages and advantage.numel() > 1:
                        std = advantage.std(unbiased=False)
                        if float(std.item()) > 1e-6:
                            advantage = (advantage - advantage.mean()) / (std + 1e-6)
                    loss_mask = response_loss_mask(
                        tokenizer,
                        text,
                        response_len,
                        args.loss_span,
                        args.answer_mask_fallback,
                        student_device,
                    )

                    batch_rollouts.append(
                        {
                            "row": row,
                            "prompt_len": prompt_len,
                            "output_ids": output_ids.to(student_device),
                            "response_len": response_len,
                            "old_logps": old_response_logps,
                            "teacher_logps": teacher_response_logps.detach().float(),
                            "teacher_plain_logps": teacher_plain_logps.detach().float() if teacher_plain_logps is not None else None,
                            "advantages": advantage.detach().float(),
                            "loss_mask": loss_mask.detach().float(),
                            "text": text,
                            "hint": hint,
                            "metrics": metrics,
                            "target_actions": target_actions,
                        }
                    )
                    row_logs.append(
                        {
                            "prediction": text[:500],
                            "pred_actions": metrics["pred_actions"],
                            "primary_correct": metrics["primary_correct"],
                            "valid_format": metrics["valid_format"],
                            "set_f1": round(float(metrics["set_f1"]), 6),
                            "adv_mean": round(float(advantage.mean().item()), 6),
                            "adv_pos_frac": round(float((advantage > 0).float().mean().item()), 6),
                            "teacher_lp_mean": round(float(teacher_response_logps.mean().item()), 6),
                            "teacher_plain_lp_mean": (
                                round(float(teacher_plain_logps.mean().item()), 6) if teacher_plain_logps is not None else None
                            ),
                            "teacher_delta_lp_mean": (
                                round(float((teacher_response_logps - teacher_plain_logps).mean().item()), 6)
                                if teacher_plain_logps is not None
                                else None
                            ),
                            "old_lp_mean": round(float(old_response_logps.mean().item()), 6),
                            "loss_token_count": int(loss_mask.sum().item()),
                            "loss_token_frac": round(safe_div(float(loss_mask.sum().item()), response_len), 6),
                            "hint": hint[:1200],
                        }
                    )

                pending_logs.append(
                    {
                        "step": step,
                        "sample_id": row.get("sample_id"),
                        "match_id": row.get("match_id"),
                        "t": row.get("t"),
                        "target_actions": target_actions,
                        "rollouts": row_logs,
                    }
                )

            student.train()
            if not batch_rollouts:
                continue

            full_ids, attention_mask = pad_token_sequences(
                [item["output_ids"].detach() for item in batch_rollouts],
                pad_token_id,
                student_device,
            )
            prompt_lens = [int(item["prompt_len"]) for item in batch_rollouts]
            current_logps, response_mask, _ = response_token_logprobs(student, full_ids, attention_mask, prompt_lens)
            old_logps, old_mask = pad_float_sequences([item["old_logps"] for item in batch_rollouts], student_device)
            teacher_logps, teacher_mask = pad_float_sequences([item["teacher_logps"] for item in batch_rollouts], student_device)
            advantages, adv_mask = pad_float_sequences([item["advantages"] for item in batch_rollouts], student_device)
            loss_span_mask, span_mask = pad_float_sequences([item["loss_mask"] for item in batch_rollouts], student_device)
            valid_mask = response_mask.float() * old_mask * teacher_mask * adv_mask * span_mask * loss_span_mask
            teacher_plain_logps = None
            if args.advantage_mode == "teacher_delta":
                teacher_plain_items = [item["teacher_plain_logps"] for item in batch_rollouts]
                if any(item is None for item in teacher_plain_items):
                    raise RuntimeError("teacher_delta batch has missing teacher_plain_logps")
                teacher_plain_logps, teacher_plain_mask = pad_float_sequences(teacher_plain_items, student_device)
                valid_mask = valid_mask * teacher_plain_mask

            log_ratio = (current_logps.float() - old_logps).clamp(min=-20.0, max=20.0)
            ratio = torch.exp(log_ratio)
            clipped_ratio = ratio.clamp(min=1.0 - args.clip_epsilon, max=1.0 + args.clip_epsilon)
            pg_unclipped = ratio * advantages
            pg_clipped = clipped_ratio * advantages
            pg_objective = torch.where(advantages >= 0, torch.minimum(pg_unclipped, pg_clipped), torch.maximum(pg_unclipped, pg_clipped))
            token_loss = -pg_objective * valid_mask
            denom = valid_mask.sum().clamp_min(1.0)
            loss = token_loss.sum() / denom
            (loss / args.gradient_accumulation_steps).backward()

            micro_step += 1
            with torch.no_grad():
                token_count = float(valid_mask.sum().item())
                metrics_list = [item["metrics"] for item in batch_rollouts]
                adv_values = advantages[valid_mask.bool()]
                teacher_values = teacher_logps[valid_mask.bool()]
                old_values = old_logps[valid_mask.bool()]
                if teacher_plain_logps is not None:
                    teacher_plain_values = teacher_plain_logps[valid_mask.bool()]
                    teacher_delta_values = teacher_values - teacher_plain_values
                else:
                    teacher_plain_values = torch.empty(0, device=student_device)
                    teacher_delta_values = torch.empty(0, device=student_device)
                clipped = ((ratio < 1.0 - args.clip_epsilon) | (ratio > 1.0 + args.clip_epsilon)).float() * valid_mask
                running.append(
                    {
                        "loss": float(loss.detach().cpu()),
                        "token_count": token_count,
                        "adv_mean": float(adv_values.mean().item()) if adv_values.numel() else 0.0,
                        "adv_abs_mean": float(adv_values.abs().mean().item()) if adv_values.numel() else 0.0,
                        "adv_pos_frac": float((adv_values > 0).float().mean().item()) if adv_values.numel() else 0.0,
                        "teacher_lp_mean": float(teacher_values.mean().item()) if teacher_values.numel() else 0.0,
                        "teacher_plain_lp_mean": (
                            float(teacher_plain_values.mean().item()) if teacher_plain_values.numel() else 0.0
                        ),
                        "teacher_delta_lp_mean": (
                            float(teacher_delta_values.mean().item()) if teacher_delta_values.numel() else 0.0
                        ),
                        "old_lp_mean": float(old_values.mean().item()) if old_values.numel() else 0.0,
                        "pg_clipfrac": safe_div(float(clipped.sum().item()), token_count),
                        "primary_acc": safe_div(sum(int(m["primary_correct"]) for m in metrics_list), len(metrics_list)),
                        "valid_format": safe_div(sum(int(m["valid_format"]) for m in metrics_list), len(metrics_list)),
                        "set_f1": safe_div(sum(float(m["set_f1"]) for m in metrics_list), len(metrics_list)),
                    }
                )

            if micro_step % args.gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1

                if step % args.logging_steps == 0:
                    window = running[-max(1, min(len(running), args.logging_steps * args.gradient_accumulation_steps)) :]
                    metrics = {
                        "step": step,
                        "loss": round(sum(x["loss"] for x in window) / len(window), 6),
                        "tokens": round(sum(x["token_count"] for x in window) / len(window), 2),
                        "adv_mean": round(sum(x["adv_mean"] for x in window) / len(window), 6),
                        "adv_abs_mean": round(sum(x["adv_abs_mean"] for x in window) / len(window), 6),
                        "adv_pos_frac": round(sum(x["adv_pos_frac"] for x in window) / len(window), 6),
                        "teacher_lp_mean": round(sum(x["teacher_lp_mean"] for x in window) / len(window), 6),
                        "teacher_plain_lp_mean": round(sum(x["teacher_plain_lp_mean"] for x in window) / len(window), 6),
                        "teacher_delta_lp_mean": round(sum(x["teacher_delta_lp_mean"] for x in window) / len(window), 6),
                        "old_lp_mean": round(sum(x["old_lp_mean"] for x in window) / len(window), 6),
                        "pg_clipfrac": round(sum(x["pg_clipfrac"] for x in window) / len(window), 6),
                        "rollout_primary_acc": round(sum(x["primary_acc"] for x in window) / len(window), 6),
                        "rollout_valid_format": round(sum(x["valid_format"] for x in window) / len(window), 6),
                        "rollout_set_f1": round(sum(x["set_f1"] for x in window) / len(window), 6),
                        "lr": scheduler.get_last_lr()[0],
                    }
                    print(json.dumps(metrics, ensure_ascii=False), flush=True)
                    save_jsonl(logs_path, pending_logs[-200:])

                if step % args.save_steps == 0:
                    ckpt = out_dir / f"checkpoint-{step}"
                    student.save_pretrained(ckpt)
                    tokenizer.save_pretrained(ckpt)

                if step >= args.max_steps:
                    break

    student.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    (out_dir / "train_args.txt").write_text(json.dumps(vars(args), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    save_jsonl(logs_path, pending_logs[-500:])


if __name__ == "__main__":
    main()
