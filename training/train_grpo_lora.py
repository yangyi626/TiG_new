from __future__ import annotations

import argparse
import json
import math
import os
import random
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from action_utils import load_action_names, parse_answer_actions, prompt_from_row, read_jsonl, target_actions_from_row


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
    rng = random.Random(seed)
    selected = list(rows)
    rng.shuffle(selected)
    return selected[:limit]


def build_chat_prompt(row: dict[str, Any], tokenizer: Any) -> str:
    messages = [{"role": "user", "content": prompt_from_row(row)}]
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return f"User:\n{messages[0]['content']}\n\nAssistant:\n"


def action_reward(
    prediction: str,
    target_actions: list[str],
    action_names: list[str],
    reward_mode: str,
) -> dict[str, float | int | list[str]]:
    parsed = parse_answer_actions(prediction, action_names)
    pred_actions = parsed["actions"]
    pred_set = set(pred_actions)
    target_set = set(target_actions)

    primary = target_actions[0] if target_actions else ""
    pred_primary = pred_actions[0] if pred_actions else ""
    overlap = len(pred_set & target_set)
    precision = safe_div(overlap, len(pred_set))
    recall = safe_div(overlap, len(target_set))
    set_f1 = safe_div(2 * precision * recall, precision + recall)

    if reward_mode in {"mixed", "mixed_teamfight_recall"}:
        reward = 0.0
        reward += 1.0 if pred_primary == primary else 0.0
        reward += 0.6 * set_f1
        reward += 0.2 if parsed["valid_format"] else -0.3
        if len(pred_actions) > 2:
            reward -= 0.2
        if parsed["unknown_actions"]:
            reward -= 0.2
        if reward_mode == "mixed_teamfight_recall":
            objective_actions = {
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
            }
            if primary == "Team Fight" and pred_primary == "Team Fight":
                reward += 0.35
            elif primary == "Team Fight" and pred_primary in objective_actions:
                reward -= 0.15
            elif primary != "Team Fight" and pred_primary == "Team Fight":
                reward -= 0.20
    elif reward_mode == "primary":
        reward = 1.0 if parsed["valid_format"] and pred_primary == primary else 0.0
    elif reward_mode == "set_f1":
        reward = set_f1 if parsed["valid_format"] else 0.0
    else:
        raise ValueError(f"unknown reward_mode: {reward_mode}")

    return {
        "reward": float(reward),
        "primary_correct": int(pred_primary == primary),
        "set_f1": float(set_f1),
        "valid_format": int(parsed["valid_format"]),
        "pred_actions": pred_actions,
    }


def response_logprobs(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_lens: list[int],
) -> torch.Tensor:
    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs.logits[:, :-1, :]
    labels = input_ids[:, 1:]
    log_probs = F.log_softmax(logits, dim=-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)

    values: list[torch.Tensor] = []
    for idx, prompt_len in enumerate(prompt_lens):
        start = max(prompt_len - 1, 0)
        mask = attention_mask[idx, 1:].bool()
        response_mask = torch.zeros_like(mask)
        response_mask[start:] = mask[start:]
        token_log_probs = log_probs[idx][response_mask]
        if token_log_probs.numel() == 0:
            values.append(log_probs[idx].new_tensor(0.0))
        else:
            values.append(token_log_probs.mean())
    return torch.stack(values)


def encode_prompt(tokenizer: Any, text: str, max_prompt_length: int) -> dict[str, torch.Tensor]:
    return tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=max_prompt_length,
        add_special_tokens=False,
    )


def save_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Small TiG-style group policy optimization for LoRA adapters.")
    parser.add_argument("--model_name_or_path", required=True)
    parser.add_argument("--adapter_path", default=None, help="Optional LoRA adapter to continue training.")
    parser.add_argument("--train_file", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--action_space", default="configs/action_space_opendota_v2.yaml")
    parser.add_argument("--max_train_samples", type=int, default=1024)
    parser.add_argument("--max_prompt_length", type=int, default=4096)
    parser.add_argument("--max_new_tokens", type=int, default=160)
    parser.add_argument("--num_generations", type=int, default=4)
    parser.add_argument("--per_device_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--max_steps", type=int, default=80)
    parser.add_argument("--learning_rate", type=float, default=5e-6)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--reward_mode", choices=["mixed", "mixed_teamfight_recall", "primary", "set_f1"], default="mixed")
    parser.add_argument("--clip_advantage", type=float, default=3.0)
    parser.add_argument("--save_steps", type=int, default=20)
    parser.add_argument("--logging_steps", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--target_modules", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ.setdefault("WANDB_DISABLED", "true")
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logs_path = out_dir / "rollout_logs.jsonl"

    action_names = load_action_names(args.action_space)
    rows = maybe_limit(read_jsonl(args.train_file), args.max_train_samples, args.seed)
    dataset = RowDataset(rows)
    dataloader = DataLoader(dataset, batch_size=args.per_device_batch_size, shuffle=True, collate_fn=collate_rows)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=True, use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    dtype = torch.bfloat16 if args.bf16 else (torch.float16 if args.fp16 else torch.float32)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        trust_remote_code=True,
        torch_dtype=dtype,
        device_map="auto",
    )
    if args.adapter_path:
        model = PeftModel.from_pretrained(model, args.adapter_path, is_trainable=True)
    else:
        peft_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=[item.strip() for item in args.target_modules.split(",") if item.strip()],
        )
        model = get_peft_model(model, peft_config)
    if args.gradient_checkpointing:
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.learning_rate)
    warmup_steps = max(1, int(args.max_steps * args.warmup_ratio))
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=args.max_steps)

    step = 0
    micro_step = 0
    running: list[dict[str, float]] = []
    pending_logs: list[dict[str, Any]] = []

    while step < args.max_steps:
        for batch_rows in dataloader:
            if step >= args.max_steps:
                break

            batch_rollouts: list[dict[str, Any]] = []
            for row in batch_rows:
                prompt_text = build_chat_prompt(row, tokenizer)
                prompt_inputs = encode_prompt(tokenizer, prompt_text, args.max_prompt_length)
                prompt_inputs = {k: v.to(model.device) for k, v in prompt_inputs.items()}
                prompt_len = int(prompt_inputs["input_ids"].shape[-1])

                with torch.no_grad():
                    generated = model.generate(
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
                rewards: list[float] = []
                texts: list[str] = []
                reward_details: list[dict[str, Any]] = []
                for output_ids in generated:
                    text = tokenizer.decode(output_ids[prompt_len:], skip_special_tokens=True).strip()
                    details = action_reward(text, target_actions, action_names, args.reward_mode)
                    texts.append(text)
                    rewards.append(float(details["reward"]))
                    reward_details.append(details)

                mean_reward = sum(rewards) / len(rewards)
                variance = sum((r - mean_reward) ** 2 for r in rewards) / len(rewards)
                std_reward = math.sqrt(variance)
                advantages = [
                    0.0 if std_reward < 1e-6 else max(-args.clip_advantage, min(args.clip_advantage, (r - mean_reward) / std_reward))
                    for r in rewards
                ]

                batch_rollouts.extend(
                    {
                        "row": row,
                        "prompt_len": prompt_len,
                        "output_ids": output_ids,
                        "text": text,
                        "reward": reward,
                        "advantage": advantage,
                        "details": details,
                    }
                    for output_ids, text, reward, advantage, details in zip(
                        generated, texts, rewards, advantages, reward_details, strict=True
                    )
                )

                pending_logs.append(
                    {
                        "step": step,
                        "sample_id": row.get("sample_id"),
                        "match_id": row.get("match_id"),
                        "t": row.get("t"),
                        "target_actions": target_actions,
                        "rewards": rewards,
                        "mean_reward": mean_reward,
                        "std_reward": std_reward,
                        "best_prediction": texts[max(range(len(rewards)), key=lambda i: rewards[i])][:500],
                    }
                )

            if not batch_rollouts:
                continue

            ids = torch.nn.utils.rnn.pad_sequence(
                [item["output_ids"].detach().to(model.device) for item in batch_rollouts],
                batch_first=True,
                padding_value=tokenizer.pad_token_id,
            )
            attention_mask = (ids != tokenizer.pad_token_id).long()
            prompt_lens = [int(item["prompt_len"]) for item in batch_rollouts]
            advantages_tensor = torch.tensor([float(item["advantage"]) for item in batch_rollouts], device=model.device)

            logps = response_logprobs(model, ids, attention_mask, prompt_lens)
            loss = -(advantages_tensor.detach() * logps).mean()
            loss = loss / args.gradient_accumulation_steps
            loss.backward()

            micro_step += 1
            rewards_tensor = torch.tensor([float(item["reward"]) for item in batch_rollouts])
            running.append(
                {
                    "loss": float(loss.detach().cpu()) * args.gradient_accumulation_steps,
                    "reward_mean": float(rewards_tensor.mean().item()),
                    "reward_max": float(rewards_tensor.max().item()),
                    "primary_acc": float(sum(int(item["details"]["primary_correct"]) for item in batch_rollouts) / len(batch_rollouts)),
                    "valid_format": float(sum(int(item["details"]["valid_format"]) for item in batch_rollouts) / len(batch_rollouts)),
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
                        "reward_mean": round(sum(x["reward_mean"] for x in window) / len(window), 6),
                        "reward_max": round(sum(x["reward_max"] for x in window) / len(window), 6),
                        "primary_acc": round(sum(x["primary_acc"] for x in window) / len(window), 6),
                        "valid_format": round(sum(x["valid_format"] for x in window) / len(window), 6),
                        "lr": scheduler.get_last_lr()[0],
                    }
                    print(json.dumps(metrics, ensure_ascii=False), flush=True)
                    save_jsonl(logs_path, pending_logs[-200:])

                if step % args.save_steps == 0:
                    ckpt = out_dir / f"checkpoint-{step}"
                    model.save_pretrained(ckpt)
                    tokenizer.save_pretrained(ckpt)

                if step >= args.max_steps:
                    break

    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    (out_dir / "train_args.txt").write_text(json.dumps(vars(args), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    save_jsonl(logs_path, pending_logs[-500:])


if __name__ == "__main__":
    main()
