from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

from action_utils import prompt_from_row, read_jsonl, target_text_from_row


def rows_to_dataset(rows: list[dict[str, Any]], tokenizer: Any) -> Dataset:
    texts = []
    sample_ids = []
    for row in rows:
        messages = [
            {"role": "user", "content": prompt_from_row(row)},
            {"role": "assistant", "content": target_text_from_row(row)},
        ]
        if getattr(tokenizer, "chat_template", None):
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        else:
            text = f"User:\n{messages[0]['content']}\n\nAssistant:\n{messages[1]['content']}"
        texts.append(text)
        sample_ids.append(row.get("sample_id", ""))
    return Dataset.from_dict({"text": texts, "sample_id": sample_ids})


def maybe_limit(rows: list[dict[str, Any]], limit: int | None) -> list[dict[str, Any]]:
    if limit is None or limit <= 0:
        return rows
    return rows[:limit]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LoRA SFT training for TiG-style Dota action prediction.")
    parser.add_argument("--model_name_or_path", required=True)
    parser.add_argument("--train_file", default="data_tig/opendota_pro_200_tig_v3_filtered/sft_train_positive.jsonl")
    parser.add_argument("--eval_file", default="data_tig/opendota_pro_200_tig_v3_filtered/sft_test_positive.jsonl")
    parser.add_argument("--output_dir", default="outputs/sft/opendota_v3_lora")
    parser.add_argument("--max_seq_length", type=int, default=8192)
    parser.add_argument("--num_train_epochs", type=float, default=1.0)
    parser.add_argument("--max_steps", type=int, default=-1)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--eval_steps", type=int, default=100)
    parser.add_argument("--save_steps", type=int, default=100)
    parser.add_argument("--save_total_limit", type=int, default=2)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--target_modules", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
    parser.add_argument("--load_in_4bit", action="store_true")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_eval_samples", type=int, default=512)
    parser.add_argument("--report_to", default="none")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ.setdefault("WANDB_DISABLED", "true")
    local_rank = int(os.environ.get("LOCAL_RANK", "-1"))
    is_distributed = local_rank >= 0
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=True, use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    quantization_config = None
    if args.load_in_4bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if args.bf16 else torch.float16,
            bnb_4bit_use_double_quant=True,
        )

    if is_distributed and not args.load_in_4bit:
        torch.cuda.set_device(local_rank)
    device_map = {"": local_rank} if is_distributed and args.load_in_4bit else ("auto" if args.load_in_4bit else None)

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if args.bf16 else (torch.float16 if args.fp16 else "auto"),
        quantization_config=quantization_config,
        device_map=device_map,
    )
    if args.gradient_checkpointing:
        model.config.use_cache = False

    train_rows = maybe_limit(read_jsonl(args.train_file), args.max_train_samples)
    eval_rows = maybe_limit(read_jsonl(args.eval_file), args.max_eval_samples)
    train_dataset = rows_to_dataset(train_rows, tokenizer)
    eval_dataset = rows_to_dataset(eval_rows, tokenizer) if eval_rows else None

    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[item.strip() for item in args.target_modules.split(",") if item.strip()],
    )

    sft_args = SFTConfig(
        output_dir=args.output_dir,
        overwrite_output_dir=True,
        do_train=True,
        do_eval=eval_dataset is not None,
        eval_strategy="steps" if eval_dataset is not None else "no",
        eval_steps=args.eval_steps,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        logging_steps=args.logging_steps,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        num_train_epochs=args.num_train_epochs,
        max_steps=args.max_steps,
        warmup_ratio=args.warmup_ratio,
        bf16=args.bf16,
        fp16=args.fp16,
        gradient_checkpointing=args.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False} if args.gradient_checkpointing else None,
        max_seq_length=args.max_seq_length,
        dataset_text_field="text",
        packing=False,
        report_to=[] if args.report_to == "none" else args.report_to.split(","),
        seed=args.seed,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        peft_config=peft_config,
    )
    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    Path(args.output_dir, "train_args.txt").write_text(str(vars(args)) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
