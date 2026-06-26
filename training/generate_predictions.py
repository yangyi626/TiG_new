from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from action_utils import prompt_from_row, read_jsonl, write_jsonl


def maybe_limit(rows: list[dict[str, Any]], limit: int | None) -> list[dict[str, Any]]:
    if limit is None or limit <= 0:
        return rows
    return rows[:limit]


def maybe_shard(rows: list[dict[str, Any]], num_shards: int, shard_id: int) -> list[dict[str, Any]]:
    if num_shards <= 1:
        return rows
    if shard_id < 0 or shard_id >= num_shards:
        raise ValueError(f"shard_id must be in [0, {num_shards}), got {shard_id}")
    return [row for idx, row in enumerate(rows) if idx % num_shards == shard_id]


def build_chat_prompt(row: dict[str, Any], tokenizer: Any) -> str:
    prompt = prompt_from_row(row)
    messages = [{"role": "user", "content": prompt}]
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return f"User:\n{prompt}\n\nAssistant:\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate predictions for TiG-style action evaluation.")
    parser.add_argument("--model_name_or_path", required=True)
    parser.add_argument("--adapter_path", default=None, help="Optional LoRA adapter path.")
    parser.add_argument("--input_file", default="data_tig/opendota_pro_200_tig_v3_filtered/sft_test_positive.jsonl")
    parser.add_argument("--output_file", default="outputs/eval/predictions.jsonl")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_id", type=int, default=0)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--load_in_4bit", action="store_true")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--trust_remote_code", action="store_true", default=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=args.trust_remote_code, use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    quantization_config = None
    if args.load_in_4bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if args.bf16 else torch.float16,
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        trust_remote_code=args.trust_remote_code,
        torch_dtype=torch.bfloat16 if args.bf16 else (torch.float16 if args.fp16 else "auto"),
        quantization_config=quantization_config,
        device_map="auto",
    )
    if args.adapter_path:
        model = PeftModel.from_pretrained(model, args.adapter_path)
    model.eval()

    rows = maybe_shard(maybe_limit(read_jsonl(args.input_file), args.max_samples), args.num_shards, args.shard_id)
    out_rows = []
    do_sample = args.temperature > 0
    batch_size = max(1, args.batch_size)
    for start in range(0, len(rows), batch_size):
        batch_rows = rows[start : start + batch_size]
        texts = [build_chat_prompt(row, tokenizer) for row in batch_rows]
        inputs = tokenizer(texts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            generated = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=do_sample,
                temperature=args.temperature if do_sample else None,
                top_p=args.top_p if do_sample else None,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        prompt_len = inputs["input_ids"].shape[-1]
        for row, output_ids in zip(batch_rows, generated, strict=True):
            new_tokens = output_ids[prompt_len:]
            prediction = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            out_rows.append(
                {
                    "sample_id": row.get("sample_id"),
                    "match_id": row.get("match_id"),
                    "t": row.get("t"),
                    "team": row.get("team"),
                    "primary_action": row.get("primary_action"),
                    "secondary_actions": row.get("secondary_actions", []),
                    "gt_actions": row.get("gt_actions", [row.get("primary_action")] + row.get("secondary_actions", [])),
                    "generated_text": prediction,
                }
            )

        if len(out_rows) % 10 == 0 or start + batch_size >= len(rows):
            print(
                json.dumps(
                    {
                        "generated": len(out_rows),
                        "total": len(rows),
                        "shard_id": args.shard_id,
                        "num_shards": args.num_shards,
                        "output_file": args.output_file,
                    },
                    ensure_ascii=False,
                )
            )
            write_jsonl(args.output_file, out_rows)

    write_jsonl(args.output_file, out_rows)
    print(f"wrote {len(out_rows)} predictions to {Path(args.output_file)}")


if __name__ == "__main__":
    main()
