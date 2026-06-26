# Qwen2.5-14B-Instruct Efficient Training Plan

Model:

```text
/j02054/workspace/yangyi/ckpts/Qwen2.5-14B-Instruct
```

## Machine Summary

```text
GPU: 8 x NVIDIA A800-SXM4-80GB, all idle
CPU: 128 logical cores, Intel Xeon Platinum 8358
RAM: 1.0 TiB total, about 905 GiB available
Disk: /j02054 has about 854 TiB available
Model size on disk: 28 GiB
Frameworks: torch 2.5.1+cu124, transformers 4.52.4, trl 0.9.6, peft 0.15.2, bitsandbytes 0.45.2
```

## Dataset Length

Measured with the Qwen chat template on `sft_train_positive.jsonl`:

```text
train samples: 12,730
avg tokens: 1,589.8
p50 tokens: 1,606
p90 tokens: 1,762
p99 tokens: 1,862
max tokens: 1,951
```

Therefore, use:

```text
max_seq_length = 2048
```

This fully covers the dataset and is much faster than the earlier conservative 8192 setting.

## Recommended Strategy

Use bf16 LoRA first. With 8 x 80GB A800, full bf16 LoRA is more stable and faster than 4-bit QLoRA for this 14B model and short 2k sequences.

Main recommendation:

```text
precision: bf16
method: LoRA, not full fine-tuning
sequence length: 2048
global batch: 32
epochs: 1 first, then decide whether to run a second epoch from eval
LoRA rank: 16
LoRA alpha: 32
LoRA dropout: 0.05
target modules: q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj
```

Expected steps:

```text
global batch 32 -> ceil(12730 / 32) = 398 optimizer steps per epoch
```

## Stage 0: Parser Sanity

Already passed, but can be rerun:

```bash
cd /j02054/workspace/yangyi/TiG_new

python training/evaluate_actions.py \
  --predictions data_tig/opendota_pro_200_tig_v3_filtered/sft_test_positive.jsonl \
  --action_space configs/action_space_opendota_v2.yaml \
  --output outputs/eval/target_sanity_metrics.json \
  --confusion_csv outputs/eval/target_sanity_confusion.csv
```

Expected:

```text
valid_format_rate = 1.0
primary_action_accuracy = 1.0
action_set_exact_match = 1.0
```

## Stage 1: Single-GPU Smoke Test

Use one A800. This only verifies that model loading, tokenization, LoRA injection, and loss computation work.

```bash
cd /j02054/workspace/yangyi/TiG_new

CUDA_VISIBLE_DEVICES=0 python training/train_sft_lora.py \
  --model_name_or_path /j02054/workspace/yangyi/ckpts/Qwen2.5-14B-Instruct \
  --train_file data_tig/opendota_pro_200_tig_v3_filtered/sft_train_positive.jsonl \
  --eval_file data_tig/opendota_pro_200_tig_v3_filtered/sft_test_positive.jsonl \
  --output_dir outputs/sft/qwen25_14b_tig_v3_lora_smoke \
  --max_train_samples 64 \
  --max_eval_samples 64 \
  --max_seq_length 2048 \
  --max_steps 5 \
  --per_device_train_batch_size 2 \
  --gradient_accumulation_steps 4 \
  --learning_rate 2e-4 \
  --eval_steps 5 \
  --save_steps 5 \
  --bf16 \
  --gradient_checkpointing
```

## Stage 2: 8-GPU LoRA Baseline

Recommended first real run:

```bash
cd /j02054/workspace/yangyi/TiG_new

torchrun --standalone --nproc_per_node=8 training/train_sft_lora.py \
  --model_name_or_path /j02054/workspace/yangyi/ckpts/Qwen2.5-14B-Instruct \
  --train_file data_tig/opendota_pro_200_tig_v3_filtered/sft_train_positive.jsonl \
  --eval_file data_tig/opendota_pro_200_tig_v3_filtered/sft_test_positive.jsonl \
  --output_dir outputs/sft/qwen25_14b_tig_v3_lora \
  --max_seq_length 2048 \
  --num_train_epochs 1 \
  --per_device_train_batch_size 2 \
  --gradient_accumulation_steps 2 \
  --learning_rate 2e-4 \
  --warmup_ratio 0.03 \
  --eval_steps 100 \
  --save_steps 100 \
  --save_total_limit 3 \
  --logging_steps 10 \
  --bf16 \
  --gradient_checkpointing
```

Effective batch:

```text
8 GPUs * 2 samples/GPU * grad_accum 2 = 32
```

## Stage 3: Generate and Evaluate

Start with 500 eval examples:

```bash
cd /j02054/workspace/yangyi/TiG_new

CUDA_VISIBLE_DEVICES=0 python training/generate_predictions.py \
  --model_name_or_path /j02054/workspace/yangyi/ckpts/Qwen2.5-14B-Instruct \
  --adapter_path outputs/sft/qwen25_14b_tig_v3_lora \
  --input_file data_tig/opendota_pro_200_tig_v3_filtered/sft_test_positive.jsonl \
  --output_file outputs/eval/qwen25_14b_tig_v3_lora_pred_500.jsonl \
  --max_samples 500 \
  --max_new_tokens 512 \
  --bf16

python training/evaluate_actions.py \
  --predictions outputs/eval/qwen25_14b_tig_v3_lora_pred_500.jsonl \
  --action_space configs/action_space_opendota_v2.yaml \
  --output outputs/eval/qwen25_14b_tig_v3_lora_metrics_500.json \
  --confusion_csv outputs/eval/qwen25_14b_tig_v3_lora_confusion_500.csv
```

If the 500-sample result is useful, run the full 3,080-sample eval by removing `--max_samples 500`.

## Optional QLoRA Fallback

Use this only if bf16 LoRA hits memory issues or if GPUs are partially occupied:

```bash
torchrun --standalone --nproc_per_node=8 training/train_sft_lora.py \
  --model_name_or_path /j02054/workspace/yangyi/ckpts/Qwen2.5-14B-Instruct \
  --train_file data_tig/opendota_pro_200_tig_v3_filtered/sft_train_positive.jsonl \
  --eval_file data_tig/opendota_pro_200_tig_v3_filtered/sft_test_positive.jsonl \
  --output_dir outputs/sft/qwen25_14b_tig_v3_qlora \
  --max_seq_length 2048 \
  --num_train_epochs 1 \
  --per_device_train_batch_size 2 \
  --gradient_accumulation_steps 2 \
  --learning_rate 2e-4 \
  --bf16 \
  --load_in_4bit \
  --gradient_checkpointing
```

## When To Run A Second Epoch

Run a second epoch only if:

```text
valid_format_rate is high, but primary_action_accuracy is still improving
per-action errors are not concentrated in noisy weak-label classes
eval loss has not clearly flattened
```

If the model over-predicts frequent labels such as Team Fight, Vision, or Pickoff, prefer label/data balancing before more epochs.
