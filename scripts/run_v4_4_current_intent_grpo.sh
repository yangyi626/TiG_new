#!/usr/bin/env bash
set -euo pipefail

cd /j02054/workspace/yangyi/TiG_new

MODEL_PATH=${MODEL_PATH:-/j02054/workspace/yangyi/ckpts/Qwen2.5-14B-Instruct}
ADAPTER_PATH=${ADAPTER_PATH:-outputs/sft/qwen25_14b_tig_v4_4_current_intent_lora}
TRAIN_FILE=${TRAIN_FILE:-data_tig/opendota_pro_200_tig_v4_4_current_intent/sft_train_balanced.jsonl}
OUT_DIR=${OUT_DIR:-outputs/grpo/qwen25_14b_tig_v4_4_current_intent_lora_grpo}
LOG_DIR=${LOG_DIR:-outputs/logs}

mkdir -p "${OUT_DIR}" "${LOG_DIR}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" python training/train_grpo_lora.py \
  --model_name_or_path "${MODEL_PATH}" \
  --adapter_path "${ADAPTER_PATH}" \
  --train_file "${TRAIN_FILE}" \
  --output_dir "${OUT_DIR}" \
  --action_space configs/action_space_opendota_v2.yaml \
  --max_train_samples "${MAX_TRAIN_SAMPLES:-1024}" \
  --max_prompt_length "${MAX_PROMPT_LENGTH:-4096}" \
  --max_new_tokens "${MAX_NEW_TOKENS:-160}" \
  --num_generations "${NUM_GENERATIONS:-4}" \
  --per_device_batch_size "${PER_DEVICE_BATCH_SIZE:-1}" \
  --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS:-4}" \
  --max_steps "${MAX_STEPS:-80}" \
  --learning_rate "${LEARNING_RATE:-5e-6}" \
  --warmup_ratio "${WARMUP_RATIO:-0.05}" \
  --temperature "${TEMPERATURE:-0.9}" \
  --top_p "${TOP_P:-0.95}" \
  --save_steps "${SAVE_STEPS:-20}" \
  --logging_steps "${LOGGING_STEPS:-1}" \
  --bf16 \
  --gradient_checkpointing \
  > "${LOG_DIR}/qwen25_14b_tig_v4_4_current_intent_lora_grpo_train.log" 2>&1
