#!/usr/bin/env bash
set -euo pipefail

cd /j02054/workspace/yangyi/TiG_new

MODEL_PATH=${MODEL_PATH:-/j02054/workspace/yangyi/ckpts/Qwen2.5-14B-Instruct}
TRAIN_FILE=${TRAIN_FILE:-data_tig/opendota_pro_200_tig_v4_5_decision_features/sft_train_balanced.jsonl}
EVAL_FILE=${EVAL_FILE:-data_tig/opendota_pro_200_tig_v4_5_decision_features/sft_val_positive.jsonl}
OUT_DIR=${OUT_DIR:-outputs/sft/qwen25_14b_tig_v4_5_decision_features_lora}
LOG_DIR=${LOG_DIR:-outputs/logs}
RUN_NAME=${RUN_NAME:-qwen25_14b_tig_v4_5_decision_features_lora}

mkdir -p "${OUT_DIR}" "${LOG_DIR}"

PYTHONUNBUFFERED=1 torchrun --standalone --nproc_per_node="${NPROC_PER_NODE:-8}" training/train_sft_lora.py \
  --model_name_or_path "${MODEL_PATH}" \
  --train_file "${TRAIN_FILE}" \
  --eval_file "${EVAL_FILE}" \
  --output_dir "${OUT_DIR}" \
  --max_seq_length 4096 \
  --num_train_epochs 1 \
  --learning_rate 2e-4 \
  --per_device_train_batch_size 1 \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 4 \
  --logging_steps 10 \
  --eval_steps 100 \
  --save_steps 100 \
  --save_total_limit 2 \
  --warmup_ratio 0.03 \
  --lora_r 16 \
  --lora_alpha 32 \
  --lora_dropout 0.05 \
  --bf16 \
  --gradient_checkpointing \
  --max_eval_samples 512 \
  > "${LOG_DIR}/${RUN_NAME}_train.log" 2>&1
