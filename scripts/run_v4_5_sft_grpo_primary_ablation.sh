#!/usr/bin/env bash
set -euo pipefail

cd /j02054/workspace/yangyi/TiG_new

MODEL_PATH=${MODEL_PATH:-/j02054/workspace/yangyi/ckpts/Qwen2.5-14B-Instruct}
DATA_DIR=${DATA_DIR:-data_tig/opendota_pro_200_tig_v4_5_decision_features}
TRAIN_FILE=${TRAIN_FILE:-${DATA_DIR}/sft_train_balanced.jsonl}
TEST_FILE=${TEST_FILE:-${DATA_DIR}/sft_test_positive.jsonl}
SFT_DIR=${SFT_DIR:-outputs/sft/qwen25_14b_tig_v4_5_decision_features_tig_five_sft}
OUT_DIR=${OUT_DIR:-outputs/grpo/qwen25_14b_tig_v4_5_decision_features_sft_grpo_primary_120}
EVAL_DIR=${EVAL_DIR:-outputs/eval/v4_5_decision_features_tig_five/sft_grpo_primary_120}
LOG_DIR=${LOG_DIR:-outputs/logs}
RUN_NAME=${RUN_NAME:-v4_5_sft_grpo_primary_120}
TRAIN_GPU=${TRAIN_GPU:-3}
EVAL_GPU_LIST=${EVAL_GPU_LIST:-3,4,5,6,7}

mkdir -p "${OUT_DIR}" "${EVAL_DIR}" "${LOG_DIR}"

echo "[1/3] train SFT + GRPO primary-only"
CUDA_VISIBLE_DEVICES="${TRAIN_GPU}" \
MODEL_PATH="${MODEL_PATH}" \
ADAPTER_PATH="${SFT_DIR}" \
TRAIN_FILE="${TRAIN_FILE}" \
OUT_DIR="${OUT_DIR}" \
LOG_DIR="${LOG_DIR}" \
RUN_NAME="${RUN_NAME}" \
MAX_STEPS="${MAX_STEPS:-120}" \
SAVE_STEPS="${SAVE_STEPS:-60}" \
MAX_TRAIN_SAMPLES="${MAX_TRAIN_SAMPLES:-7200}" \
LEARNING_RATE="${LEARNING_RATE:-2e-6}" \
REWARD_MODE=primary \
  bash scripts/run_v4_5_decision_features_grpo.sh

echo "[2/3] eval primary-only GRPO"
MODEL_PATH="${MODEL_PATH}" \
ADAPTER_PATH="${OUT_DIR}" \
INPUT_FILE="${TEST_FILE}" \
OUT_DIR="${EVAL_DIR}" \
LOG_DIR="${LOG_DIR}" \
RUN_NAME="${RUN_NAME}_eval" \
NUM_SHARDS="${NUM_SHARDS:-5}" \
GPU_LIST="${EVAL_GPU_LIST}" \
MAX_NEW_TOKENS="${EVAL_MAX_NEW_TOKENS:-192}" \
  bash scripts/eval_v4_5_decision_features_adapter.sh

echo "[3/3] metrics"
jq '{num_rows,valid_format_rate,primary_action_accuracy,primary_macro_f1,action_set_exact_match,action_micro_f1,action_macro_f1}' \
  "${EVAL_DIR}/final_metrics.json"
