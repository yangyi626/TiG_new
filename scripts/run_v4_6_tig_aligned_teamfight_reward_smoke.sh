#!/usr/bin/env bash
set -euo pipefail

cd /j02054/workspace/yangyi/TiG_new

MODEL_PATH=${MODEL_PATH:-/j02054/workspace/yangyi/ckpts/Qwen2.5-14B-Instruct}
DATA_DIR=${DATA_DIR:-data_tig/opendota_pro_200_tig_v4_6_tig_aligned}
TRAIN_FILE=${TRAIN_FILE:-${DATA_DIR}/sft_train_balanced.jsonl}
TEST_FILE=${TEST_FILE:-${DATA_DIR}/sft_test_positive.jsonl}
START_ADAPTER=${START_ADAPTER:-outputs/grpo/qwen25_14b_tig_v4_6_tig_aligned_sft_grpo_600}
OUT_DIR=${OUT_DIR:-outputs/grpo/qwen25_14b_tig_v4_6_tig_aligned_sft_grpo_600_teamfight_120}
EVAL_DIR=${EVAL_DIR:-outputs/eval/v4_6_tig_aligned/sft_grpo_600_teamfight_120}
LOG_DIR=${LOG_DIR:-outputs/logs}
RUN_NAME=${RUN_NAME:-v4_6_tig_aligned_sft_grpo_600_teamfight_120}

mkdir -p "${OUT_DIR}" "${EVAL_DIR}" "${LOG_DIR}"

echo "[1/2] train Team-Fight-shaped GRPO smoke"
CUDA_VISIBLE_DEVICES="${TRAIN_GPU:-0}" \
MODEL_PATH="${MODEL_PATH}" \
ADAPTER_PATH="${START_ADAPTER}" \
TRAIN_FILE="${TRAIN_FILE}" \
OUT_DIR="${OUT_DIR}" \
LOG_DIR="${LOG_DIR}" \
RUN_NAME="${RUN_NAME}" \
MAX_STEPS="${MAX_STEPS:-120}" \
SAVE_STEPS="${SAVE_STEPS:-60}" \
MAX_TRAIN_SAMPLES="${MAX_TRAIN_SAMPLES:-7200}" \
REWARD_MODE="mixed_teamfight_recall" \
  bash scripts/run_v4_6_tig_aligned_grpo.sh

echo "[2/2] evaluate Team-Fight-shaped smoke"
MODEL_PATH="${MODEL_PATH}" \
ADAPTER_PATH="${OUT_DIR}" \
TEST_FILE="${TEST_FILE}" \
OUT_DIR="${EVAL_DIR}" \
LOG_DIR="${LOG_DIR}" \
RUN_NAME="${RUN_NAME}" \
NUM_SHARDS="${NUM_SHARDS:-8}" \
GPU_LIST="${GPU_LIST:-0,1,2,3,4,5,6,7}" \
MAX_NEW_TOKENS="${EVAL_MAX_NEW_TOKENS:-192}" \
  bash scripts/eval_v4_6_tig_aligned_adapter.sh
