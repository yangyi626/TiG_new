#!/usr/bin/env bash
set -euo pipefail

cd /j02054/workspace/yangyi/TiG_new

MODEL_PATH=${MODEL_PATH:-/j02054/workspace/yangyi/ckpts/Qwen2.5-14B-Instruct}
ADAPTER_PATH=${ADAPTER_PATH:-outputs/sft/qwen25_14b_tig_v4_6_tig_aligned_lora}
TEST_FILE=${TEST_FILE:-data_tig/opendota_pro_200_tig_v4_6_tig_aligned/sft_test_positive.jsonl}
OUT_DIR=${OUT_DIR:-outputs/eval/v4_6_tig_aligned/sft_qwen25_14b}
LOG_DIR=${LOG_DIR:-outputs/logs}
RUN_NAME=${RUN_NAME:-v4_6_tig_aligned_sft_qwen25_14b}
NUM_SHARDS=${NUM_SHARDS:-8}
GPU_LIST=${GPU_LIST:-0,1,2,3,4,5,6,7}

ADAPTER_PATH="${ADAPTER_PATH}" \
MODEL_PATH="${MODEL_PATH}" \
INPUT_FILE="${TEST_FILE}" \
OUT_DIR="${OUT_DIR}" \
LOG_DIR="${LOG_DIR}" \
RUN_NAME="${RUN_NAME}" \
NUM_SHARDS="${NUM_SHARDS}" \
GPU_LIST="${GPU_LIST}" \
bash scripts/eval_v4_5_decision_features_adapter.sh
