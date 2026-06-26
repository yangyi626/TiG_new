#!/usr/bin/env bash
set -euo pipefail

cd /j02054/workspace/yangyi/TiG_new

MODEL_PATH=${MODEL_PATH:-/j02054/workspace/yangyi/ckpts/Qwen2.5-14B-Instruct}
TEST_FILE=${TEST_FILE:-data_tig/opendota_pro_200_tig_v4_5_decision_features/sft_test_positive.jsonl}
LOG_DIR=${LOG_DIR:-outputs/logs}
EVAL_ROOT=${EVAL_ROOT:-outputs/eval/v4_5_decision_features_tig_five}

mkdir -p "${LOG_DIR}" "${EVAL_ROOT}"

run_eval() {
  local name="$1"
  local adapter="$2"
  local out_dir="${EVAL_ROOT}/${name}"

  RUN_NAME="v4_5_tig_five_${name}" \
  MODEL_PATH="${MODEL_PATH}" \
  ADAPTER_PATH="${adapter}" \
  INPUT_FILE="${TEST_FILE}" \
  OUT_DIR="${out_dir}" \
  LOG_DIR="${LOG_DIR}" \
  NUM_SHARDS="${NUM_SHARDS:-8}" \
  GPU_LIST="${GPU_LIST:-0,1,2,3,4,5,6,7}" \
  MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-192}" \
    bash scripts/eval_v4_5_decision_features_adapter.sh
}

echo "[1/3] base_grpo_360 final eval"
run_eval "base_grpo_360_final" "outputs/grpo/qwen25_14b_tig_v4_5_decision_features_base_grpo_360"

echo "[2/3] sft_grpo_480 checkpoint-360 eval"
run_eval "sft_grpo_480_ckpt360" "outputs/grpo/qwen25_14b_tig_v4_5_decision_features_sft_grpo_480/checkpoint-360"

echo "[3/3] sft_grpo_600 checkpoint-360 eval"
run_eval "sft_grpo_600_ckpt360" "outputs/grpo/qwen25_14b_tig_v4_5_decision_features_sft_grpo_600/checkpoint-360"

python - <<'PY'
from pathlib import Path
root = Path("outputs/eval/v4_5_decision_features_tig_five")
print("available eval outputs:")
for path in sorted(root.glob("*")):
    if path.is_dir():
        print(path.name)
PY
