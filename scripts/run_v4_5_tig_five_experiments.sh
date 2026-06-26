#!/usr/bin/env bash
set -euo pipefail

cd /j02054/workspace/yangyi/TiG_new

MODEL_PATH=${MODEL_PATH:-/j02054/workspace/yangyi/ckpts/Qwen2.5-14B-Instruct}
DATA_DIR=${DATA_DIR:-data_tig/opendota_pro_200_tig_v4_5_decision_features}
TRAIN_FILE=${TRAIN_FILE:-${DATA_DIR}/sft_train_balanced.jsonl}
VAL_FILE=${VAL_FILE:-${DATA_DIR}/sft_val_positive.jsonl}
TEST_FILE=${TEST_FILE:-${DATA_DIR}/sft_test_positive.jsonl}
LOG_DIR=${LOG_DIR:-outputs/logs}

SFT_DIR=${SFT_DIR:-outputs/sft/qwen25_14b_tig_v4_5_decision_features_tig_five_sft}
BASE_GRPO_DIR=${BASE_GRPO_DIR:-outputs/grpo/qwen25_14b_tig_v4_5_decision_features_base_grpo_360}
SFT_GRPO_480_DIR=${SFT_GRPO_480_DIR:-outputs/grpo/qwen25_14b_tig_v4_5_decision_features_sft_grpo_480}
SFT_GRPO_600_DIR=${SFT_GRPO_600_DIR:-outputs/grpo/qwen25_14b_tig_v4_5_decision_features_sft_grpo_600}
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
  MAX_NEW_TOKENS="${EVAL_MAX_NEW_TOKENS:-192}" \
    bash scripts/eval_v4_5_decision_features_adapter.sh
}

echo "[1/6] base eval"
run_eval "base_qwen25_14b" ""

echo "[2/6] SFT train"
MODEL_PATH="${MODEL_PATH}" \
TRAIN_FILE="${TRAIN_FILE}" \
EVAL_FILE="${VAL_FILE}" \
OUT_DIR="${SFT_DIR}" \
LOG_DIR="${LOG_DIR}" \
RUN_NAME="v4_5_tig_five_sft" \
  bash scripts/run_v4_5_decision_features_sft.sh

echo "[3/6] SFT eval"
run_eval "sft" "${SFT_DIR}"

echo "[4/6] GRPO train runs"
CUDA_VISIBLE_DEVICES="${BASE_GRPO_GPU:-0}" \
MODEL_PATH="${MODEL_PATH}" \
ADAPTER_PATH="" \
TRAIN_FILE="${TRAIN_FILE}" \
OUT_DIR="${BASE_GRPO_DIR}" \
LOG_DIR="${LOG_DIR}" \
RUN_NAME="v4_5_tig_five_base_grpo_360" \
MAX_STEPS=360 \
SAVE_STEPS=120 \
MAX_TRAIN_SAMPLES="${GRPO_MAX_TRAIN_SAMPLES:-7200}" \
  bash scripts/run_v4_5_decision_features_grpo.sh &
base_grpo_pid=$!

CUDA_VISIBLE_DEVICES="${SFT_GRPO_480_GPU:-1}" \
MODEL_PATH="${MODEL_PATH}" \
ADAPTER_PATH="${SFT_DIR}" \
TRAIN_FILE="${TRAIN_FILE}" \
OUT_DIR="${SFT_GRPO_480_DIR}" \
LOG_DIR="${LOG_DIR}" \
RUN_NAME="v4_5_tig_five_sft_grpo_480" \
MAX_STEPS=480 \
SAVE_STEPS=120 \
MAX_TRAIN_SAMPLES="${GRPO_MAX_TRAIN_SAMPLES:-7200}" \
  bash scripts/run_v4_5_decision_features_grpo.sh &
sft_grpo_480_pid=$!

CUDA_VISIBLE_DEVICES="${SFT_GRPO_600_GPU:-2}" \
MODEL_PATH="${MODEL_PATH}" \
ADAPTER_PATH="${SFT_DIR}" \
TRAIN_FILE="${TRAIN_FILE}" \
OUT_DIR="${SFT_GRPO_600_DIR}" \
LOG_DIR="${LOG_DIR}" \
RUN_NAME="v4_5_tig_five_sft_grpo_600" \
MAX_STEPS=600 \
SAVE_STEPS=120 \
MAX_TRAIN_SAMPLES="${GRPO_MAX_TRAIN_SAMPLES:-7200}" \
  bash scripts/run_v4_5_decision_features_grpo.sh &
sft_grpo_600_pid=$!

wait "${base_grpo_pid}"
wait "${sft_grpo_480_pid}"
wait "${sft_grpo_600_pid}"

echo "[5/6] GRPO eval"
run_eval "base_grpo_360" "${BASE_GRPO_DIR}"
run_eval "sft_grpo_480" "${SFT_GRPO_480_DIR}"
run_eval "sft_grpo_600" "${SFT_GRPO_600_DIR}"

echo "[6/6] summary"
python - <<'PY'
import json
from pathlib import Path

root = Path("outputs/eval/v4_5_decision_features_tig_five")
rows = []
for name in ["base_qwen25_14b", "sft", "base_grpo_360", "sft_grpo_480", "sft_grpo_600"]:
    path = root / name / "final_metrics.json"
    if not path.exists():
        rows.append({"name": name, "missing": True})
        continue
    m = json.loads(path.read_text())
    rows.append({
        "name": name,
        "num_rows": m.get("num_rows"),
        "valid_format_rate": m.get("valid_format_rate"),
        "primary_action_accuracy": m.get("primary_action_accuracy"),
        "primary_macro_f1": m.get("primary_macro_f1"),
        "action_set_exact_match": m.get("action_set_exact_match"),
        "action_micro_f1": m.get("action_micro_f1"),
        "action_macro_f1": m.get("action_macro_f1"),
    })

(root / "summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
with (root / "summary.md").open("w", encoding="utf-8") as f:
    f.write("# V4.5 TiG Five Experiments\n\n")
    f.write("| Run | Rows | Valid | Primary Acc | Macro F1 | Exact Set | Action Micro F1 | Action Macro F1 |\n")
    f.write("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n")
    for row in rows:
        if row.get("missing"):
            f.write(f"| {row['name']} | missing | | | | | | |\n")
        else:
            f.write(
                f"| {row['name']} | {row['num_rows']} | {row['valid_format_rate']:.6f} | "
                f"{row['primary_action_accuracy']:.6f} | {row['primary_macro_f1']:.6f} | "
                f"{row['action_set_exact_match']:.6f} | {row['action_micro_f1']:.6f} | "
                f"{row['action_macro_f1']:.6f} |\n"
            )
print(json.dumps(rows, ensure_ascii=False, indent=2))
PY
