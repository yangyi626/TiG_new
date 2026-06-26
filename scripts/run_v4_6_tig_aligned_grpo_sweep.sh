#!/usr/bin/env bash
set -euo pipefail

cd /j02054/workspace/yangyi/TiG_new

MODEL_PATH=${MODEL_PATH:-/j02054/workspace/yangyi/ckpts/Qwen2.5-14B-Instruct}
DATA_DIR=${DATA_DIR:-data_tig/opendota_pro_200_tig_v4_6_tig_aligned}
TRAIN_FILE=${TRAIN_FILE:-${DATA_DIR}/sft_train_balanced.jsonl}
TEST_FILE=${TEST_FILE:-${DATA_DIR}/sft_test_positive.jsonl}
LOG_DIR=${LOG_DIR:-outputs/logs}
SFT_DIR=${SFT_DIR:-outputs/sft/qwen25_14b_tig_v4_6_tig_aligned_lora}

BASE_GRPO_DIR=${BASE_GRPO_DIR:-outputs/grpo/qwen25_14b_tig_v4_6_tig_aligned_base_grpo_360}
SFT_GRPO_480_DIR=${SFT_GRPO_480_DIR:-outputs/grpo/qwen25_14b_tig_v4_6_tig_aligned_sft_grpo_480}
SFT_GRPO_600_DIR=${SFT_GRPO_600_DIR:-outputs/grpo/qwen25_14b_tig_v4_6_tig_aligned_sft_grpo_600}
EVAL_ROOT=${EVAL_ROOT:-outputs/eval/v4_6_tig_aligned}

mkdir -p "${LOG_DIR}" "${EVAL_ROOT}"

run_grpo_bg() {
  local name="$1"
  local gpu="$2"
  local adapter="$3"
  local out_dir="$4"
  local max_steps="$5"

  (
    set +e
    CUDA_VISIBLE_DEVICES="${gpu}" \
    MODEL_PATH="${MODEL_PATH}" \
    ADAPTER_PATH="${adapter}" \
    TRAIN_FILE="${TRAIN_FILE}" \
    OUT_DIR="${out_dir}" \
    LOG_DIR="${LOG_DIR}" \
    RUN_NAME="${name}" \
    MAX_STEPS="${max_steps}" \
    SAVE_STEPS="${SAVE_STEPS:-120}" \
    MAX_TRAIN_SAMPLES="${MAX_TRAIN_SAMPLES:-7200}" \
    REWARD_MODE="${REWARD_MODE:-mixed}" \
      bash scripts/run_v4_6_tig_aligned_grpo.sh
    code=$?
    echo "${code}" > "${LOG_DIR}/${name}.exitcode"
    exit "${code}"
  ) &
}

run_eval() {
  local name="$1"
  local adapter="$2"
  local out_dir="${EVAL_ROOT}/${name}"

  RUN_NAME="v4_6_tig_aligned_${name}" \
  MODEL_PATH="${MODEL_PATH}" \
  ADAPTER_PATH="${adapter}" \
  TEST_FILE="${TEST_FILE}" \
  OUT_DIR="${out_dir}" \
  LOG_DIR="${LOG_DIR}" \
  NUM_SHARDS="${NUM_SHARDS:-8}" \
  GPU_LIST="${GPU_LIST:-0,1,2,3,4,5,6,7}" \
  MAX_NEW_TOKENS="${EVAL_MAX_NEW_TOKENS:-192}" \
    bash scripts/eval_v4_6_tig_aligned_adapter.sh
}

echo "[1/3] launch GRPO train runs"
run_grpo_bg "v4_6_tig_aligned_base_grpo_360" "${BASE_GRPO_GPU:-0}" "" "${BASE_GRPO_DIR}" 360
base_pid=$!
run_grpo_bg "v4_6_tig_aligned_sft_grpo_480" "${SFT_GRPO_480_GPU:-1}" "${SFT_DIR}" "${SFT_GRPO_480_DIR}" 480
sft480_pid=$!
run_grpo_bg "v4_6_tig_aligned_sft_grpo_600" "${SFT_GRPO_600_GPU:-2}" "${SFT_DIR}" "${SFT_GRPO_600_DIR}" 600
sft600_pid=$!

fail=0
wait "${base_pid}" || fail=1
wait "${sft480_pid}" || fail=1
wait "${sft600_pid}" || fail=1

if [[ "${fail}" != "0" ]]; then
  echo "At least one GRPO run failed; skipping eval." >&2
  exit 1
fi

echo "[2/3] eval GRPO adapters"
run_eval "base_grpo_360" "${BASE_GRPO_DIR}"
run_eval "sft_grpo_480" "${SFT_GRPO_480_DIR}"
run_eval "sft_grpo_600" "${SFT_GRPO_600_DIR}"

echo "[3/3] write summary"
python - <<'PY'
import json
from pathlib import Path

root = Path("outputs/eval/v4_6_tig_aligned")
names = [
    "base_qwen25_14b",
    "sft_qwen25_14b",
    "base_grpo_360",
    "sft_grpo_480",
    "sft_grpo_600",
]
rows = []
for name in names:
    path = root / name / "final_metrics.json"
    if not path.exists():
        rows.append({"name": name, "missing": True})
        continue
    m = json.loads(path.read_text(encoding="utf-8"))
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
    f.write("# V4.6 TiG-Aligned Experiments\n\n")
    f.write("| Run | Rows | Valid | Primary Acc | Macro F1 | Exact Set | Action Micro F1 | Action Macro F1 |\n")
    f.write("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n")
    for row in rows:
        if row.get("missing"):
            f.write(f"| {row['name']} | missing | | | | | | |\n")
            continue
        f.write(
            f"| {row['name']} | {row['num_rows']} | {row['valid_format_rate']:.6f} | "
            f"{row['primary_action_accuracy']:.6f} | {row['primary_macro_f1']:.6f} | "
            f"{row['action_set_exact_match']:.6f} | {row['action_micro_f1']:.6f} | "
            f"{row['action_macro_f1']:.6f} |\n"
        )
print(json.dumps(rows, ensure_ascii=False, indent=2))
PY
