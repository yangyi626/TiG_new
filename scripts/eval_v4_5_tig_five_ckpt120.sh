#!/usr/bin/env bash
set -euo pipefail

cd /j02054/workspace/yangyi/TiG_new

MODEL_PATH=${MODEL_PATH:-/j02054/workspace/yangyi/ckpts/Qwen2.5-14B-Instruct}
TEST_FILE=${TEST_FILE:-data_tig/opendota_pro_200_tig_v4_5_decision_features/sft_test_positive.jsonl}
EVAL_ROOT=${EVAL_ROOT:-outputs/eval/v4_5_decision_features_tig_five}
LOG_DIR=${LOG_DIR:-outputs/logs}
GPU_LIST=${GPU_LIST:-3,4,5,6,7}
NUM_SHARDS=${NUM_SHARDS:-5}
POLL_SECONDS=${POLL_SECONDS:-300}

BASE_GRPO_CKPT=${BASE_GRPO_CKPT:-outputs/grpo/qwen25_14b_tig_v4_5_decision_features_base_grpo_360/checkpoint-120}
SFT_GRPO_480_CKPT=${SFT_GRPO_480_CKPT:-outputs/grpo/qwen25_14b_tig_v4_5_decision_features_sft_grpo_480/checkpoint-120}
SFT_GRPO_600_CKPT=${SFT_GRPO_600_CKPT:-outputs/grpo/qwen25_14b_tig_v4_5_decision_features_sft_grpo_600/checkpoint-120}

mkdir -p "${EVAL_ROOT}" "${LOG_DIR}"

wait_for_ckpt() {
  local ckpt="$1"
  local name="$2"
  while [[ ! -f "${ckpt}/adapter_model.safetensors" ]]; do
    echo "waiting for ${name}: ${ckpt}"
    sleep "${POLL_SECONDS}"
  done
  echo "found ${name}: ${ckpt}"
}

wait_for_ckpt "${BASE_GRPO_CKPT}" "base_grpo_360 checkpoint-120"
wait_for_ckpt "${SFT_GRPO_480_CKPT}" "sft_grpo_480 checkpoint-120"
wait_for_ckpt "${SFT_GRPO_600_CKPT}" "sft_grpo_600 checkpoint-120"

run_eval() {
  local name="$1"
  local adapter="$2"
  RUN_NAME="v4_5_tig_five_${name}" \
  MODEL_PATH="${MODEL_PATH}" \
  ADAPTER_PATH="${adapter}" \
  INPUT_FILE="${TEST_FILE}" \
  OUT_DIR="${EVAL_ROOT}/${name}" \
  LOG_DIR="${LOG_DIR}" \
  GPU_LIST="${GPU_LIST}" \
  NUM_SHARDS="${NUM_SHARDS}" \
  MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-192}" \
    bash scripts/eval_v4_5_decision_features_adapter.sh
}

run_eval "base_grpo_360_ckpt120" "${BASE_GRPO_CKPT}"
run_eval "sft_grpo_480_ckpt120" "${SFT_GRPO_480_CKPT}"
run_eval "sft_grpo_600_ckpt120" "${SFT_GRPO_600_CKPT}"

python - <<'PY'
import json
from pathlib import Path

root = Path("outputs/eval/v4_5_decision_features_tig_five")
names = [
    "base_qwen25_14b",
    "sft",
    "base_grpo_360_ckpt120",
    "sft_grpo_480_ckpt120",
    "sft_grpo_600_ckpt120",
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

(root / "mid_ckpt120_summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
with (root / "mid_ckpt120_summary.md").open("w", encoding="utf-8") as f:
    f.write("# V4.5 TiG Five Checkpoint-120 Summary\n\n")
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
