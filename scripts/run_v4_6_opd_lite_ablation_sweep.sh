#!/usr/bin/env bash
set -euo pipefail

cd /j02054/workspace/yangyi/TiG_new

MODEL_PATH=${MODEL_PATH:-/j02054/workspace/yangyi/ckpts/Qwen2.5-14B-Instruct}
START_ADAPTER=${START_ADAPTER:-outputs/grpo/qwen25_14b_tig_v4_6_tig_aligned_sft_grpo_600}
TRAIN_FILE=${TRAIN_FILE:-data_tig/opendota_pro_200_tig_v4_6_tig_aligned/sft_train_balanced.jsonl}
VAL_FILE=${VAL_FILE:-data_tig/opendota_pro_200_tig_v4_6_tig_aligned/sft_val_positive.jsonl}
TEST_FILE=${TEST_FILE:-data_tig/opendota_pro_200_tig_v4_6_tig_aligned/sft_test_positive.jsonl}
ACTION_SPACE=${ACTION_SPACE:-configs/action_space_opendota_v2.yaml}

RUN_NAME=${RUN_NAME:-v4_6_opd_lite_ablation_sweep}
PREDICTIONS=${PREDICTIONS:-outputs/opd/v4_6_hard_error_correction_opd_lite_smoke/student_train_predictions/student_predictions.jsonl}
DATA_DIR=${DATA_DIR:-data_tig/opendota_pro_200_tig_v4_6_opd_ablation}
WORK_DIR=${WORK_DIR:-outputs/opd/${RUN_NAME}}
LOG_DIR=${LOG_DIR:-outputs/logs}
NUM_SHARDS=${NUM_SHARDS:-8}
GPU_LIST=${GPU_LIST:-0,1,2,3,4,5,6,7}
NPROC_PER_NODE=${NPROC_PER_NODE:-8}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-192}
MAX_SAMPLES=${MAX_SAMPLES:-800}
SEED=${SEED:-47}

mkdir -p "${DATA_DIR}" "${WORK_DIR}" "${LOG_DIR}"

if [[ ! -s "${PREDICTIONS}" ]]; then
  echo "missing train predictions: ${PREDICTIONS}" >&2
  echo "Run scripts/run_v4_6_hard_error_correction_opd_lite_smoke.sh first, or set PREDICTIONS=..." >&2
  exit 1
fi

run_one() {
  local name="$1"
  local selection_mode="$2"
  local max_steps="$3"
  local lr="$4"
  local seed="$5"

  local train_file="${DATA_DIR}/${name}.jsonl"
  local all_errors_file="${DATA_DIR}/${name}_all_errors.jsonl"
  local summary_json="${DATA_DIR}/${name}.summary.json"
  local out_dir="outputs/opd/qwen25_14b_tig_v4_6_${name}"
  local eval_dir="outputs/eval/v4_6_tig_aligned/${name}"
  local summary_md="${WORK_DIR}/${name}.summary.md"

  echo "[${name}] build ${selection_mode} correction data"
  python -u scripts/build_v4_6_hard_error_corrections.py \
    --selection_mode "${selection_mode}" \
    --input_file "${TRAIN_FILE}" \
    --predictions "${PREDICTIONS}" \
    --output_file "${train_file}" \
    --all_errors_file "${all_errors_file}" \
    --summary_file "${summary_json}" \
    --action_space "${ACTION_SPACE}" \
    --max_samples "${MAX_SAMPLES}" \
    --seed "${seed}" \
    > "${LOG_DIR}/${RUN_NAME}_${name}_build.log" 2>&1

  echo "[${name}] train OPD-lite max_steps=${max_steps}"
  PYTHONUNBUFFERED=1 torchrun --standalone --nproc_per_node="${NPROC_PER_NODE}" training/train_opd_lite_lora.py \
    --model_name_or_path "${MODEL_PATH}" \
    --adapter_path "${START_ADAPTER}" \
    --train_file "${train_file}" \
    --eval_file "${VAL_FILE}" \
    --output_dir "${out_dir}" \
    --max_seq_length "${MAX_SEQ_LENGTH:-4096}" \
    --max_steps "${max_steps}" \
    --learning_rate "${lr}" \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps "${GRAD_ACCUM:-4}" \
    --logging_steps 5 \
    --eval_steps 20 \
    --save_steps 20 \
    --save_total_limit 2 \
    --warmup_ratio 0.05 \
    --bf16 \
    --gradient_checkpointing \
    --max_eval_samples 128 \
    --seed "${seed}" \
    > "${LOG_DIR}/${RUN_NAME}_${name}_train.log" 2>&1

  echo "[${name}] evaluate on V4.6 test"
  ADAPTER_PATH="${out_dir}" \
  TEST_FILE="${TEST_FILE}" \
  OUT_DIR="${eval_dir}" \
  LOG_DIR="${LOG_DIR}" \
  RUN_NAME="${RUN_NAME}_${name}_eval" \
  NUM_SHARDS="${NUM_SHARDS}" \
  GPU_LIST="${GPU_LIST}" \
  MAX_NEW_TOKENS="${MAX_NEW_TOKENS}" \
  bash scripts/eval_v4_6_tig_aligned_adapter.sh

  echo "[${name}] write summary"
  SUMMARY_MD="${summary_md}" \
  SUMMARY_JSON="${summary_json}" \
  TRAIN_FILE="${train_file}" \
  OUT_DIR="${out_dir}" \
  EVAL_DIR="${eval_dir}" \
  NAME="${name}" \
  MAX_STEPS="${max_steps}" \
  python - <<'PY'
import json
import os
from pathlib import Path

summary_md = Path(os.environ["SUMMARY_MD"])
data = json.loads(Path(os.environ["SUMMARY_JSON"]).read_text(encoding="utf-8"))
metrics_path = Path(os.environ["EVAL_DIR"]) / "final_metrics.json"
metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
team_fight = metrics.get("primary_per_action", {}).get("Team Fight", {})
summary_md.parent.mkdir(parents=True, exist_ok=True)
summary_md.write_text(
    f"# {os.environ['NAME']}\n\n"
    f"- train file: `{os.environ['TRAIN_FILE']}`\n"
    f"- adapter: `{os.environ['OUT_DIR']}`\n"
    f"- eval dir: `{os.environ['EVAL_DIR']}`\n"
    f"- max steps: `{os.environ['MAX_STEPS']}`\n"
    f"- selected rows: `{data.get('num_selected_rows')}` / hard errors `{data.get('num_hard_errors')}`\n"
    f"- selection mode: `{data.get('selection_mode')}`\n"
    f"- selected error types: `{data.get('selected_error_type_counts')}`\n"
    f"- test primary acc: `{metrics.get('primary_action_accuracy')}`\n"
    f"- test primary macro F1: `{metrics.get('primary_macro_f1')}`\n"
    f"- test exact set: `{metrics.get('action_set_exact_match')}`\n"
    f"- test action micro F1: `{metrics.get('action_micro_f1')}`\n"
    f"- test action macro F1: `{metrics.get('action_macro_f1')}`\n"
    f"- Team Fight recall: `{team_fight.get('recall')}`\n",
    encoding="utf-8",
)
print(summary_md)
PY
}

run_one "random_800_opd_lite_40" "random" "${RANDOM_MAX_STEPS:-40}" "${RANDOM_LR:-2e-6}" "${RANDOM_SEED:-47}"
run_one "hard_error_800_opd_lite_80" "hard_error" "${HARD_ERROR_MAX_STEPS:-80}" "${HARD_ERROR_LR:-2e-6}" "${HARD_ERROR_SEED:-48}"

python - <<'PY'
import json
from pathlib import Path

runs = [
    ("start_sft_grpo_600", Path("outputs/eval/v4_6_tig_aligned/sft_grpo_600/final_metrics.json")),
    ("hard_error_800_opd_lite_40", Path("outputs/eval/v4_6_tig_aligned/sft_grpo_600_hard_error_opd_lite_40/final_metrics.json")),
    ("random_800_opd_lite_40", Path("outputs/eval/v4_6_tig_aligned/random_800_opd_lite_40/final_metrics.json")),
    ("hard_error_800_opd_lite_80", Path("outputs/eval/v4_6_tig_aligned/hard_error_800_opd_lite_80/final_metrics.json")),
]
out = Path("outputs/opd/v4_6_opd_lite_ablation_sweep/summary.md")
out.parent.mkdir(parents=True, exist_ok=True)
lines = [
    "# V4.6 OPD-lite Ablation Sweep",
    "",
    "| Run | Primary Acc | Macro F1 | Exact Set | Action Micro F1 | Action Macro F1 | Team Fight Recall |",
    "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
]
for name, path in runs:
    if not path.exists():
        lines.append(f"| {name} | missing | missing | missing | missing | missing | missing |")
        continue
    m = json.loads(path.read_text(encoding="utf-8"))
    tf = m.get("primary_per_action", {}).get("Team Fight", {})
    lines.append(
        "| "
        + " | ".join(
            [
                name,
                str(m.get("primary_action_accuracy")),
                str(m.get("primary_macro_f1")),
                str(m.get("action_set_exact_match")),
                str(m.get("action_micro_f1")),
                str(m.get("action_macro_f1")),
                str(tf.get("recall")),
            ]
        )
        + " |"
    )
out.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(out)
PY

echo "done: outputs/opd/v4_6_opd_lite_ablation_sweep/summary.md"
