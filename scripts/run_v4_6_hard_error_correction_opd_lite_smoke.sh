#!/usr/bin/env bash
set -euo pipefail

cd /j02054/workspace/yangyi/TiG_new

MODEL_PATH=${MODEL_PATH:-/j02054/workspace/yangyi/ckpts/Qwen2.5-14B-Instruct}
START_ADAPTER=${START_ADAPTER:-outputs/grpo/qwen25_14b_tig_v4_6_tig_aligned_sft_grpo_600}
TRAIN_FILE=${TRAIN_FILE:-data_tig/opendota_pro_200_tig_v4_6_tig_aligned/sft_train_balanced.jsonl}
VAL_FILE=${VAL_FILE:-data_tig/opendota_pro_200_tig_v4_6_tig_aligned/sft_val_positive.jsonl}
TEST_FILE=${TEST_FILE:-data_tig/opendota_pro_200_tig_v4_6_tig_aligned/sft_test_positive.jsonl}
ACTION_SPACE=${ACTION_SPACE:-configs/action_space_opendota_v2.yaml}

RUN_NAME=${RUN_NAME:-v4_6_hard_error_correction_opd_lite_smoke}
MAX_HARD_ERRORS=${MAX_HARD_ERRORS:-800}
SET_F1_THRESHOLD=${SET_F1_THRESHOLD:-0.999}
SEED=${SEED:-46}
NUM_SHARDS=${NUM_SHARDS:-8}
GPU_LIST=${GPU_LIST:-0,1,2,3,4,5,6,7}
NPROC_PER_NODE=${NPROC_PER_NODE:-8}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-192}
PRED_MAX_SAMPLES=${PRED_MAX_SAMPLES:-0}
REUSE_PREDICTIONS=${REUSE_PREDICTIONS:-0}

DATA_DIR=${DATA_DIR:-data_tig/opendota_pro_200_tig_v4_6_hard_error_opd}
WORK_DIR=${WORK_DIR:-outputs/opd/${RUN_NAME}}
PRED_DIR=${PRED_DIR:-${WORK_DIR}/student_train_predictions}
OPD_OUT_DIR=${OPD_OUT_DIR:-outputs/opd/qwen25_14b_tig_v4_6_hard_error_correction_opd_lite}
EVAL_OUT_DIR=${EVAL_OUT_DIR:-outputs/eval/v4_6_tig_aligned/sft_grpo_600_hard_error_opd_lite_40}
LOG_DIR=${LOG_DIR:-outputs/logs}

PREDICTIONS=${PREDICTIONS:-${PRED_DIR}/student_predictions.jsonl}
ALL_ERRORS_FILE=${ALL_ERRORS_FILE:-${DATA_DIR}/hard_error_corrections_all.jsonl}
OPD_TRAIN_FILE=${OPD_TRAIN_FILE:-${DATA_DIR}/hard_error_corrections_${MAX_HARD_ERRORS}.jsonl}
SUMMARY_JSON=${SUMMARY_JSON:-${OPD_TRAIN_FILE%.jsonl}.summary.json}

mkdir -p "${DATA_DIR}" "${WORK_DIR}" "${PRED_DIR}" "${OPD_OUT_DIR}" "${EVAL_OUT_DIR}" "${LOG_DIR}"

echo "[1/5] generate train predictions from ${START_ADAPTER}"
if [[ "${REUSE_PREDICTIONS}" != "1" || ! -s "${PREDICTIONS}" ]]; then
  rm -f "${PRED_DIR}"/student_predictions_shard*.jsonl "${PREDICTIONS}"
  IFS=',' read -r -a gpus <<< "${GPU_LIST}"
  if [[ "${#gpus[@]}" -lt "${NUM_SHARDS}" ]]; then
    echo "GPU_LIST must contain at least NUM_SHARDS entries" >&2
    exit 1
  fi

  extra_gen_args=()
  if [[ "${PRED_MAX_SAMPLES}" != "0" ]]; then
    extra_gen_args+=(--max_samples "${PRED_MAX_SAMPLES}")
  fi

  for shard_id in $(seq 0 $((NUM_SHARDS - 1))); do
    CUDA_VISIBLE_DEVICES="${gpus[$shard_id]}" PYTHONUNBUFFERED=1 python -u training/generate_predictions.py \
      --model_name_or_path "${MODEL_PATH}" \
      --adapter_path "${START_ADAPTER}" \
      --input_file "${TRAIN_FILE}" \
      --output_file "${PRED_DIR}/student_predictions_shard${shard_id}.jsonl" \
      --num_shards "${NUM_SHARDS}" \
      --shard_id "${shard_id}" \
      --max_new_tokens "${MAX_NEW_TOKENS}" \
      --bf16 \
      "${extra_gen_args[@]}" \
      > "${LOG_DIR}/${RUN_NAME}_student_gen_shard${shard_id}.log" 2>&1 &
  done
  wait

  PRED_DIR="${PRED_DIR}" PREDICTIONS="${PREDICTIONS}" NUM_SHARDS="${NUM_SHARDS}" python - <<'PY'
import os
from pathlib import Path

pred_dir = Path(os.environ["PRED_DIR"])
out = Path(os.environ["PREDICTIONS"])
num_shards = int(os.environ["NUM_SHARDS"])
out.parent.mkdir(parents=True, exist_ok=True)
with out.open("w", encoding="utf-8") as w:
    for shard_id in range(num_shards):
        shard = pred_dir / f"student_predictions_shard{shard_id}.jsonl"
        if not shard.exists():
            raise SystemExit(f"missing shard output: {shard}")
        with shard.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    w.write(line)
print(out)
PY
else
  echo "reuse existing predictions: ${PREDICTIONS}"
fi

echo "[2/5] build hard-error correction train file"
python -u scripts/build_v4_6_hard_error_corrections.py \
  --input_file "${TRAIN_FILE}" \
  --predictions "${PREDICTIONS}" \
  --output_file "${OPD_TRAIN_FILE}" \
  --all_errors_file "${ALL_ERRORS_FILE}" \
  --summary_file "${SUMMARY_JSON}" \
  --action_space "${ACTION_SPACE}" \
  --max_samples "${MAX_HARD_ERRORS}" \
  --set_f1_threshold "${SET_F1_THRESHOLD}" \
  --seed "${SEED}" \
  > "${LOG_DIR}/${RUN_NAME}_hard_error_build.log" 2>&1

echo "[3/5] train hard-error correction OPD-lite continuation"
PYTHONUNBUFFERED=1 torchrun --standalone --nproc_per_node="${NPROC_PER_NODE}" training/train_opd_lite_lora.py \
  --model_name_or_path "${MODEL_PATH}" \
  --adapter_path "${START_ADAPTER}" \
  --train_file "${OPD_TRAIN_FILE}" \
  --eval_file "${VAL_FILE}" \
  --output_dir "${OPD_OUT_DIR}" \
  --max_seq_length "${MAX_SEQ_LENGTH:-4096}" \
  --max_steps "${OPD_MAX_STEPS:-40}" \
  --learning_rate "${LEARNING_RATE:-2e-6}" \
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
  --seed "${SEED}" \
  > "${LOG_DIR}/${RUN_NAME}_train.log" 2>&1

echo "[4/5] evaluate hard-error correction adapter on V4.6 test"
ADAPTER_PATH="${OPD_OUT_DIR}" \
TEST_FILE="${TEST_FILE}" \
OUT_DIR="${EVAL_OUT_DIR}" \
LOG_DIR="${LOG_DIR}" \
RUN_NAME="${RUN_NAME}_eval" \
NUM_SHARDS="${NUM_SHARDS}" \
GPU_LIST="${GPU_LIST}" \
MAX_NEW_TOKENS="${MAX_NEW_TOKENS}" \
bash scripts/eval_v4_6_tig_aligned_adapter.sh

echo "[5/5] write summary"
SUMMARY_MD="${WORK_DIR}/summary.md" \
START_ADAPTER="${START_ADAPTER}" \
OPD_TRAIN_FILE="${OPD_TRAIN_FILE}" \
ALL_ERRORS_FILE="${ALL_ERRORS_FILE}" \
SUMMARY_JSON="${SUMMARY_JSON}" \
OPD_OUT_DIR="${OPD_OUT_DIR}" \
EVAL_OUT_DIR="${EVAL_OUT_DIR}" \
python - <<'PY'
import json
import os
from pathlib import Path

summary_md = Path(os.environ["SUMMARY_MD"])
train_file = Path(os.environ["OPD_TRAIN_FILE"])
data_summary = Path(os.environ["SUMMARY_JSON"])
model_dir = Path(os.environ["OPD_OUT_DIR"])
eval_dir = Path(os.environ["EVAL_OUT_DIR"])
metrics_path = eval_dir / "final_metrics.json"

metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
data = json.loads(data_summary.read_text(encoding="utf-8")) if data_summary.exists() else {}
team_fight = metrics.get("primary_per_action", {}).get("Team Fight", {})
summary_md.parent.mkdir(parents=True, exist_ok=True)
summary_md.write_text(
    "# V4.6 Hard-Error Correction OPD-lite Smoke\n\n"
    f"- start adapter: `{os.environ['START_ADAPTER']}`\n"
    f"- train file: `{train_file}`\n"
    f"- all hard errors: `{os.environ['ALL_ERRORS_FILE']}`\n"
    f"- selected rows: `{data.get('num_selected_rows')}` / hard errors `{data.get('num_hard_errors')}`\n"
    f"- train prediction primary acc on input: `{data.get('student_primary_accuracy_on_input')}`\n"
    f"- train prediction exact set on input: `{data.get('student_exact_set_on_input')}`\n"
    f"- selected error types: `{data.get('selected_error_type_counts')}`\n"
    f"- adapter: `{model_dir}`\n"
    f"- eval dir: `{eval_dir}`\n"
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

echo "done: ${WORK_DIR}/summary.md"
