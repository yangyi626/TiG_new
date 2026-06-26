#!/usr/bin/env bash
set -euo pipefail

cd /j02054/workspace/yangyi/TiG_new

MODEL_PATH=${MODEL_PATH:-/j02054/workspace/yangyi/ckpts/Qwen2.5-14B-Instruct}
START_ADAPTER=${START_ADAPTER:-outputs/grpo/qwen25_14b_tig_v4_5_decision_features_sft_grpo_480/checkpoint-360}
TEACHER_ADAPTER=${TEACHER_ADAPTER:-${START_ADAPTER}}
TRAIN_FILE=${TRAIN_FILE:-data_tig/opendota_pro_200_tig_v4_5_decision_features/sft_train_balanced.jsonl}
TEST_FILE=${TEST_FILE:-data_tig/opendota_pro_200_tig_v4_5_decision_features/sft_test_positive.jsonl}
ACTION_SPACE=${ACTION_SPACE:-configs/action_space_opendota_v2.yaml}

RUN_NAME=${RUN_NAME:-v4_5_tig_token_opd_calibrated_smoke}
OPD_OUT_DIR=${OPD_OUT_DIR:-outputs/opd/qwen25_14b_tig_v4_5_token_opd_calibrated_from_480ckpt360_smoke}
EVAL_OUT_DIR=${EVAL_OUT_DIR:-outputs/eval/qwen25_14b_tig_v4_5_token_opd_calibrated_from_480ckpt360_smoke}
WORK_DIR=${WORK_DIR:-outputs/opd/${RUN_NAME}}
LOG_DIR=${LOG_DIR:-outputs/logs}

MAX_TRAIN_SAMPLES=${MAX_TRAIN_SAMPLES:-500}
MAX_STEPS=${MAX_STEPS:-20}
GRAD_ACCUM=${GRAD_ACCUM:-4}
LEARNING_RATE=${LEARNING_RATE:-2e-6}
STUDENT_DEVICE=${STUDENT_DEVICE:-cuda:0}
TEACHER_DEVICE=${TEACHER_DEVICE:-cuda:1}
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
EVAL_GPU_LIST=${EVAL_GPU_LIST:-0,1,2,3,4,5,6,7}
NUM_SHARDS=${NUM_SHARDS:-8}
export CUDA_VISIBLE_DEVICES

EXTRA_OPD_ARGS=()
if [[ "${NORMALIZE_ADVANTAGES:-0}" == "1" ]]; then
  EXTRA_OPD_ARGS+=(--normalize_advantages)
fi

mkdir -p "${OPD_OUT_DIR}" "${EVAL_OUT_DIR}" "${WORK_DIR}" "${LOG_DIR}"

echo "[1/3] train calibrated token-level OPD"
PYTHONUNBUFFERED=1 python -u training/train_token_opd_lora.py \
  --model_name_or_path "${MODEL_PATH}" \
  --adapter_path "${START_ADAPTER}" \
  --teacher_adapter_path "${TEACHER_ADAPTER}" \
  --train_file "${TRAIN_FILE}" \
  --output_dir "${OPD_OUT_DIR}" \
  --action_space "${ACTION_SPACE}" \
  --max_train_samples "${MAX_TRAIN_SAMPLES}" \
  --max_prompt_length "${MAX_PROMPT_LENGTH:-4096}" \
  --max_teacher_prompt_length "${MAX_TEACHER_PROMPT_LENGTH:-6144}" \
  --max_new_tokens "${MAX_NEW_TOKENS:-160}" \
  --num_generations "${NUM_GENERATIONS:-1}" \
  --per_device_batch_size "${PER_DEVICE_BATCH_SIZE:-1}" \
  --gradient_accumulation_steps "${GRAD_ACCUM}" \
  --max_steps "${MAX_STEPS}" \
  --learning_rate "${LEARNING_RATE}" \
  --warmup_ratio "${WARMUP_RATIO:-0.05}" \
  --temperature "${TEMPERATURE:-0.8}" \
  --top_p "${TOP_P:-0.95}" \
  --clip_epsilon "${CLIP_EPSILON:-0.2}" \
  --advantage_clip "${ADVANTAGE_CLIP:-3.0}" \
  --advantage_mode teacher_delta \
  --loss_span "${LOSS_SPAN:-all}" \
  --answer_mask_fallback "${ANSWER_MASK_FALLBACK:-none}" \
  --save_steps "${SAVE_STEPS:-10}" \
  --logging_steps "${LOGGING_STEPS:-1}" \
  --seed "${SEED:-48}" \
  --student_device "${STUDENT_DEVICE}" \
  --teacher_device "${TEACHER_DEVICE}" \
  --bf16 \
  --gradient_checkpointing \
  "${EXTRA_OPD_ARGS[@]}" \
  > "${LOG_DIR}/${RUN_NAME}_train.log" 2>&1

echo "[2/3] evaluate calibrated OPD adapter on V4.5 test"
ADAPTER_PATH="${OPD_OUT_DIR}" \
INPUT_FILE="${TEST_FILE}" \
OUT_DIR="${EVAL_OUT_DIR}" \
LOG_DIR="${LOG_DIR}" \
RUN_NAME="${RUN_NAME}_eval" \
NUM_SHARDS="${NUM_SHARDS}" \
GPU_LIST="${EVAL_GPU_LIST}" \
bash scripts/eval_v4_5_decision_features_adapter.sh

echo "[3/3] write summary"
SUMMARY_MD="${WORK_DIR}/summary.md" \
OPD_OUT_DIR="${OPD_OUT_DIR}" \
EVAL_OUT_DIR="${EVAL_OUT_DIR}" \
START_ADAPTER="${START_ADAPTER}" \
TEACHER_ADAPTER="${TEACHER_ADAPTER}" \
TRAIN_FILE="${TRAIN_FILE}" \
MAX_TRAIN_SAMPLES="${MAX_TRAIN_SAMPLES}" \
MAX_STEPS="${MAX_STEPS}" \
LOSS_SPAN="${LOSS_SPAN:-all}" \
NORMALIZE_ADVANTAGES="${NORMALIZE_ADVANTAGES:-0}" \
python - <<'PY'
import json
import os
from pathlib import Path

summary = Path(os.environ["SUMMARY_MD"])
model_dir = Path(os.environ["OPD_OUT_DIR"])
eval_dir = Path(os.environ["EVAL_OUT_DIR"])
metrics_path = eval_dir / "final_metrics.json"
metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
summary.parent.mkdir(parents=True, exist_ok=True)
summary.write_text(
    "# V4.5 TiG Calibrated Token-Level OPD Smoke\n\n"
    f"- start adapter: `{os.environ['START_ADAPTER']}`\n"
    f"- teacher adapter: `{os.environ['TEACHER_ADAPTER']}`\n"
    f"- train file: `{os.environ['TRAIN_FILE']}`\n"
    f"- max train samples: `{os.environ['MAX_TRAIN_SAMPLES']}`\n"
    f"- OPD optimizer steps: `{os.environ['MAX_STEPS']}`\n"
    f"- advantage mode: `teacher_delta`\n"
    f"- loss span: `{os.environ['LOSS_SPAN']}`\n"
    f"- normalize advantages: `{os.environ['NORMALIZE_ADVANTAGES']}`\n"
    f"- adapter: `{model_dir}`\n"
    f"- eval dir: `{eval_dir}`\n"
    f"- test primary acc: `{metrics.get('primary_action_accuracy')}`\n"
    f"- test primary macro F1: `{metrics.get('primary_macro_f1')}`\n"
    f"- test exact set: `{metrics.get('action_set_exact_match')}`\n"
    f"- test action micro F1: `{metrics.get('action_micro_f1')}`\n"
    f"- test action macro F1: `{metrics.get('action_macro_f1')}`\n",
    encoding="utf-8",
)
print(summary)
PY

echo "done: ${WORK_DIR}/summary.md"
