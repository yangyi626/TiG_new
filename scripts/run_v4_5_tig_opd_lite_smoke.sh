#!/usr/bin/env bash
set -euo pipefail

cd /j02054/workspace/yangyi/TiG_new

MODEL_PATH=${MODEL_PATH:-/j02054/workspace/yangyi/ckpts/Qwen2.5-14B-Instruct}
START_ADAPTER=${START_ADAPTER:-outputs/grpo/qwen25_14b_tig_v4_5_decision_features_sft_grpo_480/checkpoint-360}
TRAIN_FILE=${TRAIN_FILE:-data_tig/opendota_pro_200_tig_v4_5_decision_features/sft_train_balanced.jsonl}
VAL_FILE=${VAL_FILE:-data_tig/opendota_pro_200_tig_v4_5_decision_features/sft_val_positive.jsonl}
TEST_FILE=${TEST_FILE:-data_tig/opendota_pro_200_tig_v4_5_decision_features/sft_test_positive.jsonl}
ACTION_SPACE=${ACTION_SPACE:-configs/action_space_opendota_v2.yaml}

RUN_NAME=${RUN_NAME:-v4_5_tig_opd_lite_smoke}
MAX_SAMPLES=${MAX_SAMPLES:-500}
SEED=${SEED:-45}
NUM_SHARDS=${NUM_SHARDS:-8}
GPU_LIST=${GPU_LIST:-0,1,2,3,4,5,6,7}
NPROC_PER_NODE=${NPROC_PER_NODE:-8}

DATA_DIR=${DATA_DIR:-data_tig/opendota_pro_200_tig_v4_5_opd}
WORK_DIR=${WORK_DIR:-outputs/opd/${RUN_NAME}}
PRED_DIR=${PRED_DIR:-${WORK_DIR}/student_rollouts}
OPD_OUT_DIR=${OPD_OUT_DIR:-outputs/opd/qwen25_14b_tig_v4_5_opd_lite_from_480ckpt360}
EVAL_OUT_DIR=${EVAL_OUT_DIR:-outputs/eval/qwen25_14b_tig_v4_5_opd_lite_from_480ckpt360}
LOG_DIR=${LOG_DIR:-outputs/logs}

SEED_FILE=${SEED_FILE:-${DATA_DIR}/seed_train_${MAX_SAMPLES}.jsonl}
OPD_TRAIN_FILE=${OPD_TRAIN_FILE:-${DATA_DIR}/opd_hindsight_train_${MAX_SAMPLES}.jsonl}
PREDICTIONS=${PREDICTIONS:-${PRED_DIR}/student_predictions.jsonl}

mkdir -p "${DATA_DIR}" "${WORK_DIR}" "${PRED_DIR}" "${OPD_OUT_DIR}" "${EVAL_OUT_DIR}" "${LOG_DIR}"

echo "[1/5] build seed subset"
python -u scripts/build_v4_5_opd_hindsight_data.py \
  --input_file "${TRAIN_FILE}" \
  --output_file "${SEED_FILE}" \
  --summary_file "${SEED_FILE%.jsonl}.summary.json" \
  --action_space "${ACTION_SPACE}" \
  --max_samples "${MAX_SAMPLES}" \
  --seed "${SEED}" \
  > "${LOG_DIR}/${RUN_NAME}_seed_build.log" 2>&1

echo "[2/5] generate student rollouts from ${START_ADAPTER}"
rm -f "${PRED_DIR}"/student_predictions_shard*.jsonl "${PREDICTIONS}"
IFS=',' read -r -a gpus <<< "${GPU_LIST}"
if [[ "${#gpus[@]}" -lt "${NUM_SHARDS}" ]]; then
  echo "GPU_LIST must contain at least NUM_SHARDS entries" >&2
  exit 1
fi

for shard_id in $(seq 0 $((NUM_SHARDS - 1))); do
  CUDA_VISIBLE_DEVICES="${gpus[$shard_id]}" PYTHONUNBUFFERED=1 python -u training/generate_predictions.py \
    --model_name_or_path "${MODEL_PATH}" \
    --adapter_path "${START_ADAPTER}" \
    --input_file "${SEED_FILE}" \
    --output_file "${PRED_DIR}/student_predictions_shard${shard_id}.jsonl" \
    --num_shards "${NUM_SHARDS}" \
    --shard_id "${shard_id}" \
    --max_new_tokens 192 \
    --bf16 \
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

echo "[3/5] build OPD-lite hindsight train file"
python -u scripts/build_v4_5_opd_hindsight_data.py \
  --input_file "${SEED_FILE}" \
  --predictions "${PREDICTIONS}" \
  --output_file "${OPD_TRAIN_FILE}" \
  --summary_file "${OPD_TRAIN_FILE%.jsonl}.summary.json" \
  --action_space "${ACTION_SPACE}" \
  --max_samples 0 \
  --seed "${SEED}" \
  > "${LOG_DIR}/${RUN_NAME}_opd_build.log" 2>&1

echo "[4/5] train OPD-lite continuation"
PYTHONUNBUFFERED=1 torchrun --standalone --nproc_per_node="${NPROC_PER_NODE}" training/train_opd_lite_lora.py \
  --model_name_or_path "${MODEL_PATH}" \
  --adapter_path "${START_ADAPTER}" \
  --train_file "${OPD_TRAIN_FILE}" \
  --eval_file "${VAL_FILE}" \
  --output_dir "${OPD_OUT_DIR}" \
  --max_seq_length 4096 \
  --max_steps "${OPD_MAX_STEPS:-40}" \
  --learning_rate "${LEARNING_RATE:-5e-6}" \
  --per_device_train_batch_size 1 \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 4 \
  --logging_steps 5 \
  --eval_steps 20 \
  --save_steps 20 \
  --save_total_limit 2 \
  --warmup_ratio 0.05 \
  --bf16 \
  --gradient_checkpointing \
  --max_eval_samples 128 \
  > "${LOG_DIR}/${RUN_NAME}_train.log" 2>&1

echo "[5/5] evaluate OPD-lite adapter on test set"
ADAPTER_PATH="${OPD_OUT_DIR}" \
INPUT_FILE="${TEST_FILE}" \
OUT_DIR="${EVAL_OUT_DIR}" \
LOG_DIR="${LOG_DIR}" \
RUN_NAME="${RUN_NAME}_eval" \
NUM_SHARDS="${NUM_SHARDS}" \
GPU_LIST="${GPU_LIST}" \
bash scripts/eval_v4_5_decision_features_adapter.sh

SUMMARY_MD="${WORK_DIR}/summary.md" \
OPD_TRAIN_FILE="${OPD_TRAIN_FILE}" \
OPD_OUT_DIR="${OPD_OUT_DIR}" \
EVAL_OUT_DIR="${EVAL_OUT_DIR}" \
python - <<'PY'
import json
import os
from pathlib import Path

summary_md = Path(os.environ["SUMMARY_MD"])
train_file = Path(os.environ["OPD_TRAIN_FILE"])
model_dir = Path(os.environ["OPD_OUT_DIR"])
eval_dir = Path(os.environ["EVAL_OUT_DIR"])
metrics_path = eval_dir / "final_metrics.json"
data_summary = train_file.with_suffix(".summary.json")

metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
data = json.loads(data_summary.read_text(encoding="utf-8")) if data_summary.exists() else {}
summary_md.parent.mkdir(parents=True, exist_ok=True)
summary_md.write_text(
    "# V4.5 TiG OPD-lite Smoke\n\n"
    f"- train file: `{train_file}`\n"
    f"- adapter: `{model_dir}`\n"
    f"- eval dir: `{eval_dir}`\n"
    f"- rows: `{data.get('num_rows')}`\n"
    f"- student subset primary acc before OPD-lite: `{data.get('student_primary_accuracy_on_subset')}`\n"
    f"- test primary acc: `{metrics.get('primary_action_accuracy')}`\n"
    f"- test primary macro F1: `{metrics.get('primary_macro_f1')}`\n"
    f"- test action micro F1: `{metrics.get('action_micro_f1')}`\n"
    f"- test exact set: `{metrics.get('action_set_exact_match')}`\n",
    encoding="utf-8",
)
print(summary_md)
PY

echo "done: ${WORK_DIR}/summary.md"
