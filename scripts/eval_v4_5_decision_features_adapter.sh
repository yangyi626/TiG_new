#!/usr/bin/env bash
set -euo pipefail

cd /j02054/workspace/yangyi/TiG_new

MODEL_PATH=${MODEL_PATH:-/j02054/workspace/yangyi/ckpts/Qwen2.5-14B-Instruct}
ADAPTER_PATH=${ADAPTER_PATH:-}
INPUT_FILE=${INPUT_FILE:-data_tig/opendota_pro_200_tig_v4_5_decision_features/sft_test_positive.jsonl}
OUT_DIR=${OUT_DIR:?OUT_DIR is required}
LOG_DIR=${LOG_DIR:-outputs/logs}
RUN_NAME=${RUN_NAME:-$(basename "${OUT_DIR}")}
NUM_SHARDS=${NUM_SHARDS:-8}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-192}
GPU_LIST=${GPU_LIST:-0,1,2,3,4,5,6,7}

mkdir -p "${OUT_DIR}" "${LOG_DIR}"
rm -f "${OUT_DIR}"/final_predictions_shard*.jsonl \
  "${OUT_DIR}/final_predictions.jsonl" \
  "${OUT_DIR}/final_metrics.json" \
  "${OUT_DIR}/final_confusion.csv"

IFS=',' read -r -a gpus <<< "${GPU_LIST}"
if [[ "${#gpus[@]}" -lt "${NUM_SHARDS}" ]]; then
  echo "GPU_LIST must contain at least NUM_SHARDS entries" >&2
  exit 1
fi

for shard_id in $(seq 0 $((NUM_SHARDS - 1))); do
  cmd=(
    python -u training/generate_predictions.py
    --model_name_or_path "${MODEL_PATH}"
    --input_file "${INPUT_FILE}"
    --output_file "${OUT_DIR}/final_predictions_shard${shard_id}.jsonl"
    --num_shards "${NUM_SHARDS}"
    --shard_id "${shard_id}"
    --max_new_tokens "${MAX_NEW_TOKENS}"
    --bf16
  )
  if [[ -n "${ADAPTER_PATH}" ]]; then
    cmd+=(--adapter_path "${ADAPTER_PATH}")
  fi
  PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES="${gpus[$shard_id]}" "${cmd[@]}" \
    > "${LOG_DIR}/${RUN_NAME}_shard${shard_id}.log" 2>&1 &
done

wait

OUT_DIR="${OUT_DIR}" NUM_SHARDS="${NUM_SHARDS}" python - <<'PY'
import os
from pathlib import Path

out_dir = Path(os.environ["OUT_DIR"])
num_shards = int(os.environ["NUM_SHARDS"])
out = out_dir / "final_predictions.jsonl"
with out.open("w", encoding="utf-8") as w:
    for shard_id in range(num_shards):
        shard = out_dir / f"final_predictions_shard{shard_id}.jsonl"
        if not shard.exists():
            raise SystemExit(f"missing shard output: {shard}")
        with shard.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    w.write(line)
print(out)
PY

python training/evaluate_actions.py \
  --predictions "${OUT_DIR}/final_predictions.jsonl" \
  --action_space configs/action_space_opendota_v2.yaml \
  --output "${OUT_DIR}/final_metrics.json" \
  --confusion_csv "${OUT_DIR}/final_confusion.csv" \
  > "${LOG_DIR}/${RUN_NAME}_metrics.log" 2>&1
