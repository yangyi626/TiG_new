#!/usr/bin/env bash
set -euo pipefail

cd /j02054/workspace/yangyi/TiG_new

TEST_FILE=${TEST_FILE:-data_tig/opendota_pro_200_tig_v4_6_relaxed_holdout/sft_final_holdout_positive.jsonl}
GPU_LIST=${GPU_LIST:-0,1,2,3,4,5,6,7}
NUM_SHARDS=${NUM_SHARDS:-8}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-192}
LOG_DIR=${LOG_DIR:-outputs/logs/v4_6_relaxed_holdout}
ROOT_OUT=${ROOT_OUT:-outputs/eval/v4_6_tig_aligned/relaxed_holdout}
MODEL_PATH=${MODEL_PATH:-/j02054/workspace/yangyi/ckpts/Qwen2.5-14B-Instruct}
SUMMARY_TITLE=${SUMMARY_TITLE:-Relaxed Holdout Eval}
SUMMARY_FILE_LABEL=${SUMMARY_FILE_LABEL:-${TEST_FILE}}
RUN_PREFIX=${RUN_PREFIX:-v4_6_relaxed_holdout}

mkdir -p "${ROOT_OUT}" "${LOG_DIR}"

run_eval() {
  local name="$1"
  local adapter_path="$2"
  local out_dir="${ROOT_OUT}/${name}"
  local run_name="${RUN_PREFIX}_${name}"

  ADAPTER_PATH="${adapter_path}" \
  MODEL_PATH="${MODEL_PATH}" \
  TEST_FILE="${TEST_FILE}" \
  OUT_DIR="${out_dir}" \
  LOG_DIR="${LOG_DIR}" \
  RUN_NAME="${run_name}" \
  NUM_SHARDS="${NUM_SHARDS}" \
  GPU_LIST="${GPU_LIST}" \
  MAX_NEW_TOKENS="${MAX_NEW_TOKENS}" \
  bash scripts/eval_v4_6_tig_aligned_adapter.sh
}

run_eval base ""
run_eval sft_qwen25_14b "outputs/sft/qwen25_14b_tig_v4_6_tig_aligned_lora"
run_eval sft_grpo_600 "outputs/grpo/qwen25_14b_tig_v4_6_tig_aligned_sft_grpo_600"
run_eval random_800_opd_lite_80 "outputs/opd/qwen25_14b_tig_v4_6_random_800_opd_lite_80"

python - <<'PY'
import json
import os
from pathlib import Path

root = Path(os.environ["ROOT_OUT"])
summary_title = os.environ["SUMMARY_TITLE"]
summary_file_label = os.environ["SUMMARY_FILE_LABEL"]
runs = [
    ("base", root / "base" / "final_metrics.json"),
    ("sft_qwen25_14b", root / "sft_qwen25_14b" / "final_metrics.json"),
    ("sft_grpo_600", root / "sft_grpo_600" / "final_metrics.json"),
    ("random_800_opd_lite_80", root / "random_800_opd_lite_80" / "final_metrics.json"),
]

def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))

rows = [(name, load(path)) for name, path in runs]
base = rows[0][1]

def metric(m, key):
    return m.get(key)

md = [
    f"# {summary_title}",
    "",
    f"- samples: `{base.get('num_rows')}`",
    f"- file: `{summary_file_label}`",
    "",
    "| Run | Primary Acc | Macro F1 | Exact Set | Action Micro F1 | Action Macro F1 | Delta vs Base Acc |",
    "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
]
for name, metrics in rows:
    md.append(
        "| {} | {:.6f} | {:.6f} | {:.6f} | {:.6f} | {:.6f} | {:+.6f} |".format(
            name,
            float(metric(metrics, "primary_action_accuracy") or 0.0),
            float(metric(metrics, "primary_macro_f1") or 0.0),
            float(metric(metrics, "action_set_exact_match") or 0.0),
            float(metric(metrics, "action_micro_f1") or 0.0),
            float(metric(metrics, "action_macro_f1") or 0.0),
            float(metric(metrics, "primary_action_accuracy") or 0.0) - float(metric(base, "primary_action_accuracy") or 0.0),
        )
    )

out_md = root / "summary.md"
out_json = root / "summary.json"
payload = {
    "file": summary_file_label,
    "samples": base.get("num_rows"),
    "runs": {name: metrics for name, metrics in rows},
}
out_md.write_text("\n".join(md).rstrip() + "\n", encoding="utf-8")
out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(out_md)
print(out_json)
PY
