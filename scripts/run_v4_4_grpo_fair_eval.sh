#!/usr/bin/env bash
set -euo pipefail

cd /j02054/workspace/yangyi/TiG_new

MODEL_PATH=${MODEL_PATH:-/j02054/workspace/yangyi/ckpts/Qwen2.5-14B-Instruct}
VAL_FILE=${VAL_FILE:-data_tig/opendota_pro_200_tig_v4_4_current_intent/sft_val_positive.jsonl}
TEST_FILE=${TEST_FILE:-data_tig/opendota_pro_200_tig_v4_4_current_intent/sft_test_positive.jsonl}
OUT_ROOT=${OUT_ROOT:-outputs/eval/v4_4_current_intent_grpo_fair}
LOG_DIR=${LOG_DIR:-outputs/logs}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-256}

SFT_ADAPTER=${SFT_ADAPTER:-outputs/sft/qwen25_14b_tig_v4_4_current_intent_lora}
GRPO_ROOT=${GRPO_ROOT:-outputs/grpo/qwen25_14b_tig_v4_4_current_intent_lora_grpo}

mkdir -p "${OUT_ROOT}" "${LOG_DIR}"

run_eval() {
  local name="$1"
  local adapter="$2"
  local input_file="$3"
  local out_dir="$4"
  local gpu_csv="$5"

  mkdir -p "${out_dir}"
  rm -f "${out_dir}"/predictions_shard*.jsonl \
    "${out_dir}/predictions.jsonl" \
    "${out_dir}/metrics.json" \
    "${out_dir}/confusion.csv"

  IFS=',' read -r -a gpus <<< "${gpu_csv}"
  local num_shards="${#gpus[@]}"
  local pids=()

  for shard_id in "${!gpus[@]}"; do
    local gpu="${gpus[$shard_id]}"
    CUDA_VISIBLE_DEVICES="${gpu}" python training/generate_predictions.py \
      --model_name_or_path "${MODEL_PATH}" \
      --adapter_path "${adapter}" \
      --input_file "${input_file}" \
      --output_file "${out_dir}/predictions_shard${shard_id}.jsonl" \
      --num_shards "${num_shards}" \
      --shard_id "${shard_id}" \
      --max_new_tokens "${MAX_NEW_TOKENS}" \
      --bf16 \
      > "${LOG_DIR}/v4_4_grpo_fair_${name}_shard${shard_id}.log" 2>&1 &
    pids+=("$!")
  done

  for pid in "${pids[@]}"; do
    wait "${pid}"
  done

  OUT_DIR="${out_dir}" NUM_SHARDS="${num_shards}" python - <<'PY'
import os
from pathlib import Path

out_dir = Path(os.environ["OUT_DIR"])
num_shards = int(os.environ["NUM_SHARDS"])
out = out_dir / "predictions.jsonl"
with out.open("w", encoding="utf-8") as w:
    for shard_id in range(num_shards):
        shard = out_dir / f"predictions_shard{shard_id}.jsonl"
        if not shard.exists():
            raise SystemExit(f"missing shard output: {shard}")
        with shard.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    w.write(line)
print(out)
PY

  python training/evaluate_actions.py \
    --predictions "${out_dir}/predictions.jsonl" \
    --action_space configs/action_space_opendota_v2.yaml \
    --output "${out_dir}/metrics.json" \
    --confusion_csv "${out_dir}/confusion.csv" \
    > "${LOG_DIR}/v4_4_grpo_fair_${name}_metrics.log" 2>&1
}

echo "[stage] val sweep wave 1"
run_eval "val_sft" "${SFT_ADAPTER}" "${VAL_FILE}" "${OUT_ROOT}/val_sft" "0,1,2,3" &
run_eval "val_grpo_ckpt20" "${GRPO_ROOT}/checkpoint-20" "${VAL_FILE}" "${OUT_ROOT}/val_grpo_ckpt20" "4,5,6,7" &
wait

echo "[stage] val sweep wave 2"
run_eval "val_grpo_ckpt40" "${GRPO_ROOT}/checkpoint-40" "${VAL_FILE}" "${OUT_ROOT}/val_grpo_ckpt40" "0,1,2,3" &
run_eval "val_grpo_ckpt60" "${GRPO_ROOT}/checkpoint-60" "${VAL_FILE}" "${OUT_ROOT}/val_grpo_ckpt60" "4,5,6,7" &
wait

echo "[stage] val sweep wave 3"
run_eval "val_grpo_ckpt80" "${GRPO_ROOT}/checkpoint-80" "${VAL_FILE}" "${OUT_ROOT}/val_grpo_ckpt80" "0,1,2,3" &
run_eval "val_grpo_final" "${GRPO_ROOT}" "${VAL_FILE}" "${OUT_ROOT}/val_grpo_final" "4,5,6,7" &
wait

echo "[stage] summarize val"
python - <<'PY'
import json
from pathlib import Path

root = Path("outputs/eval/v4_4_current_intent_grpo_fair")
rows = []
for metrics_path in sorted(root.glob("val_*/metrics.json")):
    name = metrics_path.parent.name
    metrics = json.loads(metrics_path.read_text())
    rows.append({
        "name": name,
        "num_rows": metrics.get("num_rows"),
        "valid_format_rate": metrics.get("valid_format_rate"),
        "primary_action_accuracy": metrics.get("primary_action_accuracy"),
        "primary_macro_f1": metrics.get("primary_macro_f1"),
        "action_set_exact_match": metrics.get("action_set_exact_match"),
        "action_micro_f1": metrics.get("action_micro_f1"),
        "action_macro_f1": metrics.get("action_macro_f1"),
    })

def key(row):
    return (
        row["primary_action_accuracy"] or 0,
        row["primary_macro_f1"] or 0,
        row["action_micro_f1"] or 0,
    )

grpo_rows = [row for row in rows if row["name"].startswith("val_grpo")]
best = max(grpo_rows, key=key)
(root / "val_summary.json").write_text(json.dumps({
    "rows": rows,
    "best_grpo": best,
}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
(root / "best_grpo_name.txt").write_text(best["name"].replace("val_", ""), encoding="utf-8")

with (root / "val_summary.md").open("w", encoding="utf-8") as f:
    f.write("# V4.4 GRPO Fair Val Sweep\n\n")
    f.write("| Run | Rows | Format | Primary Acc | Primary Macro F1 | Exact Set | Action Micro F1 | Action Macro F1 |\n")
    f.write("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n")
    for row in sorted(rows, key=key, reverse=True):
        f.write(
            f"| {row['name']} | {row['num_rows']} | {row['valid_format_rate']:.6f} | "
            f"{row['primary_action_accuracy']:.6f} | {row['primary_macro_f1']:.6f} | "
            f"{row['action_set_exact_match']:.6f} | {row['action_micro_f1']:.6f} | "
            f"{row['action_macro_f1']:.6f} |\n"
        )
    f.write(f"\nBest GRPO by val primary accuracy: `{best['name']}`\n")

print(json.dumps({"best_grpo": best, "num_rows": len(rows)}, ensure_ascii=False, indent=2))
PY

best_name="$(cat "${OUT_ROOT}/best_grpo_name.txt")"
case "${best_name}" in
  grpo_ckpt20) best_adapter="${GRPO_ROOT}/checkpoint-20" ;;
  grpo_ckpt40) best_adapter="${GRPO_ROOT}/checkpoint-40" ;;
  grpo_ckpt60) best_adapter="${GRPO_ROOT}/checkpoint-60" ;;
  grpo_ckpt80) best_adapter="${GRPO_ROOT}/checkpoint-80" ;;
  grpo_final) best_adapter="${GRPO_ROOT}" ;;
  *) echo "unknown best checkpoint: ${best_name}" >&2; exit 1 ;;
esac

echo "[stage] test best ${best_name}"
run_eval "test_${best_name}" "${best_adapter}" "${TEST_FILE}" "${OUT_ROOT}/test_${best_name}" "0,1,2,3,4,5,6,7"

echo "[stage] final summary"
BEST_NAME="${best_name}" python - <<'PY'
import json
import os
from pathlib import Path

root = Path("outputs/eval/v4_4_current_intent_grpo_fair")
best_name = os.environ["BEST_NAME"]
test_metrics = json.loads((root / f"test_{best_name}" / "metrics.json").read_text())
sft_test = json.loads(Path("outputs/eval/v4_4_current_intent_sft/final_metrics.json").read_text())
base_test = json.loads(Path("outputs/eval/v4_4_current_intent_base_qwen25_14b/final_metrics.json").read_text())

summary = {
    "best_grpo_name": best_name,
    "base_test": {k: base_test.get(k) for k in [
        "num_rows", "valid_format_rate", "primary_action_accuracy", "primary_macro_f1",
        "action_set_exact_match", "action_micro_f1", "action_macro_f1"
    ]},
    "sft_test": {k: sft_test.get(k) for k in [
        "num_rows", "valid_format_rate", "primary_action_accuracy", "primary_macro_f1",
        "action_set_exact_match", "action_micro_f1", "action_macro_f1"
    ]},
    "best_grpo_test": {k: test_metrics.get(k) for k in [
        "num_rows", "valid_format_rate", "primary_action_accuracy", "primary_macro_f1",
        "action_set_exact_match", "action_micro_f1", "action_macro_f1"
    ]},
}
(root / "final_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

with (root / "final_summary.md").open("w", encoding="utf-8") as f:
    f.write("# V4.4 GRPO Fair Test Summary\n\n")
    f.write(f"Best GRPO checkpoint selected by val: `{best_name}`\n\n")
    f.write("| Run | Rows | Format | Primary Acc | Primary Macro F1 | Exact Set | Action Micro F1 | Action Macro F1 |\n")
    f.write("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n")
    for name, metrics in [("base_test", base_test), ("sft_test", sft_test), (f"{best_name}_test", test_metrics)]:
        f.write(
            f"| {name} | {metrics['num_rows']} | {metrics['valid_format_rate']:.6f} | "
            f"{metrics['primary_action_accuracy']:.6f} | {metrics['primary_macro_f1']:.6f} | "
            f"{metrics['action_set_exact_match']:.6f} | {metrics['action_micro_f1']:.6f} | "
            f"{metrics['action_macro_f1']:.6f} |\n"
        )

print(json.dumps(summary, ensure_ascii=False, indent=2))
PY

echo "[done] ${OUT_ROOT}"
