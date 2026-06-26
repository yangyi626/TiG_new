#!/usr/bin/env bash
set -euo pipefail

cd /j02054/workspace/yangyi/TiG_new

RUN_TAG=${RUN_TAG:-20260618}
FETCH_DIR=${FETCH_DIR:-data_opendota/opendota_pro_final_holdout_${RUN_TAG}}
HOLDOUT_DIR=${HOLDOUT_DIR:-data_tig/opendota_pro_final_holdout_v4_6_strict_${RUN_TAG}}
EVAL_ROOT=${EVAL_ROOT:-outputs/eval/v4_6_tig_aligned/final_holdout_${RUN_TAG}}
LOG_DIR=${LOG_DIR:-outputs/logs/v4_6_final_holdout_${RUN_TAG}}
EXCLUDE_FILE=${EXCLUDE_FILE:-${FETCH_DIR}/exclude_match_ids.txt}

TARGET_MATCHES=${TARGET_MATCHES:-80}
CANDIDATE_MULTIPLIER=${CANDIDATE_MULTIPLIER:-12}
NUM_WORKERS=${NUM_WORKERS:-4}
SLEEP_SECONDS=${SLEEP_SECONDS:-0.25}
MIN_POSITIVE_ROWS=${MIN_POSITIVE_ROWS:-300}

GPU_LIST=${GPU_LIST:-0,1,2,3,4,5,6,7}
NUM_SHARDS=${NUM_SHARDS:-8}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-192}

mkdir -p "${FETCH_DIR}" "${LOG_DIR}"
export FETCH_DIR HOLDOUT_DIR EVAL_ROOT EXCLUDE_FILE

python - <<'PY'
import json
import os
from pathlib import Path

out = Path(os.environ["EXCLUDE_FILE"])
ids = set()
for path in [
    Path("data_opendota/opendota_pro_200/manifest.jsonl"),
    Path("data_tig/opendota_pro_200_tig_v4_6_tig_aligned/sft_train.jsonl"),
    Path("data_tig/opendota_pro_200_tig_v4_6_tig_aligned/sft_val.jsonl"),
    Path("data_tig/opendota_pro_200_tig_v4_6_tig_aligned/sft_test.jsonl"),
]:
    if not path.exists():
        continue
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if "match_id" in row:
                ids.add(int(row["match_id"]))

for raw in Path("data_opendota/opendota_pro_200/raw_matches").glob("*.json"):
    try:
        ids.add(int(raw.stem))
    except ValueError:
        pass

out.parent.mkdir(parents=True, exist_ok=True)
out.write_text("\n".join(str(x) for x in sorted(ids)) + "\n", encoding="utf-8")
print(f"wrote {len(ids)} excluded match_ids to {out}")
PY

python -u scripts/01_fetch_opendota_matches.py \
  --output_dir "${FETCH_DIR}" \
  --target_matches "${TARGET_MATCHES}" \
  --candidate_multiplier "${CANDIDATE_MULTIPLIER}" \
  --min_duration 1200 \
  --max_duration 3300 \
  --min_teamfights 4 \
  --min_objectives 10 \
  --num_workers "${NUM_WORKERS}" \
  --sleep_seconds "${SLEEP_SECONDS}" \
  --timeout 60 \
  --retries 3 \
  --exclude_match_ids_file "${EXCLUDE_FILE}" \
  --force

python -u scripts/build_v4_6_final_holdout.py \
  --raw_dataset_dir "${FETCH_DIR}" \
  --reference_v4_6_dir data_tig/opendota_pro_200_tig_v4_6_tig_aligned \
  --output_dir "${HOLDOUT_DIR}"

POSITIVE_FILE="${HOLDOUT_DIR}/sft_final_holdout_positive.jsonl"
positive_rows=$(wc -l < "${POSITIVE_FILE}")
echo "strict final holdout positive rows: ${positive_rows}"
if (( positive_rows < MIN_POSITIVE_ROWS )); then
  echo "Only ${positive_rows} strict positive rows; need at least ${MIN_POSITIVE_ROWS}. Stop before eval." >&2
  exit 20
fi

TEST_FILE="${POSITIVE_FILE}" \
ROOT_OUT="${EVAL_ROOT}" \
LOG_DIR="${LOG_DIR}/eval" \
RUN_PREFIX="v4_6_final_holdout_${RUN_TAG}" \
SUMMARY_TITLE="V4.6 New Strict Final Holdout Eval" \
SUMMARY_FILE_LABEL="${POSITIVE_FILE}" \
GPU_LIST="${GPU_LIST}" \
NUM_SHARDS="${NUM_SHARDS}" \
MAX_NEW_TOKENS="${MAX_NEW_TOKENS}" \
bash scripts/run_v4_6_relaxed_holdout_eval.sh

python - <<'PY'
import json
import os
from pathlib import Path

fetch_dir = Path(os.environ["FETCH_DIR"])
holdout_dir = Path(os.environ["HOLDOUT_DIR"])
eval_root = Path(os.environ["EVAL_ROOT"])
summary = {
    "fetch_dir": str(fetch_dir),
    "holdout_dir": str(holdout_dir),
    "eval_root": str(eval_root),
    "fetch_summary": json.loads((fetch_dir / "summary.json").read_text(encoding="utf-8")),
    "holdout_summary": json.loads((holdout_dir / "build_summary.json").read_text(encoding="utf-8")),
    "eval_summary": json.loads((eval_root / "summary.json").read_text(encoding="utf-8")),
}
out = eval_root / "pipeline_summary.json"
out.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(out)
PY
