# OpenDota TiG V4.3 Clean Rich-State Experiment

Date: 2026-06-15

## Motivation

The first V4.3 rich-state run produced near-perfect test metrics, but the prompt builder leaked label metadata derived from future windows:

- `all_label_candidates`
- `label_evidence`
- `future_summary`
- `future_*` candidate sources such as `future_teamfight`, `future_building_kill`, `future_roshan`

Those results are diagnostic only and should not be used as a valid TiG-aligned result.

## Clean Data

Builder:

- `scripts/09_build_v4_3_tig_rich_state.py`

Input:

- `data_tig/opendota_pro_200_tig_v4_1_semantic`

Output:

- `data_tig/opendota_pro_200_tig_v4_3_clean_rich_state`

Clean changes:

- Prompt-side `tig_rich_state` uses only visible current and historical state.
- Assistant `<think>` uses current/historical state summaries only.
- Future label metadata fields are removed from output rows.
- Label relabeling remains metadata for target construction, not prompt input.

Leak scan:

- `future_`, `relabel_candidates`, `label_evidence`, `all_label_candidates`, `future_summary`: 0 hits in train/val/test prompts, messages, and `tig_rich_state`.
- Top-level `future_summary`, `label_evidence`, `all_label_candidates`: removed from clean JSONL rows.

Dataset sizes:

- `sft_train_balanced.jsonl`: 8400
- `sft_train_positive.jsonl`: 4696
- `sft_val_positive.jsonl`: 593
- `sft_test_positive.jsonl`: 1253

Token check with Qwen2.5-14B-Instruct chat template:

- train sample max: 2948
- val max: 2945
- test sample max: 3046
- `max_seq_length=4096` is sufficient.

## Training

Model:

- `/j02054/workspace/yangyi/ckpts/Qwen2.5-14B-Instruct`

Output:

- `outputs/sft/qwen25_14b_tig_v4_3_clean_rich_state_lora`

Command summary:

- 8 GPU torchrun
- LoRA SFT
- 1 epoch
- train file: `sft_train_balanced.jsonl`
- eval file: `sft_val_positive.jsonl`
- max sequence length: 4096
- global batch: 32
- learning rate: `2e-4`

Training results:

- steps: 263
- train runtime: 1877.82s
- train loss: 0.377259
- eval loss at step 100: 0.341830
- eval loss at step 200: 0.337450

## Final Test Evaluation

Predictions:

- `outputs/eval/v4_3_clean_rich_state/final_predictions.jsonl`

Metrics:

- `outputs/eval/v4_3_clean_rich_state/final_metrics.json`

Test set:

- `sft_test_positive.jsonl`
- rows: 1253

Metrics:

- valid format rate: 1.000000
- primary action accuracy: 0.126895
- primary macro F1: 0.106286
- action set exact match: 0.065443
- action micro precision: 0.284150
- action micro recall: 0.245885
- action micro F1: 0.263636
- action macro F1: 0.153524

## Base Qwen2.5-14B-Instruct Baseline

To measure whether SFT improves over the raw instruction model, the same clean test prompts were evaluated with `/j02054/workspace/yangyi/ckpts/Qwen2.5-14B-Instruct` and no LoRA adapter.

Predictions:

- `outputs/eval/v4_3_clean_base_qwen25_14b/final_predictions.jsonl`

Metrics:

- `outputs/eval/v4_3_clean_base_qwen25_14b/final_metrics.json`

Metrics:

- valid format rate: 0.950519
- primary action accuracy: 0.069433
- primary macro F1: 0.042351
- action set exact match: 0.011173
- action micro precision: 0.153519
- action micro recall: 0.198005
- action micro F1: 0.172947
- action macro F1: 0.095841

Compared with base Qwen2.5-14B-Instruct, clean SFT improves format following and action accuracy:

- primary action accuracy: 0.069433 -> 0.126895
- primary macro F1: 0.042351 -> 0.106286
- action set exact match: 0.011173 -> 0.065443
- action micro F1: 0.172947 -> 0.263636
- action macro F1: 0.095841 -> 0.153524

## Observations

The clean result is close to V4.1/V4-level performance and far below the leaked V4.3 result. This confirms that the previous near-perfect score came from future-information leakage rather than better semantic understanding.

The model keeps valid output format, but primary predictions are poorly calibrated:

- It almost never predicts `Team Fight`, `Vision`, `Farm`, or `Pickoff` as primary.
- It overpredicts tower and barracks actions, especially `Defend Top Tower`, `Defend Barracks`, `Push Barracks`, `Push Mid Tower`, and `Push Top Tower`.
- Set-level `Vision` is much better than primary `Vision`, because it is often learned as a secondary action.
- Base Qwen2.5-14B-Instruct has broader action coverage, but weaker formatting and much lower exact action alignment; it often emits long free-form reasoning and sometimes malformed closing tags.

## Next Recommendations

1. Do not scale free-form LLM semantic enrichment yet. V4.2-mini and V4.3 clean both suggest the bottleneck is label-state alignment, not just richer wording.
2. Build a no-leak deterministic state-to-label rule audit: for each action, list the visible state conditions that should support it, then compare against current relabeled targets.
3. Split primary action learning from secondary support actions. Treat `Vision` and possibly `Rune` as auxiliary heads or secondary labels instead of competing with core macro primaries.
4. Add explicit current-window features for `Team Fight`, `Pickoff`, and `Farm`; clean state currently does not give enough separable evidence for those frequent labels.
5. After labels/state are better aligned, run TiG-style GRPO with binary action reward on top of the clean SFT model.
