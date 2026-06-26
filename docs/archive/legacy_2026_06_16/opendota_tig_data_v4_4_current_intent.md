# OpenDota TiG V4.4 Current-Intent Dataset

Date: 2026-06-15

## Goal

Rebuild labels so the target action is explainable from current and recent visible state, instead of future-event backfill.

This is the main data correction after V4.3 clean showed that future-leak-free SFT remained weak.

## Builder

Script:

- `scripts/11_build_v4_4_current_intent.py`

Input:

- `data_tig/opendota_pro_200_tig_v4_3_clean_rich_state`

Output:

- `data_tig/opendota_pro_200_tig_v4_4_current_intent`

Rules use only:

- current building state
- current economy/xp advantage
- recent visible objectives
- recent teamfights
- recent kills
- recent ward/deward activity
- recent rune activity

Explicitly not used:

- `future_summary`
- original `label_evidence`
- original `all_label_candidates`
- any `future_*` label source

## Label Policy

Primary actions:

- core macro actions
- `Farm` fallback

`Vision` and `Rune` are secondary by default. They are not primary in the default V4.4 build, because the V4.3 audit showed they create noisy competition with core macro labels.

The builder writes `label_evidence_clean` and `all_clean_label_candidates` for audit, but those fields are not included in the prompt.

## Dataset Sizes

- `sft_train_positive.jsonl`: 4696
- `sft_train_balanced.jsonl`: 7200
- `sft_val_positive.jsonl`: 593
- `sft_test_positive.jsonl`: 1253

Balanced primary actions:

- 12 primary classes
- 600 samples per class
- no `Vision` or `Rune` primary

Test primary distribution:

- `Team Fight`: 424
- `Farm`: 190
- `Roshan`: 154
- `Defend Mid Tower`: 128
- `Defend Top Tower`: 66
- `Defend Bot Tower`: 65
- `Push Mid Tower`: 60
- `Pickoff`: 45
- `Push Top Tower`: 40
- `Push Bot Tower`: 29
- `Defend Barracks`: 27
- `Push Barracks`: 25

## Sanity Checks

Leak scan:

- prompt/messages/`tig_rich_state`: 0 hits for future metadata patterns

Target parse sanity:

- valid format rate: 1.0
- target exact match: 1.0

Token check with Qwen2.5-14B-Instruct chat template:

- train sample max: 2996
- val max: 2965
- test sample max: 3044
- no sample over 4096 tokens in checked rows

## Structured Baseline

Audit output:

- `outputs/audit/v4_4_current_intent_state_alignment/summary.json`

Primary action prediction:

| Model | Accuracy | Macro F1 | Weighted F1 |
| --- | ---: | ---: | ---: |
| Dummy most frequent | 0.021548 | 0.003516 | 0.000909 |
| Dummy stratified | 0.094972 | 0.073048 | 0.115851 |
| Logistic balanced | 0.778931 | 0.770204 | 0.780077 |
| Random forest balanced | 0.695930 | 0.718257 | 0.681418 |

Family prediction:

| Model | Accuracy | Macro F1 | Weighted F1 |
| --- | ---: | ---: | ---: |
| Dummy most frequent | 0.228252 | 0.061945 | 0.084834 |
| Dummy stratified | 0.149242 | 0.119508 | 0.137730 |
| Logistic balanced | 0.801277 | 0.793932 | 0.801962 |
| Random forest balanced | 0.826816 | 0.836083 | 0.826606 |

Interpretation:

- V4.4 labels are strongly predictable from current visible state.
- This is a major improvement over V4.3 clean audit, where random forest primary accuracy was 0.224262.
- The task is now much closer to TiG's input-label alignment.

## Next Step

Run model baselines in this order:

1. Qwen2.5-14B-Instruct base on V4.4 current-intent test.
2. Small LoRA SFT on V4.4 current-intent balanced train.
3. Full LoRA SFT if the small run improves over base.

Expected outcome:

- Base may still be weak because it has not learned the deterministic label policy.
- SFT should improve substantially if the prompt exposes the relevant structured state clearly enough.

## Base Qwen2.5-14B-Instruct Evaluation

Output:

- `outputs/eval/v4_4_current_intent_base_qwen25_14b/final_metrics.json`
- `outputs/eval/v4_4_current_intent_base_qwen25_14b/final_predictions.jsonl`

Metrics:

- valid format rate: 0.950519
- primary action accuracy: 0.176377
- primary macro F1: 0.144819
- action set exact match: 0.047885
- action micro F1: 0.316867
- action macro F1: 0.235646

Compared with V4.3 clean base:

- primary action accuracy: 0.069433 -> 0.176377
- action micro F1: 0.172947 -> 0.316867
- action macro F1: 0.095841 -> 0.235646

The raw base model's prediction distribution remains nearly unchanged from V4.3, so this gain mostly reflects improved label-state alignment rather than the base model learning the new rule policy. This makes SFT the next useful test.

## Full LoRA SFT Evaluation

Training output:

- `outputs/sft/qwen25_14b_tig_v4_4_current_intent_lora`

Training setup:

- base model: `Qwen2.5-14B-Instruct`
- train file: `sft_train_balanced.jsonl`
- eval file: `sft_val_positive.jsonl`
- epochs: 1
- effective batch size: 32
- max sequence length: 4096
- LoRA rank: 16
- final train loss: 0.389250
- eval loss at step 100: 0.344208
- eval loss at step 200: 0.340486

Final test output:

- `outputs/eval/v4_4_current_intent_sft/final_metrics.json`
- `outputs/eval/v4_4_current_intent_sft/final_predictions.jsonl`
- `outputs/eval/v4_4_current_intent_sft/final_confusion.csv`

Metrics:

- valid format rate: 1.000000
- primary action accuracy: 0.714286
- primary macro F1: 0.711299
- action set exact match: 0.535515
- action micro F1: 0.758253
- action macro F1: 0.685281

Comparison:

| Run | Primary Acc | Primary Macro F1 | Exact Set | Action Micro F1 | Action Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| V4.3 clean SFT | 0.126895 | 0.106286 | 0.065443 | 0.263636 | 0.153524 |
| V4.4 base Qwen2.5-14B | 0.176377 | 0.144819 | 0.047885 | 0.316867 | 0.235646 |
| V4.4 current-intent SFT | 0.714286 | 0.711299 | 0.535515 | 0.758253 | 0.685281 |

Interpretation:

- V4.4 SFT closes most of the gap between the raw LLM baseline and the structured-state logistic baseline.
- This strongly supports the diagnosis that the earlier bottleneck was label-state alignment, not simply model capacity.
- The model learns the current-intent label policy once the labels are explainable from visible state.

Remaining errors:

- `Farm` is often predicted as `Pickoff`: 56 cases.
- `Team Fight` recall is still limited: 271/424 correct, with errors spread across defend/push/Roshan actions.
- `Pickoff` precision is low: 30 true positives, 63 false positives.
- Lane-specific push/defend actions are much improved but still cross-confuse, especially bot/mid and objective-adjacent cases.

Next useful improvements:

1. Add explicit visible decision features to the prompt, not label evidence, for recent fight density, recent death count, enemy proximity proxy, and objective pressure.
2. Shorten or structure `teacher_think` so evaluation generation is faster and the model spends less capacity on verbose prose.
3. Add a targeted relabel/audit pass for `Farm` vs `Pickoff` and `Team Fight` vs objective pressure.
4. Run an answer-only or short-think SFT ablation to test whether the reasoning text is helping accuracy or mostly adding latency.
