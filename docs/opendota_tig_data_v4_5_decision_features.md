# OpenDota TiG V4.5 Decision Features Dataset

Date: 2026-06-16

## Goal

V4.5 returns to the SFT path after the V4.4 result and fixes two remaining data issues:

- prompt-side state did not make action boundaries explicit enough
- several label boundaries were too easy to confuse, especially `Farm` vs `Pickoff` and `Team Fight` vs tower/Roshan pressure

The dataset keeps TiG-style input/output:

- input: current visible game state JSON plus finite action candidates
- output: concise `<think>...</think>` plus `<answer>...</answer>`

## Builder

Script:

- `scripts/12_build_v4_5_decision_features.py`

Input:

- `data_tig/opendota_pro_200_tig_v4_3_clean_rich_state`

Output:

- `data_tig/opendota_pro_200_tig_v4_5_decision_features`

## Prompt Changes

V4.5 adds a prompt-visible `decision_features` block:

- `fight_signal`: recent completed fights, observed 45s kill clusters, traded kills
- `pickoff_signal`: whether the 45s isolated-kill rule is satisfied or which conditions block it
- `objective_pressure`: lane/base pressure and Roshan window signals
- `farm_signal`: resource-growth fallback signal
- `boundary_rules`: explicit rules for Team Fight, Pickoff, Farm, and objective overlap

Important anti-leak change:

- prompt-visible teamfight summaries only include completed teamfights whose `end <= current time`
- future teamfight final deaths/end time are not used as prompt features

## Label Boundary Changes

Compared with V4.4:

- `Pickoff` now requires a strict 45-second isolated team-kill window:
  team kills in `[1,2]`, enemy kills `0`, no meaningful objective in 60s, no completed teamfight in 60s.
- `Team Fight` uses completed current fights or observed 45-second kill clusters.
- speculative `Roshan` windows have lower priority than strong current fight signals.
- lane pressure thresholds are slightly stricter to reduce tower-vs-fight ambiguity.

## Dataset Sizes

- `sft_train_positive.jsonl`: 4696
- `sft_train_balanced.jsonl`: 7200
- `sft_val_positive.jsonl`: 593
- `sft_test_positive.jsonl`: 1253

Balanced train:

- 12 primary classes
- 600 samples per primary class

Test primary distribution:

- `Team Fight`: 391
- `Farm`: 206
- `Defend Mid Tower`: 160
- `Push Mid Tower`: 81
- `Roshan`: 76
- `Defend Top Tower`: 74
- `Defend Bot Tower`: 74
- `Pickoff`: 56
- `Push Top Tower`: 48
- `Push Bot Tower`: 35
- `Defend Barracks`: 27
- `Push Barracks`: 25

## Sanity Checks

Target parse sanity:

- rows: 1253
- valid format rate: 1.0
- primary accuracy against target text: 1.0
- exact action-set match: 1.0

Token check with Qwen2.5-14B-Instruct chat template, first 512 rows per file:

- `train_balanced` median: 3088
- `train_balanced` p95: 3556
- `train_balanced` max: 3806
- over 4096: 0

## Structured Baseline

Audit output:

- `outputs/audit/v4_5_decision_features_state_alignment/summary.json`

Primary action prediction:

| Model | Accuracy | Macro F1 | Weighted F1 |
| --- | ---: | ---: | ---: |
| Dummy most frequent | 0.021548 | 0.003516 | 0.000909 |
| Dummy stratified | 0.084597 | 0.067942 | 0.100480 |
| Logistic balanced | 0.749401 | 0.721372 | 0.753355 |
| Random forest balanced | 0.632083 | 0.670059 | 0.591071 |

Family prediction:

| Model | Accuracy | Macro F1 | Weighted F1 |
| --- | ---: | ---: | ---: |
| Logistic balanced | 0.777334 | 0.758742 | 0.779433 |
| Random forest balanced | 0.799681 | 0.799622 | 0.802412 |

Interpretation:

- V4.5 is slightly harder than V4.4 for shallow structured models because prompt-visible future teamfight summaries were removed.
- It is cleaner for SFT because the model no longer sees teamfight facts that were not known at current time.
- The key test is whether explicit prompt boundary features reduce SFT confusion without relying on future-like state.

## Completed Run

SFT script:

- `scripts/run_v4_5_decision_features_sft.sh`

Training output:

- `outputs/sft/qwen25_14b_tig_v4_5_decision_features_lora`

Log:

- `outputs/logs/qwen25_14b_tig_v4_5_decision_features_lora_train.log`

Training metrics:

- final train loss: 0.315628
- eval loss at step 100: 0.255181
- eval loss at step 200: 0.250238

Final eval script:

- `scripts/run_v4_5_decision_features_final_eval.sh`

Final eval output:

- `outputs/eval/v4_5_decision_features_sft/final_metrics.json`
- `outputs/eval/v4_5_decision_features_sft/final_predictions.jsonl`
- `outputs/eval/v4_5_decision_features_sft/final_confusion.csv`

Final test metrics:

- rows: 1253
- valid format rate: 1.000000
- primary action accuracy: 0.928172
- primary macro F1: 0.912448
- action set exact match: 0.833998
- action micro F1: 0.933305
- action macro F1: 0.883925

Primary per-action highlights:

- `Team Fight`: F1 0.971429, support 391
- `Pickoff`: F1 0.972973, support 56
- `Farm`: F1 0.938462, support 206
- `Roshan`: F1 0.961538, support 76
- weakest major class: `Push Bot Tower`, F1 0.820513, support 35

Main remaining primary confusions:

- `Farm` predicted as lane/objective actions: 22 total cases, mostly `Defend Mid Tower` and push lanes
- `Team Fight` predicted as `Defend Mid Tower`: 10 cases
- `Defend Mid Tower` predicted as lane push/defense alternatives: 16 total errors
