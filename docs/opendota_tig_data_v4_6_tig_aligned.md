# OpenDota TiG V4.6 TiG-Aligned Dataset

Last updated: 2026-06-18 UTC

## Purpose

V4.6 is the next main data line. It keeps the useful part of V4.5, namely current/recent visible-state labels, but removes the strongest prompt-side rule hints so the setup is closer to the original TiG paper.

V4.5 should be treated as a semantic decision-feature upper bound. V4.6 is intended to be the fairer TiG-aligned setting.

## Why This Is Needed

The original TiG paper gives the model:

- current visible game-state JSON
- finite macro-action space
- instructions to reason and output an action

Its example state includes game facts such as kills, dragons, towers, player level/gold/items, and alive status. It does not show fields like:

```text
suggested_action_if_strong = Defend Mid Tower
boundary_rules = ...
decision_hints = ...
```

V4.5 includes explicit `decision_features`, and some of them are very close to the label policy. This makes SFT much easier because the model can learn a rule-feature-to-action mapping instead of inferring the macro decision from game facts.

## Data Policy

Source:

```text
data_tig/opendota_pro_200_tig_v4_5_decision_features
```

Output:

```text
data_tig/opendota_pro_200_tig_v4_6_tig_aligned
```

Keep:

- V4.5 primary and secondary action labels
- current/recent visible-state facts
- economy, XP, farm, hero, tower, barracks, Roshan, kill, vision, and rune summaries
- finite action candidates
- train/val/test split and match-level separation

Remove or weaken from the prompt:

- `decision_features.boundary_rules`
- `decision_hints`
- `suggested_action_if_strong`
- prompt-visible action-name hints inside derived decision features
- label evidence and candidate-label metadata

Allowed derived facts:

- numeric or categorical state facts such as recent kill counts, tower losses, resource deltas, current Roshan timing facts
- neutral status words such as `ahead`, `behind`, `contested`, `recent_kill_count`

Disallowed prompt shortcuts:

- any field that directly says the target action name
- any field that encodes the label policy as a rule
- future-derived label evidence

## Build Status

Builder:

```text
scripts/13_build_v4_6_tig_aligned.py
```

Build log:

```text
outputs/logs/build_v4_6_tig_aligned.log
```

Build completed on 2026-06-17 UTC.

## Splits

V4.6 should preserve V4.5 row counts unless the audit finds a problem:

```text
sft_train.jsonl           6660
sft_train_balanced.jsonl  7200
sft_train_positive.jsonl  4696
sft_val.jsonl              852
sft_val_positive.jsonl     593
sft_test.jsonl            1798
sft_test_positive.jsonl   1253
```

## Required Audits

Before training:

- no `sample_id` overlap across train/val/test
- no `match_id` overlap across train/val/test
- no prompt hash overlap across train/val/test
- no prompt-visible `label_evidence`, `all_clean_label_candidates`, `future_summary`, or `suggested_action_if_strong`
- inspect several prompts manually for action-name shortcuts

Completed audit:

```text
forbidden prompt hits: 0 for all checked patterns and splits
train_positive vs val_positive:  sample_id=0, match_id=0, prompt_hash=0
train_positive vs test_positive: sample_id=0, match_id=0, prompt_hash=0
train_balanced vs val_positive:  sample_id=0, match_id=0, prompt_hash=0
train_balanced vs test_positive: sample_id=0, match_id=0, prompt_hash=0
val_positive vs test_positive:   sample_id=0, match_id=0, prompt_hash=0
```

Manual prompt inspection confirms that V4.6 removes the V4.5 shortcuts:

```text
removed: decision_features
removed: decision_hints
removed: boundary_rules
removed: suggested_action_if_strong
removed: label evidence and candidate-label metadata
```

The prompt still contains finite action candidates, as in TiG, and neutral game-state facts such as scoreboard, lane pressure status, building losses, recent kills/objectives, vision/rune events, and Roshan counts.

## First Experiments

Do not start with OPD. Run:

1. `Qwen2.5-14B` base evaluation
2. `Qwen2.5-14B + SFT`
3. Decide whether to run mixed-reward GRPO after base/SFT metrics are known

Scripts:

```text
scripts/run_v4_6_tig_aligned_base_eval.sh
scripts/run_v4_6_tig_aligned_sft.sh
scripts/run_v4_6_tig_aligned_sft_eval.sh
scripts/run_v4_6_tig_aligned_grpo.sh
scripts/run_v4_6_tig_aligned_grpo_sweep.sh
scripts/eval_v4_6_tig_aligned_adapter.sh
```

Current run:

```text
base eval status: complete
base eval output: outputs/eval/v4_6_tig_aligned/base_qwen25_14b
SFT status: complete
SFT output: outputs/sft/qwen25_14b_tig_v4_6_tig_aligned_lora
SFT eval output: outputs/eval/v4_6_tig_aligned/sft_qwen25_14b
GRPO sweep tmux session: v46_tig_aligned_grpo_sweep
GRPO outputs:
  outputs/grpo/qwen25_14b_tig_v4_6_tig_aligned_base_grpo_360
  outputs/grpo/qwen25_14b_tig_v4_6_tig_aligned_sft_grpo_480
  outputs/grpo/qwen25_14b_tig_v4_6_tig_aligned_sft_grpo_600
```

GRPO sweep behavior:

```text
tmux session: v46_tig_aligned_grpo_sweep
behavior: train base GRPO 360, SFT+GRPO 480, SFT+GRPO 600 in parallel -> evaluate all three -> write summary
summary output: outputs/eval/v4_6_tig_aligned/summary.md
```

Current completed results:

| Run | Primary Acc | Macro F1 | Exact Set | Action Micro F1 | Action Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-14B | 0.172386 | 0.184931 | 0.071030 | 0.371463 | 0.261804 |
| Qwen2.5-14B + SFT | 0.585794 | 0.626548 | 0.397446 | 0.674293 | 0.611619 |
| Qwen2.5-14B + GRPO 360 | 0.214685 | 0.200693 | 0.173184 | 0.502147 | 0.275430 |
| Qwen2.5-14B + SFT + GRPO 480 | 0.549880 | 0.570583 | 0.412610 | 0.683726 | 0.577902 |
| Qwen2.5-14B + SFT + GRPO 600 | 0.584996 | 0.630999 | 0.446927 | 0.702647 | 0.627110 |
| SFT + GRPO 600 + Team-Fight reward 120 | 0.434956 | 0.520254 | 0.337590 | 0.628242 | 0.530690 |
| SFT + GRPO 600 + token OPD 20 | 0.565842 | 0.620196 | 0.436552 | 0.690603 | 0.619722 |
| SFT + GRPO 600 + hard-error OPD-lite 40 | 0.612131 | 0.646901 | 0.468476 | 0.715461 | 0.641755 |
| SFT + GRPO 600 + random-800 OPD-lite 40 | 0.619314 | 0.656903 | 0.474860 | 0.720706 | 0.653353 |
| SFT + GRPO 600 + random-1600 OPD-lite 40 | 0.626496 | 0.660664 | 0.480447 | 0.721971 | 0.653406 |
| SFT + GRPO 600 + random-800 OPD-lite 80 | 0.648843 | 0.677363 | 0.488428 | 0.728169 | 0.672604 |
| SFT + GRPO 600 + hard-error OPD-lite 80 | 0.616919 | 0.646446 | 0.472466 | 0.716989 | 0.649215 |

Interpretation so far:

- V4.6 base is much weaker than V4.5 base (`0.172386` vs `0.527534` primary accuracy), which is expected after removing prompt-visible decision shortcuts.
- SFT improves primary accuracy to `0.585794` and valid-format rate to `1.0`.
- SFT's largest visible weakness is `Team Fight` recall: many target `Team Fight` rows are predicted as tower push/defense actions.
- V4.6 mixed-reward GRPO sweep completed.
- Best V4.6 checkpoint so far: `SFT + GRPO 600 ckpt360`.
- Team-Fight recall-shaped GRPO smoke completed and should not be scaled. It reduced primary accuracy to `0.434956` and Team Fight recall to `0.005115`.
- Raw token-level OPD from `SFT + GRPO 600` completed and should not be scaled as-is. It regressed primary accuracy and action-set metrics.
- Hard-error correction OPD-lite from `SFT + GRPO 600` completed and was the first positive OPD result. It selected 800 correction rows from 3114 train hard errors and improved primary acc to `0.612131`, exact set to `0.468476`, and action micro F1 to `0.715461`.
- Random corrected continuation is currently stronger than hard-error filtering. `random-800 OPD-lite 80` is the current best V4.6 run: primary acc `0.648843`, exact set `0.488428`, action micro F1 `0.728169`, and Team Fight recall `0.360614`.

## V4.6 Hard-Error OPD-lite

Script:

```text
scripts/run_v4_6_hard_error_correction_opd_lite_smoke.sh
scripts/build_v4_6_hard_error_corrections.py
```

Start adapter:

```text
outputs/grpo/qwen25_14b_tig_v4_6_tig_aligned_sft_grpo_600
```

Data and outputs:

```text
train predictions: outputs/opd/v4_6_hard_error_correction_opd_lite_smoke/student_train_predictions/student_predictions.jsonl
hard-error data: data_tig/opendota_pro_200_tig_v4_6_hard_error_opd/hard_error_corrections_800.jsonl
all hard errors: data_tig/opendota_pro_200_tig_v4_6_hard_error_opd/hard_error_corrections_all.jsonl
adapter: outputs/opd/qwen25_14b_tig_v4_6_hard_error_correction_opd_lite
eval: outputs/eval/v4_6_tig_aligned/sft_grpo_600_hard_error_opd_lite_40
summary: outputs/opd/v4_6_hard_error_correction_opd_lite_smoke/summary.md
```

Train prediction and selection summary:

```text
train rows: 7200
hard errors: 3114
selected correction rows: 800
train primary acc before correction: 0.750556
train exact set before correction: 0.567639
selected error types:
  primary_mismatch: 708
  set_mismatch: 799
  low_set_f1: 799
  teamfight_false_positive: 45
  teamfight_false_negative: 74
```

## V4.6 Random OPD-lite Scale Sweep

Current best V4.6 run:

```text
SFT + GRPO 600 + random-800 OPD-lite 80
primary acc: 0.648843
macro F1: 0.677363
exact set: 0.488428
action micro F1: 0.728169
action macro F1: 0.672604
Team Fight recall: 0.360614
```

Useful analysis outputs:

```text
scripts/summarize_v4_6_opd_results.py
outputs/eval/v4_6_tig_aligned/opd_result_summary.md
scripts/compare_v4_6_prediction_runs.py
outputs/eval/v4_6_tig_aligned/random_800_vs_sft_grpo_600_sample_compare.md
outputs/eval/v4_6_tig_aligned/random_1600_vs_sft_grpo_600_sample_compare.md
outputs/eval/v4_6_tig_aligned/random_1600_vs_random_800_sample_compare.md
outputs/eval/v4_6_tig_aligned/random_800_80_vs_sft_grpo_600_sample_compare.md
outputs/eval/v4_6_tig_aligned/random_800_80_vs_random_1600_40_sample_compare.md
```

Sample-level comparison of `random-800 OPD-lite 40` against `SFT + GRPO 600`:

```text
common test samples: 1253
net primary gain: +43
net exact-set gain: +35
primary wrong->right: 57
primary right->wrong: 14
Team Fight wrong->right: 22
Team Fight right->wrong: 1
main target-primary gains: Farm +28, Team Fight +21
main cost: Pickoff -5
```

Sample-level comparison of `random-1600 OPD-lite 40` against `SFT + GRPO 600`:

```text
common test samples: 1253
net primary gain: +52
net exact-set gain: +42
primary wrong->right: 66
primary right->wrong: 14
Team Fight wrong->right: 32
main target-primary gains: Team Fight +32, Farm +28
main cost: Pickoff -5
```

Sample-level comparison of `random-1600 OPD-lite 40` against `random-800 OPD-lite 40`:

```text
common test samples: 1253
net primary gain: +9
net exact-set gain: +7
primary wrong->right: 14
primary right->wrong: 5
Team Fight wrong->right: 11
main target-primary gain: Team Fight +11
```

Sample-level comparison of `random-800 OPD-lite 80` against `SFT + GRPO 600`:

```text
common test samples: 1253
net primary gain: +80
net exact-set gain: +52
primary wrong->right: 103
primary right->wrong: 23
Team Fight wrong->right: 62
Team Fight right->wrong: 3
main target-primary gains: Team Fight +59, Farm +32
main costs: Defend Mid Tower -7, Pickoff -5, Defend Top Tower -3
```

Sample-level comparison of `random-800 OPD-lite 80` against `random-1600 OPD-lite 40`:

```text
common test samples: 1253
net primary gain: +28
net exact-set gain: +10
primary wrong->right: 42
primary right->wrong: 14
Team Fight wrong->right: 32
Team Fight right->wrong: 5
main target-primary gain: Team Fight +27
main cost: Defend Mid Tower -5
```

Active background sweep:

```text
tmux session: v46_random_opd_scale_sweep
script: scripts/run_v4_6_random_opd_scale_sweep.sh
case 1: random_1600_opd_lite_40 complete
case 2: random_800_opd_lite_80 complete
```

Conclusion from this sweep: more optimizer steps on the 800-row random correction set helped more than doubling random correction rows at 40 steps.

## Final Holdout Audit

Strict unused-match holdout construction was added on 2026-06-18:

```text
script: scripts/build_v4_6_final_holdout.py
strict output: data_tig/opendota_pro_200_tig_v4_6_final_holdout_strict
relaxed output: data_tig/opendota_pro_200_tig_v4_6_relaxed_holdout
```

The script selects `match_id` values absent from V4.6 `sft_train.jsonl`, `sft_val.jsonl`, and `sft_test.jsonl`, then rebuilds rows through the same deterministic chain:

```text
06_build_tig_style_samples_v4.build_split/annotate_samples
09_build_v4_3_tig_rich_state.transform_row
12_build_v4_5_decision_features.transform_row
13_build_v4_6_tig_aligned.transform_row
```

Strict result:

```text
manifest matches: 200
V4.6 used match_ids: 168
unused manifest matches: 32
kept by strict V4 quality gate: 0
positive rows: 0
```

This means the current raw pool has no remaining unused high-quality match under the same quality gate as the main V4.6 data.

Relaxed pressure-test result:

```text
allow_medium_matches: true
kept unused matches: 14
positive rows: 596
unique match_ids: 14
match_id overlap with V4.6 train/val/test: 0
sample_id overlap with V4.6 train/val/test: 0
```

The relaxed set should be reported as a medium-quality unseen-match stress test, not as the official main test set.

Relaxed holdout eval:

```text
script: scripts/run_v4_6_relaxed_holdout_eval.sh
runs: base, SFT, SFT+GRPO600, random-800 OPD-lite 80
summary: outputs/eval/v4_6_tig_aligned/relaxed_holdout/summary.md
status: complete, exitcode 0
```

| Run | Primary Acc | Macro F1 | Exact Set | Action Micro F1 | Action Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| base | 0.125839 | 0.147361 | 0.052013 | 0.322034 | 0.209940 |
| SFT | 0.609060 | 0.593023 | 0.401007 | 0.684045 | 0.569136 |
| SFT + GRPO 600 | 0.614094 | 0.613765 | 0.453020 | 0.709871 | 0.594647 |
| SFT + GRPO 600 + random-800 OPD-lite 80 | 0.635906 | 0.623399 | 0.461409 | 0.711894 | 0.611870 |

Interpretation: the relaxed unseen-match pressure test is not an official replacement for the main strict V4.6 test, but it supports the same model ordering. The OPD-lite 80 adapter does not look like a pure test-set artifact.

## New Strict Final Holdout

Started on 2026-06-18:

```text
tmux session: v46_new_strict_holdout_pipeline
script: scripts/run_v4_6_new_strict_holdout_pipeline.sh
raw output: data_opendota/opendota_pro_final_holdout_20260618
strict V4.6 output: data_tig/opendota_pro_final_holdout_v4_6_strict_20260618
eval output: outputs/eval/v4_6_tig_aligned/final_holdout_20260618
```

Current generated data:

```text
target fetched matches: 80
manifest matches: 80
strict kept matches: 74
strict dropped matches: 6
strict positive rows: 2815
match_id overlap with V4.6 train/val/test: 0
sample_id overlap with V4.6 train/val/test: 0
```

The four-model eval is now running in the same tmux session:

```text
base
SFT
SFT + GRPO 600
SFT + GRPO 600 + random-800 OPD-lite 80
```

Expected interpretation:

- if V4.6 SFT drops substantially from V4.5 but remains above V4.4, the data line is likely a better TiG-aligned compromise
- if V4.6 remains near V4.5, inspect prompts again for hidden action shortcuts
- if V4.6 collapses to V4.3-like behavior, the prompt facts are too weak and need neutral state enrichment rather than action-rule hints
