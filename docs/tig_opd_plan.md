# TiG OPD Plan

Last updated: 2026-06-18 UTC

## Goal

Add an OPD-style stage after the current SFT/GRPO line, using OpenClaw-RL's idea of teacher-only hindsight. V4.5 OPD was mostly a plumbing/prototype line. The active OPD direction is now V4.6 random corrected continuation, because raw token-level OPD from the best V4.6 checkpoint regressed while OPD-lite improved all main test metrics, and random correction rows outperformed hard-error filtering.

## Alignment With OpenClaw OPD

OpenClaw OPD uses a teacher that sees extra hindsight while the student only sees the normal observation. The teacher then provides a better token-level target for the same student rollout.

OpenClaw has two paths:

- default `Token-Level OPD`: `A_t = log pi_teacher(a_t | s + hint) - log pi_student(a_t | s)`, then PPO-style clipped policy loss
- optional `Top-K Logits Distillation`: reverse KL on teacher top-k plus tail mass

For TiG, use the default token-level OPD first. Do not use the top-k path until the default version has a clean smoke result.

The TiG adaptation keeps that separation:

- student input: the original V4.5 game-state prompt only
- teacher-side hindsight: gold action, label evidence, boundary features, candidate labels, and the current student prediction
- token target: the exact sampled student response tokens, scored by the teacher under the hindsight prompt

The true token-level implementation is:

```text
1. sample a response from the current student on the original prompt
2. compute old student logprob for each sampled response token
3. build teacher-only hindsight from gold label/evidence/features plus the sampled prediction
4. compute teacher logprob on the same response tokens under prompt+hindsight
5. set per-token advantage = teacher_logprob - old_student_logprob
6. update the student with PPO clipped policy loss on the original prompt
```

The first runnable version is named `OPD-lite` because it is a hindsight distillation bridge, not yet full token-level KL with teacher top-k logits. It is useful as a fast check before wiring the heavier two-model OPD objective.

## Completed Smoke

Start adapter:

```text
outputs/grpo/qwen25_14b_tig_v4_5_decision_features_sft_grpo_480/checkpoint-360
```

Why this checkpoint: it has the best completed action micro F1 and exact action-set match, so it is the best base for an action-boundary OPD test.

Pipeline:

1. build a balanced 500-row train subset from V4.5
2. generate student rollouts with the start adapter
3. build hindsight OPD-lite train rows
4. continue LoRA training for 40 steps
5. evaluate on the unchanged V4.5 positive test set

Result:

| Run | Primary Acc | Macro F1 | Exact Set | Action Micro F1 | Action Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| start adapter: SFT + GRPO 480 ckpt360 | 0.922586 | 0.890104 | 0.890662 | 0.948562 | 0.898636 |
| OPD-lite from 480 ckpt360 | 0.861133 | 0.830896 | 0.790902 | 0.894243 | 0.839493 |

The smoke completed successfully with exit code `0`, but it regressed the test set. The most visible issue is that the teacher-style target changed generation behavior: valid format dropped to `0.981644`, and the model became more willing to emit verbose/invalid reasoning or over-shift primary action boundaries.

Run script:

```bash
bash scripts/run_v4_5_tig_opd_lite_smoke.sh
```

Expected outputs:

```text
data_tig/opendota_pro_200_tig_v4_5_opd/seed_train_500.jsonl
data_tig/opendota_pro_200_tig_v4_5_opd/opd_hindsight_train_500.jsonl
outputs/opd/qwen25_14b_tig_v4_5_opd_lite_from_480ckpt360
outputs/eval/qwen25_14b_tig_v4_5_opd_lite_from_480ckpt360/final_metrics.json
outputs/opd/v4_5_tig_opd_lite_smoke/summary.md
```

## Next Full OPD Step

Do not blindly scale OPD-lite. The next faithful OpenClaw-style version has been added:

```text
training/train_token_opd_lora.py
scripts/run_v4_5_tig_token_opd_smoke.sh
```

Default smoke:

```bash
tmux new-session -d -s v45_tig_token_opd_smoke 'cd /j02054/workspace/yangyi/TiG_new && bash scripts/run_v4_5_tig_token_opd_smoke.sh'
```

It starts from:

```text
outputs/grpo/qwen25_14b_tig_v4_5_decision_features_sft_grpo_480/checkpoint-360
```

Expected outputs:

```text
outputs/opd/qwen25_14b_tig_v4_5_token_opd_from_480ckpt360_smoke
outputs/eval/qwen25_14b_tig_v4_5_token_opd_from_480ckpt360_smoke/final_metrics.json
outputs/opd/v4_5_tig_token_opd_smoke/summary.md
```

Completed result:

| Run | Primary Acc | Macro F1 | Exact Set | Action Micro F1 | Action Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| start adapter: SFT + GRPO 480 ckpt360 | 0.922586 | 0.890104 | 0.890662 | 0.948562 | 0.898636 |
| true token-level OPD 20 from 480 ckpt360 | 0.922586 | 0.887969 | 0.896249 | 0.949372 | 0.900810 |

The smoke did not improve primary accuracy, but it slightly improved exact action-set match, action micro F1, and action macro F1. Training logs showed consistently negative mean token advantages, so the signal should be treated as weak/calibration-sensitive.

The next faithful OpenClaw-style version should watch:

- average `teacher_lp_mean - old_lp_mean`
- positive advantage fraction
- rollout valid-format rate
- test exact-set and action micro F1 against `SFT + GRPO 480 ckpt360`
- one ablation without hindsight if the true OPD smoke looks positive

Most useful next ablations:

- answer-span-only OPD: compute/update only tokens inside `<answer>...</answer>`
- calibrated OPD: subtract a no-hindsight teacher logprob baseline before forming the advantage
- normalized OPD: normalize advantages across a mini-batch or response span before PPO loss

## Answer-Span OPD Smoke

Added:

```text
scripts/run_v4_5_tig_token_opd_answer_smoke.sh
```

Default command:

```bash
tmux new-session -d -s v45_tig_token_opd_answer_smoke 'cd /j02054/workspace/yangyi/TiG_new && bash scripts/run_v4_5_tig_token_opd_answer_smoke.sh'
```

This reuses `training/train_token_opd_lora.py` with:

```text
--loss_span answer
--answer_mask_fallback none
```

The smoke completed and evaluated on the unchanged V4.5 positive test set.

| Run | Primary Acc | Macro F1 | Exact Set | Action Micro F1 | Action Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| start adapter: SFT + GRPO 480 ckpt360 | 0.922586 | 0.890104 | 0.890662 | 0.948562 | 0.898636 |
| all-response token-level OPD 20 from 480 ckpt360 | 0.922586 | 0.887969 | 0.896249 | 0.949372 | 0.900810 |
| answer-span token-level OPD 20 from 480 ckpt360 | 0.920990 | 0.887554 | 0.888268 | 0.947501 | 0.896820 |

Train logs confirmed the answer mask was active: `tokens` dropped from roughly `75` in all-response OPD to roughly `4.5-6.75`. However, answer-token logprob gaps were near zero, so this ablation was too saturated to learn much.

Interpretation:

- all-response OPD has a weak but nonzero signal because `<think>` style and boundary wording still vary
- answer-only OPD targets the exact action words, which the current SFT+GRPO adapter already predicts with near-certainty on most sampled rollouts
- therefore answer-only is clean but too sparse/saturated in this setup, and should not be scaled as the next main OPD experiment

Next design should be calibrated OPD:

```text
adv_t =
  [log pi_teacher(a_t | s + hindsight) - log pi_teacher(a_t | s)]
  - optional small baseline/normalization
```

This measures the marginal value of hindsight instead of absolute teacher-vs-student confidence. It should reduce the "teacher changed prompt so likelihood shifted down" issue seen in all-response OPD, while keeping signal on nontrivial boundary tokens.

## Calibrated OPD Smoke

Added:

```text
scripts/run_v4_5_tig_token_opd_calibrated_smoke.sh
```

Default command:

```bash
tmux new-session -d -s v45_tig_token_opd_calibrated_smoke 'cd /j02054/workspace/yangyi/TiG_new; bash scripts/run_v4_5_tig_token_opd_calibrated_smoke.sh > outputs/logs/v45_tig_token_opd_calibrated_smoke.console.log 2>&1; echo $? > outputs/logs/v45_tig_token_opd_calibrated_smoke.exitcode'
```

This reuses `training/train_token_opd_lora.py` with:

```text
--advantage_mode teacher_delta
--loss_span all
```

Advantage definition:

```text
adv_t =
  log p_teacher(a_t | s + hindsight)
- log p_teacher(a_t | s)
```

Completed outputs:

```text
outputs/opd/qwen25_14b_tig_v4_5_token_opd_calibrated_from_480ckpt360_smoke
outputs/eval/qwen25_14b_tig_v4_5_token_opd_calibrated_from_480ckpt360_smoke/final_metrics.json
outputs/opd/v4_5_tig_token_opd_calibrated_smoke/summary.md
```

Monitor with:

```bash
tmux ls
tail -n 80 outputs/logs/v45_tig_token_opd_calibrated_smoke.console.log
tail -n 80 outputs/logs/v4_5_tig_token_opd_calibrated_smoke_train.log
```

Completed result:

| Run | Primary Acc | Macro F1 | Exact Set | Action Micro F1 | Action Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| start adapter: SFT + GRPO 480 ckpt360 | 0.922586 | 0.890104 | 0.890662 | 0.948562 | 0.898636 |
| all-response token-level OPD 20 from 480 ckpt360 | 0.922586 | 0.887969 | 0.896249 | 0.949372 | 0.900810 |
| calibrated token-level OPD 20 from 480 ckpt360 | 0.913009 | 0.876198 | 0.881883 | 0.943697 | 0.890113 |

The raw calibrated run regressed. Training stayed mostly negative through step 20:

```text
adv_mean=-0.102337
adv_pos_frac=0.157292
teacher_delta_lp_mean=-0.273707
```

Interpretation:

- plain teacher likelihood matched old student likelihood, as expected because both use the same adapter on the original prompt
- adding hindsight still lowered likelihood for many sampled response tokens
- the issue is therefore not only cross-model student-vs-teacher calibration; the teacher-only hindsight prompt itself shifts the distribution away from the original generated response

Do not scale raw calibrated OPD as-is. If continuing OPD, prefer a narrower objective that preserves the sampled response style, for example boundary-token/span selection plus normalized advantages, or a teacher target that rewrites only the decision evidence rather than appending a large hindsight block.

## V4.6 OPD Results

Start adapter:

```text
outputs/grpo/qwen25_14b_tig_v4_6_tig_aligned_sft_grpo_600
```

Raw token-level OPD from this adapter is negative:

| Run | Primary Acc | Macro F1 | Exact Set | Action Micro F1 | Action Macro F1 | Team Fight Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| start adapter: SFT + GRPO 600 | 0.584996 | 0.630999 | 0.446927 | 0.702647 | 0.627110 | 0.209719 |
| token-level OPD 20 | 0.565842 | 0.620196 | 0.436552 | 0.690603 | 0.619722 | 0.161125 |

Hard-error correction OPD-lite is positive, but the random-control ablation is stronger:

| Run | Primary Acc | Macro F1 | Exact Set | Action Micro F1 | Action Macro F1 | Team Fight Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| start adapter: SFT + GRPO 600 | 0.584996 | 0.630999 | 0.446927 | 0.702647 | 0.627110 | 0.209719 |
| hard-error OPD-lite 40 | 0.612131 | 0.646901 | 0.468476 | 0.715461 | 0.641755 | 0.217391 |
| random-800 OPD-lite 40 | 0.619314 | 0.656903 | 0.474860 | 0.720706 | 0.653353 | 0.263427 |
| random-1600 OPD-lite 40 | 0.626496 | 0.660664 | 0.480447 | 0.721971 | 0.653406 | 0.291560 |
| random-800 OPD-lite 80 | 0.648843 | 0.677363 | 0.488428 | 0.728169 | 0.672604 | 0.360614 |
| hard-error OPD-lite 80 | 0.616919 | 0.646446 | 0.472466 | 0.716989 | 0.649215 | 0.237852 |

Pipeline:

```text
1. generate train predictions from SFT+GRPO 600
2. detect hard errors from parsed actions
3. select 800 correction rows balanced by gold primary action and error priority
4. continue LoRA training for 40 steps on corrected gold targets
5. evaluate on unchanged V4.6 positive test set
```

Data summary:

```text
train rows: 7200
hard errors: 3114
selected rows: 800
train primary acc before correction: 0.750556
train exact set before correction: 0.567639
selected primary_mismatch: 708
selected teamfight_false_negative: 74
selected teamfight_false_positive: 45
```

Outputs:

```text
scripts/build_v4_6_hard_error_corrections.py
scripts/run_v4_6_hard_error_correction_opd_lite_smoke.sh
data_tig/opendota_pro_200_tig_v4_6_hard_error_opd/hard_error_corrections_800.jsonl
outputs/opd/qwen25_14b_tig_v4_6_hard_error_correction_opd_lite
outputs/eval/v4_6_tig_aligned/sft_grpo_600_hard_error_opd_lite_40/final_metrics.json
outputs/opd/v4_6_hard_error_correction_opd_lite_smoke/summary.md
```

Interpretation:

- hard-error filtering is not the only useful part; random corrected continuation is currently better
- random-800 selected fewer primary mismatches than hard-error-800 but preserved more of the original train distribution
- the short corrected-target continuation may be repairing answer style/action-set calibration after GRPO
- sample-level comparison against `SFT + GRPO 600` shows `random-800 OPD-lite 40` gives net `+43` primary-correct samples and net `+35` exact-set samples
- the largest net target-primary gains are `Farm +28` and `Team Fight +21`; the visible cost is `Pickoff -5`
- scaling random correction rows to 1600 gives the current best V4.6 result: primary acc `0.626496`, exact set `0.480447`, action micro F1 `0.721971`, Team Fight recall `0.291560`
- compared with `random-800 OPD-lite 40`, `random-1600 OPD-lite 40` adds net `+9` primary-correct samples and `+7` exact-set samples, mainly through `Team Fight +11`
- increasing random-800 training to 80 steps gives the new best V4.6 result: primary acc `0.648843`, exact set `0.488428`, action micro F1 `0.728169`, Team Fight recall `0.360614`
- compared with `random-1600 OPD-lite 40`, `random-800 OPD-lite 80` adds net `+28` primary-correct samples and `+10` exact-set samples, mainly through `Team Fight +27`

Next ablations:

- `random-1600 OPD-lite 40`: complete; scaling by data size is positive
- `random-800 OPD-lite 80`: complete; scaling optimizer steps is stronger in this sweep
- pre/post error analysis between `SFT+GRPO600` and `hard-error OPD-lite40`

Current live artifacts:

```text
relaxed holdout script: scripts/run_v4_6_relaxed_holdout_eval.sh
relaxed holdout summary: outputs/eval/v4_6_tig_aligned/relaxed_holdout/summary.md
summary script: scripts/summarize_v4_6_opd_results.py
sample compare script: scripts/compare_v4_6_prediction_runs.py
error slice script: scripts/analyze_v4_6_error_slices.py
sample report: outputs/eval/v4_6_tig_aligned/random_800_vs_sft_grpo_600_sample_compare.md
scale report: outputs/eval/v4_6_tig_aligned/random_1600_vs_random_800_sample_compare.md
best report: outputs/eval/v4_6_tig_aligned/random_800_80_vs_sft_grpo_600_sample_compare.md
best error slices: outputs/eval/v4_6_tig_aligned/random_800_opd_lite_80_error_slices.md
```

Latest OPD interpretation:

- `random-800 OPD-lite 80` improves the main V4.6 test mostly by repairing `Team Fight` and `Farm`.
- Detailed target-primary slices show `Team Fight +59` and `Farm +32` net primary-correct samples versus `SFT+GRPO600`.
- The main visible costs are `Defend Mid Tower -7`, `Pickoff -5`, and `Defend Top Tower -3`.
- The relaxed unseen-match pressure test is complete and preserves the same ordering: `random-800 OPD-lite 80` remains best with primary acc `0.635906`, exact set `0.461409`, and action micro F1 `0.711894`.
- The new strict final holdout also preserves the same ordering: `random-800 OPD-lite 80` reaches primary acc `0.642984`, exact set `0.519361`, and action micro F1 `0.745922`.
- Final report should call the best method `OPD-lite corrected continuation` or `OpenClaw-inspired OPD-lite`.
- The small true token-level OPD appendix from the best OPD-lite adapter is complete. It reaches primary acc `0.633393`, exact set `0.515098`, action micro F1 `0.743825`, and action macro F1 `0.638294` on the new strict final holdout.
- Compared with the starting best OPD-lite adapter on the same strict holdout (`0.642984` primary acc, `0.519361` exact set, `0.745922` action micro F1), token-level OPD regresses slightly. Treat it as an exploratory appendix/negative result, not as the main OPD claim.
