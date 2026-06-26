# Current Status

Last updated: 2026-06-19 UTC

## Summary

The completed working line is V4.5 decision-feature data. It is TiG-style in format, but not a raw TiG reproduction: the prompt includes explicit current-state decision features to make label boundaries easier to infer. V4.5 should now be treated as a semantic-feature upper-bound experiment, not the main TiG-aligned result.

The next active direction is V4.6 TiG-aligned data. It keeps V4.5's current/recent visible-state label policy, but removes prompt-visible rule hints and action-suggesting decision features such as `boundary_rules`, `decision_hints`, and `suggested_action_if_strong`. The goal is to move back toward the original TiG setup: current game-state facts plus finite action candidates, with the model doing more of the decision reasoning itself.

On V4.6 TiG-aligned data, base, SFT, GRPO, raw token-level OPD, OPD-lite ablations, relaxed holdout, new strict final holdout, strict error analysis, and a small token-level OPD appendix are complete. SFT improves primary accuracy from `0.172386` to `0.585794` and action micro F1 from `0.371463` to `0.674293`, but it remains far below the V4.5 semantic-feature upper bound. The frozen best main line is `SFT + GRPO 600 + random-800 OPD-lite 80`.

On the older V4.5 line, `SFT + mixed-reward GRPO` improves over pure SFT. The best primary-accuracy checkpoint is `SFT + GRPO 600 ckpt360`, while the best action-set checkpoint is `SFT + GRPO 480 ckpt360`. A primary-only GRPO ablation is worse, so the mixed reward remains the better objective.

An OPD-lite smoke test from `SFT + GRPO 480 ckpt360` has completed. It used OpenClaw-style teacher-only hindsight at the data/target level first, before implementing full token-level OPD. The run was useful as an end-to-end pipeline check, but it regressed test metrics and should not be scaled as-is.

The repo now has a true token-level OPD implementation in `training/train_token_opd_lora.py`, plus smoke runners for all-response, answer-span-only, and calibrated updates. The all-response 20-step smoke from `SFT + GRPO 480 ckpt360` completed and slightly improved action-set metrics while leaving primary accuracy unchanged. The answer-span-only smoke and calibrated smoke both completed, but both underperformed the all-response run and the starting adapter on most metrics, so neither should be scaled as-is.

The V4.6 Team-Fight recall-shaped GRPO smoke from `SFT + GRPO 600` completed and should not be scaled: it sharply reduced primary accuracy and nearly eliminated Team Fight predictions.

The first useful V4.6 OPD result was `hard-error correction OPD-lite 40` from `SFT + GRPO 600`. Follow-up ablations showed that random corrected continuation is even better, so the improvement is not only from hard-error filtering. The current best run is `random-800 OPD-lite 80`, which improves primary accuracy to `0.648843`, exact set to `0.488428`, action micro F1 to `0.728169`, and Team Fight recall to `0.360614`. Sample-level comparison shows `random-800 OPD-lite 80` gives a net `+80` primary-correct samples over `SFT + GRPO 600`, mainly from `Team Fight` and `Farm`, with smaller costs on `Defend Mid Tower`, `Pickoff`, and some defense labels.

## Final Goal Status

The project has reached a strong final-evaluation milestone. The OPD framing decision is now resolved: the current best method should be reported as `OPD-lite corrected continuation` or `OpenClaw-inspired OPD-lite`, while true token-level OPD is kept as an appendix/negative result.

Completed:

- V4.6 TiG-aligned data line is built and audited.
- Fair V4.6 base, SFT, GRPO, token-OPD smoke, OPD-lite, and random-control ablations are complete.
- Current best V4.6 model is `SFT + GRPO 600 + random-800 OPD-lite 80`.
- Relaxed unseen-match pressure test preserves the same ordering: best OPD-lite remains ahead of `SFT+GRPO600`.
- New strict final holdout from freshly fetched OpenDota matches is built and evaluated. It also preserves the same ordering.
- Strict final holdout error analysis is complete.
- Token-level OPD appendix from the best OPD-lite adapter is complete and regresses slightly versus the starting best OPD-lite adapter.

Final framing decision:

- Freeze the current V4.6 experimental line as the main result.
- Report the best method honestly as `OPD-lite corrected continuation`, not as a final strong token-level OPD result.

The small token-level OPD appendix is useful as a faithful objective check, but it does not replace the main OPD-lite result.

Launched pipeline:

```text
tmux session: v46_new_strict_holdout_pipeline
script: scripts/run_v4_6_new_strict_holdout_pipeline.sh
console log: outputs/logs/v4_6_new_strict_holdout_pipeline.console.log
raw output: data_opendota/opendota_pro_final_holdout_20260618
strict V4.6 output: data_tig/opendota_pro_final_holdout_v4_6_strict_20260618
eval output: outputs/eval/v4_6_tig_aligned/final_holdout_20260618
target fetched matches: 80
strict eval gate: at least 300 positive rows
```

Final pipeline result:

```text
fetch complete: 80 manifest matches, 960 candidates scanned, 39 fetch/validation failures
strict holdout build complete: 74 kept matches, 6 dropped matches
strict positive rows: 2815
overlap with V4.6 train/val/test: match_id=0, sample_id=0
eval status: complete, exitcode 0
```

| Run | Primary Acc | Macro F1 | Exact Set | Action Micro F1 | Action Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| base | 0.141385 | 0.146924 | 0.057194 | 0.345775 | 0.220105 |
| SFT | 0.592895 | 0.620398 | 0.446181 | 0.703537 | 0.600292 |
| SFT + GRPO 600 | 0.595027 | 0.627832 | 0.492362 | 0.729223 | 0.609982 |
| SFT + GRPO 600 + random-800 OPD-lite 80 | 0.642984 | 0.661243 | 0.519361 | 0.745922 | 0.643323 |

## Active Background Sessions

V4.6 base evaluation, SFT evaluation, mixed-reward GRPO sweep, Team-Fight reward smoke, raw token-level OPD smoke, hard-error correction OPD-lite smoke, OPD-lite ablation sweep, relaxed holdout eval, new strict final holdout eval, strict error analysis, and token-level OPD appendix all completed.

Current active V4.6 experiment session: none. Useful verification commands:

```bash
cat outputs/logs/v4_6_token_opd_appendix.exitcode
cat outputs/opd/v4_6_token_opd_appendix_from_best_opdlite/summary.md
cat outputs/eval/v4_6_tig_aligned/final_holdout_20260618/token_opd_appendix_from_best_opdlite/final_metrics.json
```

The completed session `v46_new_strict_holdout_pipeline` ran sequentially:

```text
1. fetch new OpenDota pro matches into data_opendota/opendota_pro_final_holdout_20260618
2. build strict V4.6 final holdout into data_tig/opendota_pro_final_holdout_v4_6_strict_20260618
3. if strict positive rows >= 300, evaluate base, SFT, SFT+GRPO600, and random-800 OPD-lite 80
4. write summary to outputs/eval/v4_6_tig_aligned/final_holdout_20260618/summary.md
```

Frozen final summary:

```text
outputs/eval/v4_6_tig_aligned/final_experiment_summary.md
outputs/eval/v4_6_tig_aligned/final_experiment_summary.json
```

Strict final holdout error analysis:

```text
outputs/eval/v4_6_tig_aligned/final_holdout_20260618/random_800_opd_lite_80_error_slices.md
outputs/eval/v4_6_tig_aligned/final_holdout_20260618/random_800_opd_lite_80_error_slices.json
```

Main strict-holdout error movement:

```text
Team Fight: +89 net primary-correct samples, acc 0.236735 -> 0.357823
Farm: +82 net primary-correct samples, acc 0.358871 -> 0.524194
main costs: Pickoff -24, Defend Mid Tower -12, Defend Top Tower -6, Defend Bot Tower -6
```

Completed token-level OPD appendix:

```text
start adapter: outputs/opd/qwen25_14b_tig_v4_6_random_800_opd_lite_80
output adapter: outputs/opd/qwen25_14b_tig_v4_6_token_opd_appendix_from_best_opdlite
eval output: outputs/eval/v4_6_tig_aligned/final_holdout_20260618/token_opd_appendix_from_best_opdlite
train samples: 300
steps: 20
exitcode: 0
test file: data_tig/opendota_pro_final_holdout_v4_6_strict_20260618/sft_final_holdout_positive.jsonl
```

Strict final holdout metrics:

```text
starting best OPD-lite: primary=0.642984, macro=0.661243, exact=0.519361, action_micro=0.745922, action_macro=0.643323
token-level OPD appendix: primary=0.633393, macro=0.654108, exact=0.515098, action_micro=0.743825, action_macro=0.638294
Team Fight recall after token-level OPD appendix: 0.319728
```

Interpretation: faithful token-level OPD from the best OPD-lite adapter is slightly worse than the starting adapter on this strict final holdout, so it should be reported as an exploratory appendix/negative result.

The OPD-lite smoke, true all-response token-level OPD smoke, answer-span-only token-level OPD smoke, and calibrated token-level OPD smoke all completed on the older V4.5 line.

Check status with:

```bash
tmux ls
tail -n 80 outputs/logs/v4_6_hard_error_correction_opd_lite_smoke.console.log
cat outputs/logs/v4_6_hard_error_correction_opd_lite_smoke.exitcode
cat outputs/opd/v4_6_hard_error_correction_opd_lite_smoke/summary.md
cat outputs/eval/v4_6_tig_aligned/sft_grpo_600_hard_error_opd_lite_40/final_metrics.json
cat outputs/eval/v4_6_tig_aligned/summary.md
cat outputs/eval/v4_6_tig_aligned/base_qwen25_14b/final_metrics.json
cat outputs/eval/v4_6_tig_aligned/sft_qwen25_14b/final_metrics.json
tail -n 80 outputs/logs/v45_tig_token_opd_calibrated_smoke.console.log
tail -n 80 outputs/logs/v4_5_tig_token_opd_calibrated_smoke_train.log
cat outputs/opd/v4_5_tig_token_opd_calibrated_smoke/summary.md
cat outputs/eval/qwen25_14b_tig_v4_5_token_opd_calibrated_from_480ckpt360_smoke/final_metrics.json
tail -n 80 outputs/logs/v4_5_tig_token_opd_answer_smoke_train.log
cat outputs/opd/v4_5_tig_token_opd_answer_smoke/summary.md
cat outputs/eval/qwen25_14b_tig_v4_5_token_opd_answer_from_480ckpt360_smoke/final_metrics.json
tail -n 80 outputs/logs/v4_5_tig_token_opd_smoke_train.log
cat outputs/opd/v4_5_tig_token_opd_smoke/summary.md
cat outputs/eval/qwen25_14b_tig_v4_5_token_opd_from_480ckpt360_smoke/final_metrics.json
cat outputs/opd/v4_5_tig_opd_lite_smoke/summary.md
cat outputs/eval/qwen25_14b_tig_v4_5_opd_lite_from_480ckpt360/final_metrics.json
```

## Dataset

- path: `data_tig/opendota_pro_200_tig_v4_5_decision_features`
- train balanced: `7200`
- train positive: `4696`
- val positive: `593`
- test positive: `1253`
- action space: `configs/action_space_opendota_v2.yaml`

Planned V4.6 path:

- path: `data_tig/opendota_pro_200_tig_v4_6_tig_aligned`
- source labels: V4.5 current/recent visible-state labels
- prompt: TiG-aligned game-state facts, finite action candidates, no explicit action-suggesting decision features
- build status: complete
- audit: forbidden prompt hits `0`; train/val/test `sample_id`, `match_id`, and prompt-hash overlaps all `0`
- base eval: complete
- SFT eval: complete
- active training: none
- completed recent sessions: `v46_hard_error_opd_lite`, `v46_opd_ablation_sweep`

## Current Results

V4.6 TiG-aligned:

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

V4.5 semantic-feature upper bound:

| Run | Primary Acc | Macro F1 | Exact Set | Action Micro F1 | Action Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-14B | 0.527534 | 0.349639 | 0.118915 | 0.437211 | 0.340604 |
| Qwen2.5-14B + SFT | 0.919393 | 0.891767 | 0.752594 | 0.907208 | 0.871683 |
| Qwen2.5-14B + GRPO 360 final | 0.583400 | 0.396192 | 0.377494 | 0.671980 | 0.406252 |
| SFT + GRPO 480 ckpt240 | 0.927374 | 0.889276 | 0.878691 | 0.946546 | 0.890871 |
| SFT + GRPO 480 ckpt360 | 0.922586 | 0.890104 | 0.890662 | 0.948562 | 0.898636 |
| SFT + GRPO 600 ckpt360 | 0.932961 | 0.906426 | 0.826018 | 0.936271 | 0.873908 |
| SFT + primary-only GRPO 120 | 0.908220 | 0.883024 | 0.177973 | 0.676580 | 0.739769 |
| OPD-lite from SFT+GRPO 480 ckpt360 | 0.861133 | 0.830896 | 0.790902 | 0.894243 | 0.839493 |
| true token-level OPD 20 from SFT+GRPO 480 ckpt360 | 0.922586 | 0.887969 | 0.896249 | 0.949372 | 0.900810 |
| answer-span token-level OPD 20 from SFT+GRPO 480 ckpt360 | 0.920990 | 0.887554 | 0.888268 | 0.947501 | 0.896820 |
| calibrated token-level OPD 20 from SFT+GRPO 480 ckpt360 | 0.913009 | 0.876198 | 0.881883 | 0.943697 | 0.890113 |

Best current checkpoints:

- best primary accuracy: `SFT + GRPO 600 ckpt360`, `0.932961`
- best action micro F1: `true token-level OPD 20 from SFT+GRPO 480 ckpt360`, `0.949372`
- best exact action-set match: `true token-level OPD 20 from SFT+GRPO 480 ckpt360`, `0.896249`

## GRPO Reward Notes

The active GRPO objective uses `reward_mode=mixed`:

```text
reward =
  1.0 * primary_correct
+ 0.6 * action_set_f1
+ 0.2 * valid_format
- 0.2 * too_many_actions
- 0.2 * unknown_actions
```

The primary-only ablation was:

```text
reward = 1.0 if valid_format and primary_correct else 0.0
```

Primary-only did not improve primary accuracy and severely damaged action-set metrics, so it should not replace the mixed reward.

## Current Interpretation

- On V4.6, the base model is much weaker than SFT, and SFT recovers format discipline (`valid_format_rate=1.0`) plus a large part of the action mapping.
- V4.6 SFT still struggles with `Team Fight`: primary recall is only `0.171355`, with many examples predicted as tower push/defense. This is the main behavior to watch in GRPO.
- V4.6 mixed-reward `SFT + GRPO 600` is the best V4.6 checkpoint so far: it nearly matches SFT on primary accuracy and improves exact set/action F1. Its Team Fight recall improves only slightly (`0.171355 -> 0.209719`).
- The Team-Fight-shaped reward smoke is a negative result: Team Fight recall collapsed to `0.005115`, primary accuracy dropped to `0.434956`, and action micro F1 dropped to `0.628242`.
- Raw token-level OPD from `SFT + GRPO 600` is also negative on V4.6: primary acc `0.565842`, exact set `0.436552`, action micro F1 `0.690603`, and Team Fight recall `0.161125`.
- Hard-error correction OPD-lite was the first V4.6 OPD-positive signal. It used train predictions from `SFT + GRPO 600`, detected `3114/7200` hard-error rows, selected `800`, and trained for `40` steps. It improved test primary acc `0.584996 -> 0.612131`, exact set `0.446927 -> 0.468476`, action micro F1 `0.702647 -> 0.715461`, and Team Fight recall `0.209719 -> 0.217391`.
- The random-control ablation was stronger than hard-error filtering: `random-800 OPD-lite 40` reached primary acc `0.619314`, macro F1 `0.656903`, exact set `0.474860`, action micro F1 `0.720706`, and Team Fight recall `0.263427`. This suggests the next check should scale random corrected continuation rather than assume hard-error selection is the key.
- Sample-level analysis for `random-800 OPD-lite 40` vs `SFT + GRPO 600`: net primary gain `+43`, exact-set gain `+35`; `Team Fight` has `22` wrong-to-right and `1` right-to-wrong primary shifts, while `Pickoff` has a net `-5` primary shift. See `outputs/eval/v4_6_tig_aligned/random_800_vs_sft_grpo_600_sample_compare.md`.
- `random-1600 OPD-lite 40` is now the best V4.6 result: primary acc `0.626496`, macro F1 `0.660664`, exact set `0.480447`, action micro F1 `0.721971`, Team Fight recall `0.291560`. Compared with `random-800 OPD-lite 40`, it adds net `+9` primary-correct samples, mostly `Team Fight +11`. See `outputs/eval/v4_6_tig_aligned/random_1600_vs_random_800_sample_compare.md`.
- `random-800 OPD-lite 80` is the new best V4.6 result: primary acc `0.648843`, macro F1 `0.677363`, exact set `0.488428`, action micro F1 `0.728169`, action macro F1 `0.672604`, Team Fight recall `0.360614`. Compared with `SFT + GRPO 600`, it gives net `+80` primary-correct and `+52` exact-set samples; compared with `random-1600 OPD-lite 40`, it gives net `+28` primary-correct and `+10` exact-set samples. See `outputs/eval/v4_6_tig_aligned/random_800_80_vs_sft_grpo_600_sample_compare.md` and `outputs/eval/v4_6_tig_aligned/random_800_80_vs_random_1600_40_sample_compare.md`.
- On V4.5, mixed-reward GRPO improves over SFT on primary accuracy and multi-action metrics.
- `SFT + GRPO 480 ckpt360` is the best multi-action adapter.
- `SFT + GRPO 600 ckpt360` is the best primary-action adapter.
- Primary-only GRPO is not a good direction.
- OPD-lite validates the plumbing, but the current teacher-target design overfits/changes output behavior and hurts test metrics. Do not scale this version.
- True token-level OPD plumbing completed. Train logs show negative mean token advantages, so the teacher+hindsight prompt assigned lower likelihood to many sampled responses than the student prompt did. Despite that, the 20-step smoke gave a small action-set improvement over the starting `SFT + GRPO 480 ckpt360` adapter: exact set `0.890662 -> 0.896249`, action micro F1 `0.948562 -> 0.949372`, action macro F1 `0.898636 -> 0.900810`; primary accuracy stayed `0.922586`.
- Answer-span-only OPD completed. The loss mask worked (`tokens` around `4.5-6.75`, versus around `75` for all-response OPD), but loss/advantage were effectively `0.0`, meaning the action answer tokens were already saturated and provided too little learning signal. Its final test metrics were below the all-response OPD run and slightly below the starting adapter on most action-set metrics.
- Calibrated OPD completed. It used `advantage_mode=teacher_delta`, so `adv_t = log p_teacher(a_t | s + hindsight) - log p_teacher(a_t | s)`. The train signal stayed mostly negative through step 20: `adv_mean=-0.102337`, `adv_pos_frac=0.157292`, `teacher_delta_lp_mean=-0.273707`. Test metrics regressed versus the starting adapter and all-response OPD: primary acc `0.913009`, exact set `0.881883`, action micro F1 `0.943697`.
- Original TiG uses a structured visible game-state JSON and finite macro-action space, but the paper's state example contains game facts such as kills, dragons, towers, player level/gold/items/alive status. It does not show prompt-visible fields like `suggested_action_if_strong=Defend Mid Tower`. Therefore V4.5 is easier than raw TiG because part of the label-boundary reasoning is encoded in the input.

## Next Checks

- V4.6 data construction, audit, base eval, SFT eval, mixed-reward GRPO sweep, raw token-level OPD smoke, and hard-error correction OPD-lite smoke are complete.
- The best V4.6 checkpoint so far is `SFT + GRPO 600 + random-800 OPD-lite 80`.
- Do not scale the Team-Fight recall-shaped reward smoke. Prefer error analysis and/or token-level OPD from `SFT + GRPO 600` next.
- Completed ablation: `random-800 OPD-lite 80` beat `random-1600 OPD-lite 40`, so more optimizer steps helped more than doubling random correction rows in this sweep.
- New analysis helpers: `scripts/summarize_v4_6_opd_results.py` writes `outputs/eval/v4_6_tig_aligned/opd_result_summary.md`; `scripts/compare_v4_6_prediction_runs.py` writes sample-level shift reports.
- Keep V4.5 results as a semantic-feature upper bound. Do not present them as a raw TiG reproduction.
- Do not scale OPD-lite, answer-only OPD, or raw calibrated OPD as-is. The only OPD smoke with a useful metric movement so far is all-response token-level OPD, and even that signal is weak.

## 2026-06-18 Holdout And Error Slices

New scripts:

```text
scripts/build_v4_6_final_holdout.py
scripts/analyze_v4_6_error_slices.py
scripts/run_v4_6_relaxed_holdout_eval.sh
```

Strict unused-match holdout check:

```text
output: data_tig/opendota_pro_200_tig_v4_6_final_holdout_strict
unused manifest matches: 32
kept by strict V4 quality gate: 0
positive rows: 0
match/sample overlap with V4.6 train/val/test: 0
```

Interpretation: the original 200-match OpenDota pool has no remaining unused high-quality matches under the same strict V4 quality filter used for the main V4.6 data. Therefore there is no true strict final holdout inside the current raw pool.

Relaxed unused-match pressure test:

```text
output: data_tig/opendota_pro_200_tig_v4_6_relaxed_holdout
allow_medium_matches: true
kept medium-quality unused matches: 14
positive rows: 596
match/sample overlap with V4.6 train/val/test: 0
```

This relaxed holdout is a distribution-shift pressure test, not a replacement for the main V4.6 test metric.

Relaxed holdout evaluation:

```text
script: scripts/run_v4_6_relaxed_holdout_eval.sh
input: data_tig/opendota_pro_200_tig_v4_6_relaxed_holdout/sft_final_holdout_positive.jsonl
logs: outputs/logs/v4_6_relaxed_holdout.console.log
summary: outputs/eval/v4_6_tig_aligned/relaxed_holdout/summary.md
runs: base, SFT, SFT+GRPO600, random-800 OPD-lite 80
status: complete, exitcode 0
```

| Run | Primary Acc | Macro F1 | Exact Set | Action Micro F1 | Action Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| base | 0.125839 | 0.147361 | 0.052013 | 0.322034 | 0.209940 |
| SFT | 0.609060 | 0.593023 | 0.401007 | 0.684045 | 0.569136 |
| SFT + GRPO 600 | 0.614094 | 0.613765 | 0.453020 | 0.709871 | 0.594647 |
| SFT + GRPO 600 + random-800 OPD-lite 80 | 0.635906 | 0.623399 | 0.461409 | 0.711894 | 0.611870 |

The relaxed unseen-match pressure test preserves the same ordering as the main V4.6 test: `random-800 OPD-lite 80` remains best, with a smaller but positive gain over `SFT+GRPO600`.

Detailed error-slice report for `random-800 OPD-lite 80` vs `SFT+GRPO600`:

```text
report: outputs/eval/v4_6_tig_aligned/random_800_opd_lite_80_error_slices.md
Team Fight: +59 net primary-correct samples, recall 0.209719 -> 0.360614
Farm: +32 net primary-correct samples, acc 0.543689 -> 0.699029
main costs: Defend Mid Tower -7, Pickoff -5, Defend Top Tower -3
```
