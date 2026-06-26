# V4.5 TiG Five Experiments

Last updated: 2026-06-17 UTC

## Goal

Run the five Qwen2.5-14B experiments from the TiG action-prediction table on the V4.5 decision-feature data line:

1. `Qwen2.5-14B`
2. `Qwen2.5-14B + SFT`
3. `Qwen2.5-14B + GRPO steps=360`
4. `Qwen2.5-14B + SFT + GRPO steps=480`
5. `Qwen2.5-14B + SFT + GRPO steps=600`

## Data Line

- dataset: `data_tig/opendota_pro_200_tig_v4_5_decision_features`
- train: `sft_train_balanced.jsonl`
- val: `sft_val_positive.jsonl`
- test: `sft_test_positive.jsonl`
- action space: `configs/action_space_opendota_v2.yaml`

V4.5 is a semantic-feature data line. It keeps TiG-style `game_state + action_candidates -> <think>/<answer>`, but adds prompt-visible `decision_features`. Therefore this run should be reported as a semantic-feature TiG-style experiment, not as a raw-state TiG reproduction.

## Run Script

- master script: `scripts/run_v4_5_tig_five_experiments.sh`
- live summary script: `scripts/summarize_v4_5_tig_five.py`
- checkpoint-120 eval script: `scripts/eval_v4_5_tig_five_ckpt120.sh`
- tmux session: `v45_tig_five`
- live summary tmux session: `v45_tig_five_monitor`
- checkpoint-120 eval tmux session: `v45_tig_five_ckpt120_eval`

## Outputs

- eval root: `outputs/eval/v4_5_decision_features_tig_five`
- live summary JSON: `outputs/eval/v4_5_decision_features_tig_five/live_summary.json`
- live summary Markdown: `outputs/eval/v4_5_decision_features_tig_five/live_summary.md`
- checkpoint-120 summary JSON: `outputs/eval/v4_5_decision_features_tig_five/mid_ckpt120_summary.json`
- checkpoint-120 summary Markdown: `outputs/eval/v4_5_decision_features_tig_five/mid_ckpt120_summary.md`

Model outputs:

- SFT: `outputs/sft/qwen25_14b_tig_v4_5_decision_features_tig_five_sft`
- base GRPO 360: `outputs/grpo/qwen25_14b_tig_v4_5_decision_features_base_grpo_360`
- SFT + GRPO 480: `outputs/grpo/qwen25_14b_tig_v4_5_decision_features_sft_grpo_480`
- SFT + GRPO 600: `outputs/grpo/qwen25_14b_tig_v4_5_decision_features_sft_grpo_600`

## Current Completed Results

| Run | Primary Acc | Primary Macro F1 | Exact Set | Action Micro F1 | Action Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-14B | 0.527534 | 0.349639 | 0.118915 | 0.437211 | 0.340604 |
| Qwen2.5-14B + SFT | 0.919393 | 0.891767 | 0.752594 | 0.907208 | 0.871683 |

## GRPO Status

The original 480/600-step training session stopped before final root adapters were saved, but checkpoint-360 adapters were available and evaluated. Cleanup evaluation completed for:

- base GRPO 360 final adapter
- SFT + GRPO 480 checkpoint-360
- SFT + GRPO 600 checkpoint-360

## Mid-Run Evaluations

| Run | Primary Acc | Primary Macro F1 | Exact Set | Action Micro F1 | Action Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| base GRPO 360 ckpt120 | 0.542698 | 0.371318 | 0.247406 | 0.546757 | 0.375700 |
| SFT + GRPO 480 ckpt120 | 0.914605 | 0.882590 | 0.840383 | 0.933732 | 0.874797 |
| SFT + GRPO 480 ckpt240 | 0.927374 | 0.889276 | 0.878691 | 0.946546 | 0.890871 |
| SFT + GRPO 600 ckpt120 | 0.895451 | 0.850302 | 0.796488 | 0.918989 | 0.839485 |

## Cleanup Evaluation Results

| Run | Primary Acc | Primary Macro F1 | Exact Set | Action Micro F1 | Action Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| base GRPO 360 final | 0.583400 | 0.396192 | 0.377494 | 0.671980 | 0.406252 |
| SFT + GRPO 480 ckpt360 | 0.922586 | 0.890104 | 0.890662 | 0.948562 | 0.898636 |
| SFT + GRPO 600 ckpt360 | 0.932961 | 0.906426 | 0.826018 | 0.936271 | 0.873908 |

Current best adapters:

- best primary accuracy: `outputs/grpo/qwen25_14b_tig_v4_5_decision_features_sft_grpo_600/checkpoint-360`
- best action-set metrics: `outputs/grpo/qwen25_14b_tig_v4_5_decision_features_sft_grpo_480/checkpoint-360`

## Reward Ablation

Current mixed reward:

```text
reward =
  1.0 * primary_correct
+ 0.6 * action_set_f1
+ 0.2 * valid_format
- 0.2 * too_many_actions
- 0.2 * unknown_actions
```

Primary-only reward ablation:

| Run | Primary Acc | Primary Macro F1 | Exact Set | Action Micro F1 | Action Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| SFT + primary-only GRPO 120 | 0.908220 | 0.883024 | 0.177973 | 0.676580 | 0.739769 |

Primary-only GRPO is worse than mixed reward and worse than SFT on primary accuracy. It also damages multi-action set prediction.

## Notes

- One GRPO step is one optimizer update.
- With the current settings, one GRPO step uses 4 training samples and generates 16 sampled completions.
- The rollout reward is useful as a training-health signal, but final test metrics are the authoritative comparison.
