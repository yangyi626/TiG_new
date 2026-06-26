# V4.6 TiG 对齐实验最终报告草稿

最后更新：2026-06-19 UTC

## 摘要

本文档冻结当前 V4.6 TiG-aligned 实验线。最终主方法为：

```text
Qwen2.5-14B + SFT + GRPO 600 + random-800 OPD-lite 80
```

最终方法建议表述为 `OPD-lite corrected continuation` 或 `OpenClaw-inspired OPD-lite`。不要把它表述成完整的强 token-level OPD 结果。我们已经从最佳 OPD-lite adapter 出发补跑了真正的 token-level OPD appendix，但它在 strict final holdout 上略微退化，因此应作为探索性负结果放在附录中。

在原始 V4.6 test、relaxed unseen-match pressure test，以及新抓取的 strict final holdout 三套评测上，最终的 OPD-lite corrected continuation 都是最好的主线结果。

## 任务设置

任务是 TiG 风格的 Dota 2 宏观动作预测：

- 输入：某一方队伍视角下的当前和近期可见游戏状态事实
- 输出：在 `<answer>...</answer>` 中给出 1 到 2 个宏观动作，可在 `<think>...</think>` 中给出推理
- 动作空间：来自 `configs/action_space_opendota_v2.yaml` 的有限候选动作集合
- 主指标：第一个预测动作是否正确，即 primary action accuracy
- 集合指标：exact action-set match、action micro F1、action macro F1

V4.6 数据线比 V4.5 更接近原始 TiG 的输入形式。它保留游戏状态事实和有限动作候选集，但移除了 prompt 中可见的标签捷径，例如 `decision_features`、`boundary_rules`、`decision_hints`、`suggested_action_if_strong`、future summary 和 label evidence。

## 数据与泄漏控制

主 V4.6 数据集：

```text
data_tig/opendota_pro_200_tig_v4_6_tig_aligned
```

数据划分：

| Split | Rows |
| --- | ---: |
| train balanced | 7200 |
| train positive | 4696 |
| val positive | 593 |
| test positive | 1253 |

审计结果：

```text
forbidden prompt hits: 0
train/val/test sample_id overlap: 0
train/val/test match_id overlap: 0
train/val/test prompt_hash overlap: 0
```

strict final holdout：

```text
raw output: data_opendota/opendota_pro_final_holdout_20260618
strict V4.6 output: data_tig/opendota_pro_final_holdout_v4_6_strict_20260618
eval file: data_tig/opendota_pro_final_holdout_v4_6_strict_20260618/sft_final_holdout_positive.jsonl
```

strict holdout 构造结果：

```text
target fetched matches: 80
candidates scanned: 960
fetch/validation failures: 39
kept matches after strict V4.6 filtering: 74
dropped matches: 6
positive rows: 2815
overlap with V4.6 train/val/test: match_id=0, sample_id=0
```

strict final holdout 是最重要的外部验证，因为它来自新抓取的比赛，并且与主 V4.6 train/val/test 在 match_id 和 sample_id 上都没有重叠。

## 方法

Base：

```text
Qwen2.5-14B
```

SFT：

```text
Qwen2.5-14B + LoRA SFT on V4.6 train data
```

GRPO：

```text
SFT + mixed-reward GRPO
```

mixed reward 同时考虑 primary action 正确性、action-set F1、格式合法性，以及过多动作或未知动作惩罚：

```text
reward =
  1.0 * primary_correct
+ 0.6 * action_set_f1
+ 0.2 * valid_format
- 0.2 * too_many_actions
- 0.2 * unknown_actions
```

OPD-lite corrected continuation：

```text
start: SFT + GRPO 600
data: random 800 corrected continuation rows
steps: 80
```

这个阶段使用 corrected target continuation，是一个 OpenClaw-inspired 的轻量桥接版本。它不是完整 token-level OPD claim。

token-level OPD appendix：

```text
start: best random-800 OPD-lite 80 adapter
samples: 300
steps: 20
objective: all-response token-level OPD
advantage mode: teacher_student
```

## 主实验结果

### 原始 V4.6 Test

| Run | Primary Acc | Macro F1 | Exact Set | Action Micro F1 | Action Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-14B | 0.172386 | 0.184931 | 0.071030 | 0.371463 | 0.261804 |
| Qwen2.5-14B + SFT | 0.585794 | 0.626548 | 0.397446 | 0.674293 | 0.611619 |
| Qwen2.5-14B + SFT + GRPO 600 | 0.584996 | 0.630999 | 0.446927 | 0.702647 | 0.627110 |
| Qwen2.5-14B + SFT + GRPO 600 + random-800 OPD-lite 80 | 0.648843 | 0.677363 | 0.488428 | 0.728169 | 0.672604 |

相对 SFT+GRPO600 的提升：

```text
primary acc: +0.063847
macro F1: +0.046364
exact set: +0.041501
action micro F1: +0.025522
action macro F1: +0.045494
```

### Relaxed Unseen-Match Pressure Test

| Run | Primary Acc | Macro F1 | Exact Set | Action Micro F1 | Action Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-14B | 0.125839 | 0.147361 | 0.052013 | 0.322034 | 0.209940 |
| Qwen2.5-14B + SFT | 0.609060 | 0.593023 | 0.401007 | 0.684045 | 0.569136 |
| Qwen2.5-14B + SFT + GRPO 600 | 0.614094 | 0.613765 | 0.453020 | 0.709871 | 0.594647 |
| Qwen2.5-14B + SFT + GRPO 600 + random-800 OPD-lite 80 | 0.635906 | 0.623399 | 0.461409 | 0.711894 | 0.611870 |

这组 pressure test 保持了和主 V4.6 test 一致的排序，最终 OPD-lite corrected continuation 仍然最好。

### 新 Strict Final Holdout

| Run | Primary Acc | Macro F1 | Exact Set | Action Micro F1 | Action Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-14B | 0.141385 | 0.146924 | 0.057194 | 0.345775 | 0.220105 |
| Qwen2.5-14B + SFT | 0.592895 | 0.620398 | 0.446181 | 0.703537 | 0.600292 |
| Qwen2.5-14B + SFT + GRPO 600 | 0.595027 | 0.627832 | 0.492362 | 0.729223 | 0.609982 |
| Qwen2.5-14B + SFT + GRPO 600 + random-800 OPD-lite 80 | 0.642984 | 0.661243 | 0.519361 | 0.745922 | 0.643323 |

strict holdout 上相对 SFT+GRPO600 的提升：

```text
primary acc: +0.047957
macro F1: +0.033411
exact set: +0.026999
action micro F1: +0.016699
action macro F1: +0.033341
```

## Strict Final Holdout 误差分析

比较对象：

```text
base: SFT + GRPO 600
candidate: SFT + GRPO 600 + random-800 OPD-lite 80
common samples: 2815
base primary acc: 0.595027
candidate primary acc: 0.642984
```

primary action 上提升最大的类别：

| Target | Support | Base Acc | OPD-lite Acc | Net Gain | Wrong->Right | Right->Wrong |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Team Fight | 735 | 0.236735 | 0.357823 | +89 | 96 | 7 |
| Farm | 496 | 0.358871 | 0.524194 | +82 | 82 | 0 |
| Push Mid Tower | 184 | 0.842391 | 0.864130 | +4 | 6 | 2 |
| Push Bot Tower | 80 | 0.600000 | 0.650000 | +4 | 5 | 1 |
| Push Top Tower | 59 | 0.830508 | 0.881356 | +3 | 3 | 0 |

主要代价：

| Target | Support | Base Acc | OPD-lite Acc | Net Gain | Wrong->Right | Right->Wrong |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pickoff | 146 | 0.664384 | 0.500000 | -24 | 3 | 27 |
| Defend Mid Tower | 315 | 0.926984 | 0.888889 | -12 | 2 | 14 |
| Defend Top Tower | 150 | 0.926667 | 0.886667 | -6 | 0 | 6 |
| Defend Bot Tower | 149 | 0.818792 | 0.778523 | -6 | 1 | 7 |

主要预测迁移：

| Shift | Count |
| --- | ---: |
| Pickoff -> Farm | 112 |
| Defend Mid Tower -> Team Fight | 50 |
| Defend Top Tower -> Team Fight | 19 |
| Push Mid Tower -> Team Fight | 18 |
| Pickoff -> Team Fight | 18 |

解释：

- OPD-lite corrected continuation 主要修复了低召回的困难类别，尤其是 `Team Fight` 和 `Farm`。
- 主要副作用是部分 `Pickoff` 和防塔类标签被迁移成 `Farm` 或 `Team Fight`。
- 整体仍然是正向的，因为 `Team Fight` 和 `Farm` 支持样本多，而且是 SFT+GRPO600 的主要错误来源。

## Token-Level OPD Appendix

真正的 token-level OPD appendix 从最佳 OPD-lite adapter 出发：

```text
start adapter: outputs/opd/qwen25_14b_tig_v4_6_random_800_opd_lite_80
output adapter: outputs/opd/qwen25_14b_tig_v4_6_token_opd_appendix_from_best_opdlite
eval output: outputs/eval/v4_6_tig_aligned/final_holdout_20260618/token_opd_appendix_from_best_opdlite
train samples: 300
steps: 20
exitcode: 0
```

strict final holdout 对比：

| Run | Primary Acc | Macro F1 | Exact Set | Action Micro F1 | Action Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| starting best OPD-lite 80 | 0.642984 | 0.661243 | 0.519361 | 0.745922 | 0.643323 |
| token-level OPD appendix | 0.633393 | 0.654108 | 0.515098 | 0.743825 | 0.638294 |

token-level OPD appendix 后的 Team Fight recall：

```text
0.319728
```

结论：token-level OPD 已经实现且能跑通，但这次小规模 appendix run 没有超过冻结主结果。它应该作为探索性负结果，用来说明后续 OPD 设计仍需改进，而不是作为本文主贡献。

## 最终结论

当前 V4.6 最终结果已经在三套评测上保持稳定。核心结论是：

```text
在没有 prompt-visible label shortcuts 的 TiG-aligned V4.6 输入上，SFT 带来相对 base 的主要提升；mixed-reward GRPO 改善 action-set 质量；OPD-lite corrected continuation 取得最终最佳性能，主要修复 Team Fight 和 Farm 错误。
```

推荐最终表述：

```text
We report the best post-SFT/post-GRPO method as OpenClaw-inspired OPD-lite corrected continuation. It is not a full token-level OPD result. A faithful token-level OPD appendix was run and slightly underperformed the OPD-lite starting adapter on the strict final holdout.
```

## 关键产物

```text
docs/current_status.md
docs/opendota_tig_data_v4_6_tig_aligned.md
docs/tig_opd_plan.md
outputs/eval/v4_6_tig_aligned/final_experiment_summary.md
outputs/eval/v4_6_tig_aligned/final_experiment_summary.json
outputs/eval/v4_6_tig_aligned/final_holdout_20260618/summary.md
outputs/eval/v4_6_tig_aligned/final_holdout_20260618/random_800_opd_lite_80_error_slices.md
outputs/opd/v4_6_token_opd_appendix_from_best_opdlite/summary.md
```
