# OpenDota TiG 文档入口

最后更新：2026-06-19 UTC

## 当前入口

- 当前实验状态：`docs/current_status.md`
- V4.6 最终报告草稿：`docs/v4_6_final_report.md`
- TiG OPD 计划与实验记录：`docs/tig_opd_plan.md`
- V4.5 数据线：`docs/opendota_tig_data_v4_5_decision_features.md`
- V4.5 五组实验记录：`docs/v4_5_tig_five_experiments.md`
- V4.6 TiG-aligned 数据说明：`docs/opendota_tig_data_v4_6_tig_aligned.md`
- 开发历史：`docs/opendota_tig_history.md`
- 原始 TiG 论文 PDF：`docs/TiG.pdf`

## 当前主线

- V4.5 upper-bound 数据集：`data_tig/opendota_pro_200_tig_v4_5_decision_features`
- V4.6 TiG-aligned 数据集：`data_tig/opendota_pro_200_tig_v4_6_tig_aligned`
- base model：`/j02054/workspace/yangyi/ckpts/Qwen2.5-14B-Instruct`
- V4.6 SFT adapter：`outputs/sft/qwen25_14b_tig_v4_6_tig_aligned_lora`
- V4.6 评测根目录：`outputs/eval/v4_6_tig_aligned`

V4.5 是带有语义决策特征的 upper-bound 数据线，不是原始 TiG 复现。当前 V4.5 最好 action-set 结果是：

- `true token-level OPD 20 from SFT+GRPO 480 ckpt360`
- primary accuracy：`0.922586`
- action micro F1：`0.949372`
- exact action-set match：`0.896249`

当前 V4.5 最好 primary-action 结果是：

- `SFT + mixed-reward GRPO 600 ckpt360`
- primary accuracy：`0.932961`
- action micro F1：`0.936271`
- exact action-set match：`0.826018`

V4.6 主实验线已经冻结。最终主方法为：

```text
Qwen2.5-14B + SFT + GRPO 600 + random-800 OPD-lite 80
```

新 strict final holdout、error analysis 和 token-level OPD appendix 都已完成。appendix 相比最佳 OPD-lite adapter 略微退化，因此主报告应把贡献表述为 `OPD-lite corrected continuation`，不要表述为完整 token-level OPD 结果。

## 归档材料

旧的阶段性记录和原始样例已经移动到：

```text
docs/archive/legacy_2026_06_16
```

这些材料保留用于追溯，但顶层文档应作为当前事实来源。
