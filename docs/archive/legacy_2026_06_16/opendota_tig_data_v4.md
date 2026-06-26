# OpenDota TiG-style V4 Dataset

V4 keeps the original TiG-style supervised format:

```text
<think>...</think>
<answer>Primary Action, Optional Secondary Action</answer>
```

Compared with V3, V4 focuses on data quality instead of only increasing samples.

## What Changed

- Uses match-level `train/val/test` split with no `match_id` overlap.
- Splits the old train matches into train and validation matches.
- Samples every 60 seconds instead of every 30 seconds to reduce near-duplicate states.
- Treats `Vision` and `Rune` as support actions by priority; they become primary only when no stronger core action covers the sample.
- Tightens `Pickoff`: it must be isolated from teamfights, nearby objectives, and multi-kill clusters.
- Keeps `Farm` as fallback only when no core or support event covers the decision point.
- Drops terminal/very late noisy states such as ancient actions and heavily collapsed base states.
- Writes a balanced training file with equal primary-action count per class.

## Files

Directory:

```text
data_tig/opendota_pro_200_tig_v4_quality
```

Main files:

```text
sft_train_positive.jsonl
sft_train_balanced.jsonl
sft_val_positive.jsonl
sft_test_positive.jsonl
build_summary.json
```

Training recommendation:

```text
train: data_tig/opendota_pro_200_tig_v4_quality/sft_train_balanced.jsonl
val:   data_tig/opendota_pro_200_tig_v4_quality/sft_val_positive.jsonl
test:  data_tig/opendota_pro_200_tig_v4_quality/sft_test_positive.jsonl
```

## Current Distribution

Positive subset:

- train positive: 4,696 samples
- train balanced: 8,400 samples
- val positive: 593 samples
- test positive: 1,253 samples

Balanced train has 600 samples for each primary action:

```text
Defend Barracks, Defend Bot Tower, Defend Mid Tower, Defend Top Tower,
Farm, Pickoff, Push Barracks, Push Bot Tower, Push Mid Tower,
Push Top Tower, Roshan, Rune, Team Fight, Vision
```

## Training Result

Model:

```text
/j02054/workspace/yangyi/ckpts/Qwen2.5-14B-Instruct
```

Adapter:

```text
outputs/sft/qwen25_14b_tig_v4_lora
```

Training:

- 8 x A800
- LoRA SFT
- 1 epoch
- 263 steps
- about 24.5 minutes

Validation loss:

- checkpoint-100: `0.0924`
- checkpoint-200: `0.1077`

`checkpoint-100` is the better validation-loss checkpoint.

## Test Generation Metrics

Evaluated on:

```text
data_tig/opendota_pro_200_tig_v4_quality/sft_test_positive.jsonl
```

| Adapter | Rows | Format | Primary Acc | Primary Macro F1 | Exact Set | Action Micro F1 | Action Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V4 checkpoint-100 | 1253 | 1.000 | 0.121 | 0.098 | 0.081 | 0.365 | 0.167 |
| V4 final | 1253 | 1.000 | 0.138 | 0.115 | 0.070 | 0.265 | 0.160 |

The format is stable, and action-set overlap improves at checkpoint-100, mostly because secondary `Vision` and `Rune` are learned better. However, primary-action prediction is still weak.

## Main Problem Found

V4 improves label cleanliness and support-action coverage, but the model over-predicts tower and barracks actions as primary actions. It almost never predicts these as primary on the test set:

```text
Team Fight, Pickoff, Farm, Roshan
```

This means balanced sampling alone is not enough. The model learns the answer format and some support actions, but the semantic state still does not make future teamfight, Roshan, pickoff, and fallback farm labels sufficiently distinguishable.

## Recommended Next Step

Build V4.1 before another long training run:

- Add explicit semantic fields for future-label-relevant historical signals, without leaking future events:
  - recent fight density
  - recent kill density
  - nearby objective pressure by lane
  - Roshan timing/history and map-control preconditions
  - whether the current state has no strong objective pressure, to support `Farm`
- Reduce primary `Vision` and `Rune` further, or train with a two-head target:
  - first line: primary action
  - second line: support actions
- Add per-action validation sampling so `Team Fight`, `Pickoff`, `Farm`, and `Roshan` cannot be hidden by aggregate loss.
- Consider training first without the long `<think>` template, or make `<think>` shorter and more action-specific. The current reasoning template may make many actions look textually similar.

## V4.1 Semantic Snapshot Update

V4.1 keeps the V4 label policy and split, but adds a compact `live_snapshot` block to the prompt-side `semantic_state`.

The update borrows the useful part of the TiG paper's Figure 14 JSON example: expose a small, auditable live-state snapshot. It does not copy the full raw team/player JSON, because that would duplicate existing semantic fields and exceed the 2048-token training limit.

New output directory:

```text
data_tig/opendota_pro_200_tig_v4_1_semantic
```

Training recommendation:

```text
train: data_tig/opendota_pro_200_tig_v4_1_semantic/sft_train_balanced.jsonl
val:   data_tig/opendota_pro_200_tig_v4_1_semantic/sft_val_positive.jsonl
test:  data_tig/opendota_pro_200_tig_v4_1_semantic/sft_test_positive.jsonl
```

`live_snapshot` contains:

- `economy`: current gold/xp advantage and semantic bucket.
- `tower_pressure`: own/enemy tower losses by top/mid/bot lane.
- `team_key_heroes`: top 2 perspective-team heroes by current gold, with lane, gold, last hits, kills, recent gold delta, and critical items.
- `enemy_key_heroes`: same for the opposing team.
- `recent_activity`: compact counts for recent objectives, fights, kills, vision, and runes.

Example:

```json
{
  "economy": "gold_adv=-602 (roughly even); xp_adv=118 (roughly even)",
  "tower_pressure": "top: own_lost=0, enemy_lost=0; mid: own_lost=0, enemy_lost=0; bot: own_lost=0, enemy_lost=0",
  "team_key_heroes": [
    "Keeper of the Light mid G1792 LH30 K0 dG+1181",
    "Faceless Void top G1551 LH21 K0 dG+1097"
  ],
  "enemy_key_heroes": [
    "Void Spirit mid G2052 LH34 K0 dG+1360",
    "Ursa bottom G1632 LH24 K0 dG+1129"
  ],
  "recent_activity": "high recent combat tempo; objectives=0, fights=2, kills_for=2, kills_against=2, vision=5, runes=1"
}
```

The prompt JSON is serialized compactly rather than pretty-printed. With the Qwen2.5-14B-Instruct tokenizer and full chat template:

| File | Rows | >2048 Tokens | Median | P95 | Max |
| --- | ---: | ---: | ---: | ---: | ---: |
| V4.1 train balanced | 8,400 | 0 | 1,381 | 1,544 | 1,635 |
| V4.1 val positive | 593 | 0 | 1,371 | 1,530 | 1,657 |
| V4.1 test positive | 1,253 | 0 | 1,379 | 1,533 | 1,634 |

This should make `Team Fight`, `Pickoff`, `Farm`, and `Roshan` easier to distinguish without leaking future labels or causing truncation.

## V4.2-mini LLM Semantic Enrichment Probe

V4.2-mini tests whether an LLM-generated tactical reading helps a small SFT run.

Two matched mini datasets were built from the same sampled rows:

```text
baseline: data_tig/opendota_pro_200_tig_v4_2_mini500_baseline
llm:      data_tig/opendota_pro_200_tig_v4_2_mini500_llm_semantic
```

Split sizes:

```text
train: 300
val:    80
test:  120
```

The LLM version adds:

- prompt-side `semantic_state.llm_state_reading`, generated without target labels.
- assistant-side `teacher_think`, generated with target actions for SFT supervision.

Generation used the locally available `Qwen2.5-14B-Instruct` checkpoint as teacher. No local DeepSeek-R1/32B/72B teacher checkpoint or API key was available in this environment.

Data quality checks:

| File | Rows | LLM Reading Coverage | Parse Fallbacks | Raw Debug in Prompt | Max Tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| LLM train | 300 | 300 | 0 | 0 | 1,901 |
| LLM val | 80 | 80 | 0 | 0 | 1,857 |
| LLM test | 120 | 120 | 0 | 0 | 1,874 |

Both models were trained for 3 epochs with the same LoRA settings.

```text
baseline output: outputs/sft/qwen25_14b_tig_v4_2_mini500_baseline_lora
llm output:      outputs/sft/qwen25_14b_tig_v4_2_mini500_llm_semantic_lora
```

Training losses:

| Model | Train Loss | Final Val Loss | Runtime |
| --- | ---: | ---: | ---: |
| baseline-mini | 0.2784 | 0.1919 | 19.7 min |
| V4.2-mini LLM | 0.3612 | 0.2944 | 22.9 min |

Test metrics on the matched 120-row test set:

| Model | Primary Acc | Primary Macro F1 | Exact Set | Action Micro F1 | Action Macro F1 | Valid Format |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline-mini | 0.2250 | 0.1537 | 0.1583 | 0.3708 | 0.1968 | 1.0000 |
| V4.2-mini LLM | 0.0833 | 0.0880 | 0.0750 | 0.3350 | 0.1403 | 1.0000 |

Conclusion: this V4.2-mini LLM enrichment variant should not be adopted as-is. It improves prediction diversity, but hurts primary-action accuracy and set matching. The likely issue is that the local 14B teacher adds plausible but noisy tactical interpretations; because the prompt-side reading is not label-conditioned while the teacher think is label-conditioned, the model learns longer natural-language rationales without a cleaner decision boundary.

Recommended next step:

- Do not scale this exact V4.2-mini recipe.
- If revisiting LLM enrichment, use a stronger teacher and first validate teacher readings manually on high-confusion actions.
- Prefer a smaller, structured decision prior such as candidate-action scores or binary action evidence fields over long free-form teacher reasoning.
- Run ablations separately:
  - `llm_state_reading` only
  - `teacher_think` only
  - no `<think>`, answer-only
  - action-candidate scoring before final answer
