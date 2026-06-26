# OpenDota TiG V4.4 Label-State Audit

Date: 2026-06-15

## Goal

Check whether the current V4.3 clean prompt state contains enough visible information to predict the current labels. This audit is meant to separate two failure modes:

- model/training failure
- data and label-state alignment failure

## Script

Audit script:

- `scripts/10_v4_4_audit_label_state_alignment.py`

Output:

- `outputs/audit/v4_4_label_state_alignment/summary.json`
- `outputs/audit/v4_4_label_state_alignment/primary_random_forest_balanced_per_label.csv`
- `outputs/audit/v4_4_label_state_alignment/family_random_forest_balanced_per_label.csv`

Inputs:

- clean state rows: `data_tig/opendota_pro_200_tig_v4_3_clean_rich_state`
- original metadata rows: `data_tig/opendota_pro_200_tig_v4_1_semantic`

Important implementation note:

- The first draft accidentally included lane labels derived from `primary_action`; that leaked target information into the audit. It was removed before the reported numbers below.

## Baseline Results

Primary action prediction on `sft_test_positive.jsonl`:

| Model | Accuracy | Macro F1 | Weighted F1 |
| --- | ---: | ---: | ---: |
| Dummy most frequent | 0.047087 | 0.006424 | 0.004235 |
| Dummy stratified | 0.067837 | 0.062376 | 0.071321 |
| Logistic balanced | 0.201117 | 0.214253 | 0.163416 |
| Random forest balanced | 0.224262 | 0.217585 | 0.183718 |

Action-family prediction on `sft_test_positive.jsonl`:

| Model | Accuracy | Macro F1 | Weighted F1 |
| --- | ---: | ---: | ---: |
| Dummy most frequent | 0.221069 | 0.045261 | 0.080047 |
| Dummy stratified | 0.151636 | 0.106958 | 0.140946 |
| Logistic balanced | 0.230646 | 0.204812 | 0.239594 |
| Random forest balanced | 0.320032 | 0.272583 | 0.307103 |

Interpretation:

- Current visible structured state is not useless: random forest primary accuracy reaches 22.4%, above Qwen2.5-14B base 6.9% and V4.3 clean SFT 12.7%.
- The Qwen SFT is underusing available structured signals.
- However, the ceiling is still not high enough, especially for labels that come from future event backfill.

## Per-Action Findings

Random forest primary per-label performance:

| Label | Support | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| Team Fight | 263 | 0.375 | 0.034 | 0.063 |
| Vision | 180 | 0.512 | 0.117 | 0.190 |
| Farm | 158 | 0.382 | 0.082 | 0.135 |
| Pickoff | 80 | 0.233 | 0.125 | 0.163 |
| Defend Barracks | 59 | 0.308 | 0.831 | 0.450 |
| Push Barracks | 55 | 0.301 | 0.836 | 0.442 |
| Roshan | 55 | 0.178 | 0.509 | 0.264 |

The model can identify extreme objective states such as barracks push/defense much better than soft tactical labels. `Team Fight`, `Vision`, `Farm`, and `Pickoff` have low recall because their visible-state distributions strongly overlap with other labels.

## Future-Source Audit

All non-fallback primary labels still come from future-oriented label sources in the original V4/V4.1 metadata:

- `Team Fight`: 263 / 263 from `future_teamfight`
- `Pickoff`: 80 / 80 from `future_pickoff_strict`
- `Vision`: 180 / 180 from future ward/deward events
- `Rune`: 19 / 19 from `future_rune`
- `Roshan`: 55 / 55 from `future_roshan`
- push/defend tower and barracks labels: from `future_building_kill`
- `Farm`: fallback when no core/support future event exists

Median label delay from sample time to future event:

- `Team Fight`: 39s
- `Pickoff`: 18s
- `Roshan`: 66s
- `Push Barracks`: 62s
- `Defend Barracks`: 61s
- tower push/defense: about 38-50s
- `Vision`: 5s
- `Rune`: 3s

This confirms the central data problem: the model is asked to infer future macro events from current state, while TiG-style training expects the current state to explain the current action.

## Recommended V4.4 Relabel Direction

1. Stop using future events as primary labels.
2. Build labels from current and recent evidence only:
   - current objective/tower state
   - recent 30-60s objectives
   - recent 30-90s fights/kills
   - economy/xp and lane pressure
3. Move `Vision` and `Rune` out of primary competition by default:
   - keep them as secondary actions or auxiliary labels
   - only allow primary `Vision` when no stronger core macro action exists
4. Re-define `Team Fight`:
   - current/recent fight evidence only
   - do not backfill from fights that start 30-75s later
5. Re-define `Pickoff`:
   - recent strict single-kill evidence only
   - avoid future pickoff backfill
6. Keep `Farm` as a true fallback:
   - no strong push/defend/objective/fight/pickoff signals
7. Use a deterministic rule baseline before any new Qwen SFT:
   - if structured baseline cannot improve, the labels still are not aligned enough

## Next Step

Implement `V4.4-current-intent` data builder:

- input: V4.3 clean rows or V4.1 rows
- output: new primary/secondary labels based on current/recent visible evidence only
- include `label_evidence_clean` as metadata for audit
- do not include `label_evidence_clean` in prompt

Then run:

1. structured baseline audit
2. base Qwen2.5-14B eval
3. small SFT
4. full SFT only if the small run improves clearly
