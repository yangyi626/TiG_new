# OpenDota TiG Development History

Last updated: 2026-06-17

This file summarizes the old incremental notes. Full original drafts are archived under `docs/archive/legacy_2026_06_16`.

## V1-V3

The early datasets built a public OpenDota substitute for the TiG macro-decision setup:

- used frozen OpenDota pro-match JSON
- sampled Radiant and Dire perspectives
- produced SFT rows with `<think>...</think>` and `<answer>...</answer>`
- expanded from a small macro-action space to the current OpenDota action space
- added match filtering, sample quality labels, and positive subsets

These versions were useful scaffolding, but not the current training line.

## V4

V4 introduced a cleaner train/val/test split, balanced training, and a larger primary-action label set. It still relied heavily on future-event backfill for labels, which made some targets hard to infer from current state.

## V4.3 Clean

V4.3 fixed a serious prompt leakage issue. Earlier rich-state prompts had included future-derived label metadata such as:

- `future_summary`
- `label_evidence`
- `all_label_candidates`
- future candidate sources

After removing those fields, SFT performance dropped sharply. That was the useful diagnosis: the previous high result had been contaminated by leakage, and the future-event labels were not sufficiently aligned with visible current state.

Representative V4.3 clean SFT result:

- primary accuracy: `0.126895`
- action micro F1: `0.263636`

## V4.4 Current Intent

V4.4 rebuilt labels from current and recent visible state instead of future backfill.

Rules used:

- current building state
- current economy/xp advantage
- recent objectives
- recent teamfights
- recent kills
- recent ward/deward activity
- recent rune activity

This sharply improved label-state alignment. Structured baselines could predict the target much better, and SFT moved from weak to useful.

## V4.5 Decision Features

V4.5 keeps V4.4's current-intent labels and adds explicit prompt-visible decision features:

- fight signal
- pickoff signal
- objective pressure
- farm fallback signal
- boundary rules

This line is not a raw-state reproduction of TiG. It is best described as a semantic-feature TiG-style experiment.

The strongest completed result before the five-experiment rerun was:

- adapter: `outputs/sft/qwen25_14b_tig_v4_5_decision_features_lora`
- primary accuracy: `0.928172`
- action micro F1: `0.933305`

The current rerun uses a fresh SFT adapter under:

- `outputs/sft/qwen25_14b_tig_v4_5_decision_features_tig_five_sft`

Its SFT-only test result is:

- primary accuracy: `0.919393`
- action micro F1: `0.907208`

The current best mid-run GRPO result is:

- `outputs/grpo/qwen25_14b_tig_v4_5_decision_features_sft_grpo_480/checkpoint-240`
- primary accuracy: `0.927374`
- action micro F1: `0.946546`

Later OPD smoke tests showed that most OPD variants did not help. The only positive movement was a small action-set gain from all-response token-level OPD, but the training signal was weak and mostly negative.

V4.5 is now treated as a semantic decision-feature upper bound, not the main TiG-aligned result.

## V4.6 TiG-Aligned

V4.6 is the next main line. It should preserve V4.5's current/recent visible-state labels but remove the strongest prompt-side rule shortcuts:

- remove `boundary_rules`
- remove `decision_hints`
- remove `suggested_action_if_strong`
- remove prompt-visible action-name hints inside derived decision features

The target is closer to the original TiG paper's input style:

- visible game-state facts
- finite macro-action candidates
- model-generated reasoning and final action

The first V4.6 step is data construction and audit, followed by base and SFT baselines before any GRPO or OPD.
