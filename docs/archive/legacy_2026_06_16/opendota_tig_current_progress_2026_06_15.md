# OpenDota TiG Current Progress

Date: 2026-06-15

## Current Status

The current best dataset/model line is:

- dataset: `data_tig/opendota_pro_200_tig_v4_5_decision_features`
- SFT model: `outputs/sft/qwen25_14b_tig_v4_5_decision_features_lora`
- final eval: `outputs/eval/v4_5_decision_features_sft/final_metrics.json`
- detailed doc: `docs/opendota_tig_data_v4_5_decision_features.md`

The main conclusion is that the earlier bottleneck was label-state alignment. Once labels were rebuilt from current/recent visible state, Qwen2.5-14B LoRA SFT improved sharply.

## V4.5 Update

The V4.5 dataset/run has completed:

- dataset: `data_tig/opendota_pro_200_tig_v4_5_decision_features`
- builder: `scripts/12_build_v4_5_decision_features.py`
- dataset doc: `docs/opendota_tig_data_v4_5_decision_features.md`
- SFT script: `scripts/run_v4_5_decision_features_sft.sh`
- eval script: `scripts/run_v4_5_decision_features_final_eval.sh`
- SFT model: `outputs/sft/qwen25_14b_tig_v4_5_decision_features_lora`
- final eval: `outputs/eval/v4_5_decision_features_sft/final_metrics.json`

V4.5 changes:

- adds explicit `decision_features` to the prompt
- sanitizes prompt-visible teamfight summaries to completed fights only
- tightens the `Pickoff` / `Farm` / `Team Fight` boundary rules
- lowers speculative Roshan/tower override pressure when recent fight signal is strong

V4.5 final test metrics:

- valid format rate: 1.000000
- primary action accuracy: 0.928172
- primary macro F1: 0.912448
- action set exact match: 0.833998
- action micro F1: 0.933305
- action macro F1: 0.883925

## TiG Alignment Notes

The TiG paper uses a prompt with:

- current visible game state
- finite action candidates
- model output as reasoning plus final action answer

The aligned local format is:

- input prompt contains current/recent visible state and action candidates
- output target contains `<think>...</think>` and `<answer>...</answer>`
- hidden future metadata is excluded from the prompt
- V4.4 labels are generated from current-intent rules instead of future-event backfill

## Important Diagnosis

V4.3 clean removed prompt leakage, but labels still came from future events:

- `Team Fight`: future teamfight
- `Pickoff`: future pickoff
- `Roshan`: future Roshan
- push/defend: future building kill
- `Vision`/`Rune`: future ward/rune event
- `Farm`: fallback

This made labels hard to infer from the current visible state. V4.3 clean SFT stayed weak even without leakage.

V4.4 fixed this by rebuilding labels from visible/current-intent features:

- current building state
- current economy/xp advantage
- recent objectives
- recent teamfights
- recent kills
- recent ward/deward activity
- recent rune activity

No future summary, original label evidence, or future label source is used for V4.4 label construction.

## V4.4 Dataset

Path:

- `data_tig/opendota_pro_200_tig_v4_4_current_intent`

Builder:

- `scripts/11_build_v4_4_current_intent.py`

Sizes:

- `sft_train_positive.jsonl`: 4696
- `sft_train_balanced.jsonl`: 7200
- `sft_val_positive.jsonl`: 593
- `sft_test_positive.jsonl`: 1253

Balanced train:

- 12 primary classes
- 600 samples per primary class
- no `Vision` or `Rune` primary

Current configured action space:

- 16 total actions in `configs/action_space_opendota_v2.yaml`
- V4.4 primary labels use 12 classes
- `Vision` and `Rune` are secondary by default
- `Push Ancient` and `Defend Ancient` are in the action space but have no V4.4 samples

## Action Space

Configured actions:

1. `Roshan`
2. `Push Top Tower`
3. `Push Mid Tower`
4. `Push Bot Tower`
5. `Push Barracks`
6. `Push Ancient`
7. `Defend Top Tower`
8. `Defend Mid Tower`
9. `Defend Bot Tower`
10. `Defend Barracks`
11. `Defend Ancient`
12. `Team Fight`
13. `Pickoff`
14. `Vision`
15. `Rune`
16. `Farm`

V4.4 primary classes:

1. `Roshan`
2. `Push Top Tower`
3. `Push Mid Tower`
4. `Push Bot Tower`
5. `Push Barracks`
6. `Defend Top Tower`
7. `Defend Mid Tower`
8. `Defend Bot Tower`
9. `Defend Barracks`
10. `Team Fight`
11. `Pickoff`
12. `Farm`

## Sanity Checks

Leak scan:

- prompt/messages/`tig_rich_state`: 0 hits for future metadata patterns

Target parse sanity:

- valid format rate: 1.0
- target exact match: 1.0

Token check with Qwen2.5-14B-Instruct chat template:

- train sample max: 2996
- val max: 2965
- test sample max: 3044
- no checked sample over 4096 tokens

## Structured Baseline

Audit output:

- `outputs/audit/v4_4_current_intent_state_alignment/summary.json`

Primary action prediction:

| Model | Accuracy | Macro F1 | Weighted F1 |
| --- | ---: | ---: | ---: |
| Dummy most frequent | 0.021548 | 0.003516 | 0.000909 |
| Dummy stratified | 0.094972 | 0.073048 | 0.115851 |
| Logistic balanced | 0.778931 | 0.770204 | 0.780077 |
| Random forest balanced | 0.695930 | 0.718257 | 0.681418 |

This shows that V4.4 labels are strongly predictable from visible state.

## Model Results

### V4.3 Clean SFT

Output:

- `outputs/eval/v4_3_clean_rich_state/final_metrics.json`

Metrics:

- valid format rate: 1.000000
- primary action accuracy: 0.126895
- primary macro F1: 0.106286
- action set exact match: 0.065443
- action micro F1: 0.263636
- action macro F1: 0.153524

### V4.4 Base Qwen2.5-14B-Instruct

Output:

- `outputs/eval/v4_4_current_intent_base_qwen25_14b/final_metrics.json`

Metrics:

- valid format rate: 0.950519
- primary action accuracy: 0.176377
- primary macro F1: 0.144819
- action set exact match: 0.047885
- action micro F1: 0.316867
- action macro F1: 0.235646

### V4.4 Full LoRA SFT

Training output:

- `outputs/sft/qwen25_14b_tig_v4_4_current_intent_lora`

Final eval output:

- `outputs/eval/v4_4_current_intent_sft/final_metrics.json`
- `outputs/eval/v4_4_current_intent_sft/final_predictions.jsonl`
- `outputs/eval/v4_4_current_intent_sft/final_confusion.csv`

Training setup:

- base model: `Qwen2.5-14B-Instruct`
- train file: `sft_train_balanced.jsonl`
- eval file: `sft_val_positive.jsonl`
- epochs: 1
- effective batch size: 32
- max sequence length: 4096
- LoRA rank: 16
- final train loss: 0.389250
- eval loss at step 100: 0.344208
- eval loss at step 200: 0.340486

Metrics:

- valid format rate: 1.000000
- primary action accuracy: 0.714286
- primary macro F1: 0.711299
- action set exact match: 0.535515
- action micro F1: 0.758253
- action macro F1: 0.685281

### V4.5 Decision Features LoRA SFT

Training output:

- `outputs/sft/qwen25_14b_tig_v4_5_decision_features_lora`

Final eval output:

- `outputs/eval/v4_5_decision_features_sft/final_metrics.json`
- `outputs/eval/v4_5_decision_features_sft/final_predictions.jsonl`
- `outputs/eval/v4_5_decision_features_sft/final_confusion.csv`

Training setup:

- base model: `Qwen2.5-14B-Instruct`
- train file: `sft_train_balanced.jsonl`
- eval file: `sft_val_positive.jsonl`
- epochs: 1
- effective batch size: 32
- max sequence length: 4096
- LoRA rank: 16
- final train loss: 0.315628
- eval loss at step 100: 0.255181
- eval loss at step 200: 0.250238

Metrics:

- valid format rate: 1.000000
- primary action accuracy: 0.928172
- primary macro F1: 0.912448
- action set exact match: 0.833998
- action micro F1: 0.933305
- action macro F1: 0.883925

Comparison:

| Run | Primary Acc | Primary Macro F1 | Exact Set | Action Micro F1 | Action Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| V4.3 clean SFT | 0.126895 | 0.106286 | 0.065443 | 0.263636 | 0.153524 |
| V4.4 base Qwen2.5-14B | 0.176377 | 0.144819 | 0.047885 | 0.316867 | 0.235646 |
| V4.4 current-intent SFT | 0.714286 | 0.711299 | 0.535515 | 0.758253 | 0.685281 |
| V4.5 decision-features SFT | 0.928172 | 0.912448 | 0.833998 | 0.933305 | 0.883925 |

## Remaining Errors

Largest observed primary confusions:

- `Farm` predicted as `Pickoff`: 56 cases
- `Team Fight` predicted as `Defend Mid Tower`: 36 cases
- `Team Fight` predicted as `Push Mid Tower`: 25 cases
- `Team Fight` predicted as `Defend Bot Tower`: 24 cases
- `Team Fight` predicted as `Roshan`: 20 cases
- `Team Fight` predicted as `Defend Top Tower`: 16 cases
- `Roshan` predicted as `Push Mid Tower`: 15 cases

Weakest primary classes by F1:

- `Pickoff`: F1 0.434783
- `Push Bot Tower`: F1 0.526316
- `Push Mid Tower`: F1 0.638554
- `Defend Bot Tower`: F1 0.701299

Interpretation:

- The model over-predicts `Pickoff` for some fallback farm states.
- `Team Fight` recall is limited: 271/424 correct.
- Objective pressure sometimes steals examples from `Team Fight`.
- Lane-specific push/defend is much better than before but still cross-confuses.

## Current Recommendation

Do not jump directly to GRPO/OPD yet.

The best next step is V4.5 SFT/data work:

1. Run short-think or answer-only SFT ablation.
2. Add explicit visible decision features to the prompt, not label evidence.
3. Audit and refine labels for `Farm` vs `Pickoff`.
4. Audit and refine labels for `Team Fight` vs objective pressure.
5. Re-run V4.5 SFT and compare against V4.4 SFT.

GRPO/OPD should come after the SFT baseline is cleaner, faster, and closer to the structured baseline.

## V4.5 Candidate Plan

### Output ablation

Create one or more variants:

- answer-only: `<answer>Action</answer>`
- short-think: concise structured reason plus answer
- current verbose-think baseline

Goal:

- keep or improve primary accuracy
- reduce evaluation latency
- determine whether verbose `teacher_think` helps or mostly slows generation

### Prompt feature additions

Add visible decision features computed from current/recent state:

- recent fight density
- recent allied/enemy death count
- objective pressure by lane
- tower/barracks threat level
- Roshan availability/contest signal
- economy/xp advantage bucket
- recent pickoff signal
- farm fallback reason

These features should be derived only from visible/current/recent state. They should not include `label_evidence_clean` or any future label source.

### Targeted relabel/audit

Focus on:

- `Farm` vs `Pickoff`
- `Team Fight` vs push/defend/Roshan
- lane-specific push/defend cross-confusion

Expected target:

- primary action accuracy near or above 0.78
- primary macro F1 near or above 0.78
- action micro F1 above 0.80

## Useful Commands

Train V4.4 SFT command pattern:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 torchrun --standalone --nproc_per_node=8 training/train_sft_lora.py \
  --model_name_or_path /j02054/workspace/yangyi/ckpts/Qwen2.5-14B-Instruct \
  --train_file data_tig/opendota_pro_200_tig_v4_4_current_intent/sft_train_balanced.jsonl \
  --eval_file data_tig/opendota_pro_200_tig_v4_4_current_intent/sft_val_positive.jsonl \
  --output_dir outputs/sft/qwen25_14b_tig_v4_4_current_intent_lora \
  --max_seq_length 4096 \
  --num_train_epochs 1 \
  --per_device_train_batch_size 1 \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 4 \
  --learning_rate 2e-4 \
  --warmup_ratio 0.03 \
  --eval_steps 100 \
  --save_steps 100 \
  --save_total_limit 3 \
  --logging_steps 10 \
  --bf16 \
  --gradient_checkpointing
```

Final V4.4 eval script:

```bash
bash scripts/run_v4_4_current_intent_final_eval.sh
```

## Files Added Or Updated In This Phase

Scripts:

- `scripts/10_v4_4_audit_label_state_alignment.py`
- `scripts/11_build_v4_4_current_intent.py`
- `scripts/run_v4_4_current_intent_final_eval.sh`

Docs:

- `docs/opendota_tig_data_v4_4_audit.md`
- `docs/opendota_tig_data_v4_4_current_intent.md`
- `docs/opendota_tig_current_progress_2026_06_15.md`
