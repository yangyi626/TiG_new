# TiG-style SFT and Evaluation

This directory contains a minimal training and evaluation loop for the V3 OpenDota TiG-style dataset.

Recommended data:

```bash
TRAIN=data_tig/opendota_pro_200_tig_v3_filtered/sft_train_positive.jsonl
EVAL=data_tig/opendota_pro_200_tig_v3_filtered/sft_test_positive.jsonl
ACTION_SPACE=configs/action_space_opendota_v2.yaml
```

## 1. Sanity Check Target Format

This evaluates the dataset targets against themselves. It should be near perfect and is useful for checking parsing.

```bash
python training/evaluate_actions.py \
  --predictions "$EVAL" \
  --action_space "$ACTION_SPACE" \
  --output outputs/eval/target_sanity_metrics.json \
  --confusion_csv outputs/eval/target_sanity_confusion.csv
```

## 2. Optional SFT Data Export

The native dataset already contains `messages`, `prompt`, and labels. Use this only if a trainer needs a smaller schema.

```bash
python training/prepare_sft_data.py \
  --input "$TRAIN" \
  --output outputs/sft/train_messages.jsonl \
  --format messages
```

## 3. Zero-shot Prediction

Replace `MODEL` with a local model path or Hugging Face model id.

```bash
MODEL=/path/to/base-model

python training/generate_predictions.py \
  --model_name_or_path "$MODEL" \
  --input_file "$EVAL" \
  --output_file outputs/eval/zeroshot_predictions.jsonl \
  --max_samples 200 \
  --max_new_tokens 512 \
  --bf16

python training/evaluate_actions.py \
  --predictions outputs/eval/zeroshot_predictions.jsonl \
  --action_space "$ACTION_SPACE" \
  --output outputs/eval/zeroshot_metrics.json \
  --confusion_csv outputs/eval/zeroshot_confusion.csv
```

## 4. LoRA SFT

Start with a small smoke test before a full run:

```bash
MODEL=/path/to/base-model

python training/train_sft_lora.py \
  --model_name_or_path "$MODEL" \
  --train_file "$TRAIN" \
  --eval_file "$EVAL" \
  --output_dir outputs/sft/opendota_v3_lora_smoke \
  --max_train_samples 64 \
  --max_eval_samples 64 \
  --max_seq_length 2048 \
  --max_steps 5 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 4 \
  --learning_rate 2e-4 \
  --bf16
```

Then run a real baseline:

```bash
python training/train_sft_lora.py \
  --model_name_or_path "$MODEL" \
  --train_file "$TRAIN" \
  --eval_file "$EVAL" \
  --output_dir outputs/sft/opendota_v3_lora \
  --max_seq_length 2048 \
  --num_train_epochs 1 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --learning_rate 2e-4 \
  --eval_steps 200 \
  --save_steps 200 \
  --bf16 \
  --gradient_checkpointing
```

If memory is tight, add `--load_in_4bit`.

## 5. Evaluate Fine-tuned Model

```bash
python training/generate_predictions.py \
  --model_name_or_path "$MODEL" \
  --adapter_path outputs/sft/opendota_v3_lora \
  --input_file "$EVAL" \
  --output_file outputs/eval/sft_predictions.jsonl \
  --max_samples 500 \
  --max_new_tokens 512 \
  --bf16

python training/evaluate_actions.py \
  --predictions outputs/eval/sft_predictions.jsonl \
  --action_space "$ACTION_SPACE" \
  --output outputs/eval/sft_metrics.json \
  --confusion_csv outputs/eval/sft_confusion.csv
```

Primary metrics to compare:

```text
valid_format_rate
primary_action_accuracy
action_set_exact_match
action_micro_f1
per_action.*.f1
```
