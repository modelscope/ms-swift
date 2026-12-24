#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
data="$here/sft.jsonl"
export USE_SWIFT_V5=0
export DELETION_CALIBRATION=${DELETION_CALIBRATION-"$data"}

swift sft \
    --model "${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}" \
    --tuner_type deletion \
    --external_plugins "$here/deletion_plugin.py" \
    --dataset "$data" \
    --split_dataset_ratio 0 \
    --max_length 512 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 1 \
    --gradient_checkpointing false \
    --learning_rate 1e-4 \
    --max_steps 4 \
    --logging_steps 1 \
    --save_steps 2 \
    --output_dir "${OUTPUT_DIR:-output/deletion-sft}" \
    "$@"
