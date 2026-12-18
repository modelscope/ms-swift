#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
data="$here/grpo.jsonl"
export USE_SWIFT_V5=0
export DELETION_CALIBRATION=${DELETION_CALIBRATION-"$data"}

swift rlhf \
    --rlhf_type grpo \
    --model "${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}" \
    --tuner_type deletion \
    --external_plugins "$here/deletion_plugin.py" "$here/reward.py" \
    --dataset "$data" \
    --split_dataset_ratio 0 \
    --use_vllm false \
    --beta 0 \
    --reward_funcs deletion_direction \
    --remove_unused_columns false \
    --num_generations 2 \
    --max_completion_length 16 \
    --max_length 512 \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 1 \
    --gradient_checkpointing false \
    --learning_rate 1e-4 \
    --max_steps 4 \
    --logging_steps 1 \
    --save_steps 2 \
    --output_dir "${OUTPUT_DIR:-output/deletion-grpo}" \
    "$@"
