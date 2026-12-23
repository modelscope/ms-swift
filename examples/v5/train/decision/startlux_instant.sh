#!/usr/bin/env bash
# Single-GPU LoRA smoke test on the first three text questions. Set MODEL to use a local checkpoint.
set -euo pipefail
export USE_SWIFT_V5=1

swift sft \
    --model "${MODEL:-StartLuxAI/StartLux-Decision-v1.1-9B-Instant}" \
    --model_type startlux_instant --task_type decision --mode local --backend hf \
    --dataset 'startlux_decision#3' --dataset_shuffle false --split_dataset_ratio 0 \
    --tuner lora --loss smooth_brier --attn_impl flash_attention_2 --torch_dtype bfloat16 \
    --dataloader_num_workers 0 --per_device_train_batch_size 1 --gradient_accumulation_steps 1 --max_steps 1 \
    --logging_steps 1 --save_steps 1 --report_to none --output_dir output/startlux_instant
