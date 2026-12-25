#!/bin/bash
# Xing4.0-29B-A4B Ascend NPU FSDP2 LoRA SFT. Run from the repository root.
set -e

# Change CANN_PATH when the toolkit is installed elsewhere.
source "${CANN_PATH:-/usr/local/Ascend/ascend-toolkit}/set_env.sh"

ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7} \
accelerate launch \
    --config_file examples/ascend/train/xing4_0/fsdp2.json \
    swift/cli/sft.py \
    --model "${MODEL:-XingChen-AGI/Xing4.0-29B-A4B}" \
    --tuner_type lora \
    --lora_rank 8 \
    --lora_alpha 32 \
    --lora_dropout 0 \
    --target_parameters mlp.experts.gate_up_proj mlp.experts.down_proj \
    --experts_impl grouped_mm \
    --dataset 'AI-ModelScope/alpaca-gpt4-data-zh' \
              'AI-ModelScope/alpaca-gpt4-data-en' \
              'swift/self-cognition' \
    --model_name Xing4 \
    --model_author XingChen-AGI \
    --torch_dtype bfloat16 \
    --attn_impl flash_attn \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 4 \
    --gradient_checkpointing false \
    --max_length 2048 \
    --packing true \
    --packing_strategy binpack \
    --loss_scale default+ignore_empty_think \
    --optim adamw_torch_fused \
    --num_train_epochs 1 \
    --eval_strategy no \
    --save_steps 100 \
    --logging_steps 1 \
    --dataloader_num_workers 0 \
    --save_total_limit 2 \
    --save_only_model true \
    --report_to none \
    --output_dir output/Xing4.0-29B-A4B-lora-fsdp2 \
    "$@"
