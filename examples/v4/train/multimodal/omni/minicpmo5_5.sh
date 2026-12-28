#!/usr/bin/env bash
# Run in the directory containing the JSONL and its media/ directory.
set -euo pipefail
model="${1:?local model directory or HF model ID}"
manifest="${2:?local training JSONL}"
output="${3:?output directory}"
shift 3
export USE_SWIFT_V5=0
exec swift sft --model "$model" --dataset "$manifest" --output_dir "$output" \
    --model_type minicpmo5_5 --template minicpmo5_5 --use_hf true --check_model false --add_version false \
    --strict true --lazy_tokenize true --split_dataset_ratio 0 --dataset_shuffle false \
    --train_dataloader_shuffle false --data_seed 42 --seed 42 --max_length 8192 \
    --gradient_checkpointing true --vit_gradient_checkpointing false \
    --gradient_checkpointing_kwargs '{"use_reentrant":false}' --use_logits_to_keep false \
    --router_aux_loss_coef 0 --torch_dtype bfloat16 --attn_impl sdpa --bf16 true \
    --tuner_type lora --tuner_backend peft --lora_rank 4 --lora_alpha 8 --lora_dropout 0 \
    --target_regex 'llm\.model\.layers\.\d+\.self_attn\.[qv]_proj' \
    --per_device_train_batch_size 1 --gradient_accumulation_steps 1 --num_train_epochs 1 \
    --learning_rate 1e-4 --lr_scheduler_type linear --optim adamw_torch --adam_beta2 0.999 \
    --weight_decay 0 --max_grad_norm 1 --save_strategy steps --save_steps 1 --save_total_limit 2 \
    --logging_steps 1 --report_to none --dataloader_num_workers 0 --dataloader_pin_memory false \
    --ddp_find_unused_parameters false --ddp_broadcast_buffers false --packing false \
    --remove_unused_columns false "$@"
