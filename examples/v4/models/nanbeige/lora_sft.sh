export USE_SWIFT_V5=0
# Nanbeige4.3-3B: text-only looped decoder (22 layers x num_loops=2).
# Transformers backend only (no Megatron/mcore path). SDPA is used and the KV cache is
# disabled because both loops share the same decoder layers (released config: use_cache=false).
# Single-GPU LoRA: ~13.4GiB at max_length=512, batch=1 (measured).

CUDA_VISIBLE_DEVICES=0 \
swift sft \
    --model nanbeige/Nanbeige4.3-3B \
    --tuner_type lora \
    --dataset 'swift/self-cognition#1000' \
    --torch_dtype bfloat16 \
    --num_train_epochs 1 \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --learning_rate 1e-4 \
    --lora_rank 8 \
    --lora_alpha 32 \
    --target_modules all-linear \
    --gradient_accumulation_steps 4 \
    --eval_steps 50 \
    --save_steps 50 \
    --save_total_limit 2 \
    --logging_steps 5 \
    --max_length 2048 \
    --output_dir output \
    --warmup_ratio 0.05 \
    --dataloader_num_workers 4 \
    --model_author swift \
    --model_name swift-robot
