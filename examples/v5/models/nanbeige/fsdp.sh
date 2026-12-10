#!/usr/bin/env bash
# Nanbeige4.3-3B LoRA SFT: transformers backend, single GPU. Text-only looped decoder
# (22 layers x num_loops=2). SDPA; the KV cache stays disabled because both loops reuse the
# same decoder layers (the released config sets use_cache=false; the loader restores the RoPE
# buffers and re-pins use_cache after load). No Megatron/mcore path. Reference-only.
# Single-GPU LoRA is ~13.4GiB at max_length=512; raise max_length only on a card with the room.
NPROC_PER_NODE=1 \
CUDA_VISIBLE_DEVICES=0 \
swift sft \
    --model nanbeige/Nanbeige4.3-3B \
    --tuner lora \
    --dataset 'swift/self-cognition#1000' \
    --torch_dtype bfloat16 \
    --attn_impl sdpa \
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
    --warmup_ratio 0.05 \
    --dataloader_num_workers 4 \
    --output_dir output/nanbeige4.3-3b-lora \
    --model_author swift \
    --model_name swift-robot
