#!/usr/bin/env bash
export USE_SWIFT_V5=1
# Full-vocab GKD: the model teacher is mandatory when gkd_logits_topk is unset.
# Student sampler colocates with training; the frozen teacher uses two additional GPUs.
set -euo pipefail

CUDA_VISIBLE_DEVICES=0,1,2,3 swift rl \
    --rlhf_type gkd \
    --model Qwen/Qwen3.5-4B \
    --teacher_model Qwen/Qwen3.5-9B \
    --teacher_backend model \
    --dataset 'AI-ModelScope/alpaca-gpt4-data-zh#5000' \
    --tuner lora \
    --lora_rank 8 \
    --lora_alpha 32 \
    --target_modules all-linear \
    --torch_dtype bfloat16 \
    --lmbda 0.5 \
    --beta 0.5 \
    --temperature 1.0 \
    --num_generations 1 \
    --parallel_spec dp2 \
    --sampler_mode colocate \
    --vllm_gpu_memory_utilization 0.5 \
    --max_completion_length 2048 \
    --max_length 8192 \
    --num_train_epochs 1 \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 1 \
    --learning_rate 2e-5 \
    --warmup_ratio 0.05 \
    --logging_steps 1 \
    --save_steps 100 \
    --save_total_limit 2 \
    --save_only_model true \
    --gradient_checkpointing true \
    --output_dir output/gkd-full \
    --report_to tensorboard
