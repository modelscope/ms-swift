#!/usr/bin/env bash
# v5 full-vocab GKD: distil the teacher's distribution into the student.
export USE_SWIFT_V5=1
set -euo pipefail

# --teacher_backend model scores with a frozen forward pass, which is required when --gkd_logits_topk is unset
# (a sampler cannot return full-vocab logits). --lmbda is the probability a block trains on the student's own
# generations: 1.0 is purely on-policy, below 1 mixes in the dataset's own completions.
#
# --sampler_mode colocate shares the student sampler with training (--vllm_gpu_memory_utilization leaves room
# for it); a model-backend teacher inherits the trainer's layout. --sft_alpha adds an SFT term on the response.
#
# Layout (colocate, no *_parallel_spec -> every role overlays the trainer's cards):
#   [0][1][2][3] = trainer dp4 + student sampler + frozen 9B teacher (model backend, same layout)
CUDA_VISIBLE_DEVICES=0,1,2,3 swift rl \
    --rlhf_type gkd \
    --model Qwen/Qwen3.5-4B \
    --teacher_model Qwen/Qwen3.5-9B \
    --teacher_backend model \
    --dataset 'AI-ModelScope/alpaca-gpt4-data-zh#5000' \
    --lmbda 0.5 \
    --num_generations 1 \
    --temperature 1.0 \
    --sampler_mode colocate \
    --vllm_gpu_memory_utilization 0.5 \
    --max_completion_length 2048 \
    --max_length 8192 \
    --num_train_epochs 1 \
    --per_device_train_batch_size 4 \
    --learning_rate 2e-5 \
    --warmup_ratio 0.05 \
    --logging_steps 1 \
    --save_steps 100 \
    --save_total_limit 2 \
    --save_only_model true \
    --output_dir output/gkd-full
