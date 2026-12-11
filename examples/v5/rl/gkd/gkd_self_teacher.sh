#!/usr/bin/env bash
export USE_SWIFT_V5=1
# Self-teacher GKD: under LoRA, --teacher_model naming the student's own checkpoint is derived into a dynamic
# self-teacher (the policy's base view via disable_adapter), so the target does not move with every policy
# update. --teacher_backend model scores by forward pass; --lmbda 1.0 trains purely on-policy.
#
# The dynamic self-teacher reuses the policy topology, so --teacher_model_parallel_spec must be unset.
# --sampler_mode standalone, cards: --parallel_spec dp1 = trainer [0], --sampler_parallel_spec dp1 = sampler [1].
set -euo pipefail
CUDA_VISIBLE_DEVICES=0,1,2 swift rl \
    --rlhf_type gkd \
    --model Qwen/Qwen3.5-4B \
    --teacher_model Qwen/Qwen3.5-4B \
    --teacher_backend model \
    --dataset examples/v5/rl/data/prompts.jsonl \
    --lmbda 1.0 \
    --num_generations 1 \
    --parallel_spec dp1 \
    --sampler_parallel_spec dp1 \
    --sampler_mode standalone \
    --max_completion_length 1024 \
    --max_steps 2 \
    --per_device_train_batch_size 2 \
    --output_dir output/gkd-self
