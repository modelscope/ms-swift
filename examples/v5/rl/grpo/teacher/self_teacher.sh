#!/usr/bin/env bash
export USE_SWIFT_V5=1
# Privileged self-teacher GRPO: under LoRA, --teacher_model naming the student's own checkpoint is derived into
# a dynamic self-teacher (the policy's base view via disable_adapter, no separate frozen copy), and each row's
# `teacher_prompt` gives that base view extra context while the student keeps the plain prompt. No --orm is
# needed: --teacher_kl_coef weights the logp gap, and --beta 0 drops the KL reference.
#
# The dynamic self-teacher reuses the policy topology, so --teacher_model_parallel_spec must be unset.
# --teacher_backend model scores by forward pass. Cards: trainer [0], policy sampler [1], under
# --sampler_mode standalone.
set -euo pipefail
CUDA_VISIBLE_DEVICES=0,1,2 swift rl \
    --rlhf_type grpo \
    --model Qwen/Qwen3.5-4B \
    --teacher_model Qwen/Qwen3.5-4B \
    --teacher_backend model \
    --dataset examples/v5/rl/data/privileged.jsonl \
    --beta 0 \
    --teacher_kl_coef 1.0 \
    --num_generations 4 \
    --max_completion_length 1024 \
    --parallel_spec dp1 \
    --sampler_parallel_spec dp1 \
    --sampler_mode standalone \
    --max_steps 2 \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 2 \
    --output_dir output/grpo-self-teacher
