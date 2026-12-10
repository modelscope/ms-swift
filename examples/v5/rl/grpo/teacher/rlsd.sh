#!/usr/bin/env bash
export USE_SWIFT_V5=1
# GRPO RLSD: exponential advantage reweighting from the teacher signal.
set -euo pipefail
CUDA_VISIBLE_DEVICES=0,1,2 swift rl \
    --rlhf_type grpo \
    --model Qwen/Qwen3.5-4B \
    --teacher_model Qwen/Qwen3.5-9B \
    --advantage_reweight rlsd \
    --rlsd_lambda 1.0 \
    --teacher_sampler_parallel_spec tp1dp1 \
    --dataset 'AI-MO/NuminaMath-TIR#64' \
    --orm accuracy \
    --beta 0 \
    --num_generations 4 \
    --advantage_estimator grpo \
    --max_completion_length 1024 \
    --parallel_spec dp1 \
    --sampler_parallel_spec dp1 \
    --sampler_mode disaggregated \
    --max_steps 2 \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 2 \
    --output_dir output/grpo-rlsd \
    --report_to tensorboard
