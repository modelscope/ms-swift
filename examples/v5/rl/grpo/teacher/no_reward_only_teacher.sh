#!/usr/bin/env bash
export USE_SWIFT_V5=1
# Teacher-only GRPO: no ORM/PRM reward channel; the sampler teacher supplies the learning signal.
set -euo pipefail
CUDA_VISIBLE_DEVICES=0,1,2 swift rl \
    --rlhf_type grpo \
    --model Qwen/Qwen3.5-4B \
    --teacher_model Qwen/Qwen3.5-9B \
    --teacher_kl_coef 1.0 \
    --teacher_sampler_parallel_spec tp1dp1 \
    --beta 0 \
    --dataset examples/v5/rl/data/prompts.jsonl \
    --num_generations 4 \
    --advantage_estimator grpo \
    --max_completion_length 1024 \
    --parallel_spec dp1 \
    --sampler_parallel_spec dp1 \
    --sampler_mode disaggregated \
    --max_steps 2 \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 2 \
    --output_dir output/grpo-teacher-only \
    --report_to tensorboard
