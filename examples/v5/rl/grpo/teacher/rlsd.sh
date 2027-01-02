#!/usr/bin/env bash
export USE_SWIFT_V5=1
# RLSD: instead of adding the teacher logp gap to the advantage, --advantage_reweight rlsd rescales the
# advantage exponentially by that gap. --rlsd_lambda sets the strength (see also --rlsd_reweight_clip_range,
# --rlsd_negative_only and the lambda warmup / decay steps). --beta 0 drops the KL reference.
#
# --sampler_mode standalone, cards in order: --parallel_spec dp1 = trainer [0], --sampler_parallel_spec dp1 =
# policy sampler [1], --teacher_sampler_parallel_spec tp1dp1 = teacher sampler [2].
#
# Layout (standalone):
#   [0] trainer dp1 | [1] policy sampler dp1 | [2] teacher sampler tp1dp1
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
    --max_completion_length 1024 \
    --parallel_spec dp1 \
    --sampler_parallel_spec dp1 \
    --sampler_mode standalone \
    --max_steps 2 \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 2 \
    --output_dir output/grpo-rlsd
