#!/usr/bin/env bash
export USE_SWIFT_V5=1
# GRPO RLSD: exponential advantage reweighting from the teacher signal.
set -euo pipefail
# Disaggregated placement: the sampler does not share the trainer's cards, so each role names its own
# layout and the groups take the visible cards in order.
#   --parallel_spec dp1                      trainer: one card, one data-parallel rank.
#   --sampler_parallel_spec dp1               sampler: one vLLM replica on one card.
#   --teacher_sampler_parallel_spec tp1dp1    teacher: one vLLM replica on one card.
# Trainer [0], sampler [1], teacher [2].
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
    --sampler_mode disaggregated \
    --max_steps 2 \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 2 \
    --output_dir output/grpo-rlsd
