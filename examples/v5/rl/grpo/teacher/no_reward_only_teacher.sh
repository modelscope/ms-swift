#!/usr/bin/env bash
export USE_SWIFT_V5=1
# Teacher-only GRPO: no ORM/PRM reward channel; the sampler teacher supplies the learning signal.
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
    --teacher_kl_coef 1.0 \
    --teacher_sampler_parallel_spec tp1dp1 \
    --beta 0 \
    --dataset examples/v5/rl/data/prompts.jsonl \
    --num_generations 4 \
    --max_completion_length 1024 \
    --parallel_spec dp1 \
    --sampler_parallel_spec dp1 \
    --sampler_mode disaggregated \
    --max_steps 2 \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 2 \
    --output_dir output/grpo-teacher-only
