#!/usr/bin/env bash
export USE_SWIFT_V5=1
# Full-parameter self-teacher: load a frozen copy so the teacher does not change with every policy update.
set -euo pipefail
# Disaggregated placement: the sampler does not share the trainer's cards, so each role names its own
# layout and the groups take the visible cards in order.
#   --parallel_spec dp1           trainer: one card, one data-parallel rank.
#   --sampler_parallel_spec dp1    sampler: one vLLM replica on one card.
# The model-backend teacher takes the trainer's layout, one card: trainer [0], sampler [1], teacher [2].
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
    --sampler_mode disaggregated \
    --max_completion_length 1024 \
    --max_steps 2 \
    --per_device_train_batch_size 2 \
    --output_dir output/gkd-self
