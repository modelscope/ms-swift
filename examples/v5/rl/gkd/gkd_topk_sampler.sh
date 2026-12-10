#!/usr/bin/env bash
export USE_SWIFT_V5=1
# Top-k GKD with the default sampler teacher. The teacher engine is started by the same command.
set -euo pipefail
# Disaggregated placement: the sampler does not share the trainer's cards, so each role names its own
# layout and the groups take the visible cards in order.
#   --parallel_spec dp1                      trainer: one card, one data-parallel rank.
#   --sampler_parallel_spec dp1               sampler: one vLLM replica on one card.
#   --teacher_sampler_parallel_spec tp2dp1    teacher: one vLLM replica, tensor-parallel over two cards.
# Trainer [0], sampler [1], teacher [2,3].
CUDA_VISIBLE_DEVICES=0,1,2,3 swift rl \
    --rlhf_type gkd \
    --model Qwen/Qwen3.5-4B \
    --teacher_model Qwen/Qwen3.5-9B \
    --gkd_logits_topk 64 \
    --teacher_sampler_parallel_spec tp2dp1 \
    --vllm_engine_kwargs '{"max_logprobs":64}' \
    --dataset examples/v5/rl/data/prompts.jsonl \
    --lmbda 1.0 \
    --num_generations 1 \
    --parallel_spec dp1 \
    --sampler_parallel_spec dp1 \
    --sampler_mode disaggregated \
    --max_completion_length 1024 \
    --per_device_train_batch_size 2 \
    --max_steps 2 \
    --output_dir output/gkd-topk
