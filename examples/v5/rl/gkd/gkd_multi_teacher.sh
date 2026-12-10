#!/usr/bin/env bash
export USE_SWIFT_V5=1
# Per-sample multi-teacher routing. Tags map positionally to teacher_model; there is no mixture.
set -euo pipefail
# Disaggregated placement: the sampler does not share the trainer's cards, so each role names its own
# layout and the groups take the visible cards in order.
#   --parallel_spec dp1           trainer: one card, one data-parallel rank.
#   --sampler_parallel_spec dp1    sampler: one vLLM replica on one card.
# The two sampler teachers take the default layout, one card each: trainer [0], sampler [1], teachers [2] [3].
CUDA_VISIBLE_DEVICES=0,1,2,3 swift rl \
    --rlhf_type gkd \
    --model Qwen/Qwen3.5-4B \
    --teacher_model Qwen/Qwen3.5-4B Qwen/Qwen3.5-9B \
    --teacher_tags '[["math"],["code"]]' \
    --gkd_logits_topk 64 \
    --vllm_engine_kwargs '{"max_logprobs":64}' \
    --dataset examples/v5/rl/data/multi_teacher.jsonl \
    --lmbda 1.0 \
    --num_generations 1 \
    --parallel_spec dp1 \
    --sampler_parallel_spec dp1 \
    --sampler_mode disaggregated \
    --max_completion_length 1024 \
    --max_steps 2 \
    --per_device_train_batch_size 2 \
    --output_dir output/gkd-routed
