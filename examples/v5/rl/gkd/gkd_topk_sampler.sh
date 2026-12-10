#!/usr/bin/env bash
export USE_SWIFT_V5=1
# Top-k GKD with a sampler teacher: --gkd_logits_topk 64 keeps the 64 highest teacher logits per token, which a
# sampler can return; --vllm_engine_kwargs max_logprobs must be >= that k. --lmbda 1.0 trains purely on-policy.
#
# --sampler_mode standalone gives each role its own cards, taken in order: --parallel_spec dp1 = trainer [0],
# --sampler_parallel_spec dp1 = student sampler [1], --teacher_sampler_parallel_spec tp2dp1 = one teacher
# replica tensor-parallel over [2,3].
#
# Layout (standalone):
#   [0] trainer dp1 | [1] student sampler dp1 | [2][3] teacher sampler tp2dp1 (one replica)
set -euo pipefail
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
    --sampler_mode standalone \
    --max_completion_length 1024 \
    --per_device_train_batch_size 2 \
    --max_steps 2 \
    --output_dir output/gkd-topk
