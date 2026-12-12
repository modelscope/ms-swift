#!/usr/bin/env bash
export USE_SWIFT_V5=1
# Per-sample multi-teacher routing: --teacher_tags maps positionally to --teacher_model, so a row tagged `math`
# is distilled from the first teacher and `code` from the second -- there is no mixture of teachers.
# --gkd_logits_topk 64 needs --vllm_engine_kwargs max_logprobs >= 64; --lmbda 1.0 trains purely on-policy.
#
# --sampler_mode standalone, cards taken in order: --parallel_spec dp1 = trainer [0], --sampler_parallel_spec
# dp1 = student sampler [1], --teacher_sampler_parallel_spec dp1 = one card per teacher, [2] and [3].
#
# Layout (standalone):
#   [0] trainer dp1 | [1] student sampler dp1 | [2] teacher#0 `math` | [3] teacher#1 `code`
set -euo pipefail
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
    --teacher_sampler_parallel_spec dp1 \
    --sampler_mode standalone \
    --max_completion_length 1024 \
    --max_steps 2 \
    --per_device_train_batch_size 2 \
    --output_dir output/gkd-routed
