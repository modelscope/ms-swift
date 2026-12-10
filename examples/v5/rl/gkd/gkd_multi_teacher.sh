#!/usr/bin/env bash
export USE_SWIFT_V5=1
# Per-sample multi-teacher routing. Tags map positionally to teacher_model; there is no mixture.
set -euo pipefail
CUDA_VISIBLE_DEVICES=0,1,2,3 swift rl \
    --rlhf_type gkd \
    --model Qwen/Qwen3.5-4B \
    --teacher_model Qwen/Qwen3.5-4B Qwen/Qwen3.5-9B \
    --teacher_tags '[["math"],["code"]]' \
    --teacher_tag_key dataset \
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
    --gradient_accumulation_steps 1 \
    --output_dir output/gkd-routed \
    --report_to tensorboard
