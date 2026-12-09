#!/usr/bin/env bash
# Dynamic self-teacher: teacher_model == model reuses the current policy after weight publication.
set -euo pipefail
CUDA_VISIBLE_DEVICES=0,1 swift rl \
    --rlhf_type gkd --model Qwen/Qwen3.5-4B --teacher_model Qwen/Qwen3.5-4B \
    --teacher_backend model --dataset examples/v5/rl/data/prompts.jsonl \
    --lmbda 1.0 --num_generations 1 --nproc_per_node 1 --sampler_mode disaggregated \
    --max_completion_length 1024 --max_steps 2 --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 1 --output_dir output/gkd-self --report_to tensorboard
