#!/usr/bin/env bash
export USE_SWIFT_V5=1
# Privileged GKD: teacher_prompt changes only the teacher view; response token ids stay pinned.
set -euo pipefail
CUDA_VISIBLE_DEVICES=0,1,2,3 swift rl \
    --rlhf_type gkd \
    --model Qwen/Qwen3.5-4B \
    --teacher_model Qwen/Qwen3.5-9B \
    --teacher_backend model \
    --dataset examples/v5/rl/data/privileged.jsonl \
    --lmbda 1.0 \
    --num_generations 1 \
    --parallel_spec dp2 \
    --sampler_mode colocate \
    --vllm_gpu_memory_utilization 0.5 \
    --max_completion_length 1024 \
    --max_steps 2 \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 1 \
    --output_dir output/gkd-privileged \
    --report_to tensorboard
