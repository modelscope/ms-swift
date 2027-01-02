#!/usr/bin/env bash
export USE_SWIFT_V5=1
# Privileged GKD: a row's `teacher_prompt` column gives the teacher extra context (here a reference solution)
# while the student keeps the plain `messages` prompt. Only the teacher view is re-encoded; the response token
# ids stay pinned, so both sides score the same tokens. Rows without the column pass through unchanged.
#
# --teacher_backend model is what makes a separate teacher view possible; --lmbda 1.0 trains purely on-policy.
# --sampler_mode colocate shares the sampler with training on these cards.
#
# Layout (colocate, no *_parallel_spec -> every role overlays the trainer's cards):
#   [0][1][2][3] = trainer dp4 + student sampler + frozen 9B teacher (model backend, same layout)
set -euo pipefail
CUDA_VISIBLE_DEVICES=0,1,2,3 swift rl \
    --rlhf_type gkd \
    --model Qwen/Qwen3.5-4B \
    --teacher_model Qwen/Qwen3.5-9B \
    --teacher_backend model \
    --dataset examples/v5/rl/data/privileged.jsonl \
    --lmbda 1.0 \
    --num_generations 1 \
    --sampler_mode colocate \
    --vllm_gpu_memory_utilization 0.5 \
    --max_completion_length 1024 \
    --max_steps 2 \
    --per_device_train_batch_size 2 \
    --output_dir output/gkd-privileged
