#!/usr/bin/env bash
# v5 OPD-RL: a Qwen3.5-4B policy taught by a Qwen3.5-9B teacher on eight cards. All-4B form: opd_rl_standalone.sh.
# The filename keeps its historical label; the teacher was Qwen4-35B-A3B, which belongs to a different tokenizer
# family than the policy. Per-token teacher KL (--teacher_kl_coef) compares logps at identical token ids, so a
# cross-vocabulary pair is undefined and the builder rejects it. The teacher must share the policy's vocabulary.
export USE_SWIFT_V5=1
set -euo pipefail

# --teacher_kl_coef weights the per-token teacher-student logp gap added to the --orm advantage; --beta 0
# drops the KL reference. --sampler_mode standalone, cards in order: --parallel_spec dp4 = trainer [0,1,2,3],
# --sampler_parallel_spec dp2 = policy sampler [4,5], --teacher_sampler_parallel_spec tp2 = teacher [6,7].
#
# The 9B teacher runs tensor parallel over two cards (~18 GB of weights, ~9 GB per card), leaving room for its
# KV cache; the three-role layout and the tp2 teacher placement are what this example exercises.
#
# Layout (standalone):
#   [0][1][2][3] trainer dp4 | [4] [5] policy sampler dp2 | [6][7] teacher tp2 (one 9B replica)
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 swift rl \
    --rlhf_type grpo \
    --model Qwen/Qwen3.5-4B \
    --teacher_model Qwen/Qwen3.5-9B \
    --teacher_kl_coef 1.0 \
    --teacher_sampler_parallel_spec tp2 \
    --dataset 'AI-MO/NuminaMath-TIR#64' \
    --orm accuracy \
    --beta 0 \
    --parallel_spec dp4 \
    --sampler_parallel_spec dp2 \
    --sampler_mode standalone \
    --num_generations 4 \
    --max_completion_length 1024 \
    --max_steps 2 \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 2 \
    --output_dir output/grpo-opd-rl-4b_9b
