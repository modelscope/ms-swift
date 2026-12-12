#!/usr/bin/env bash
# v5 OPD-RL on eight cards: the teacher-student logp gap is added to the GRPO advantage. Three-card form: opd_rl.sh.
export USE_SWIFT_V5=1
set -euo pipefail

# --teacher_kl_coef weights the per-token gap (teacher_logp - student_logp) added to the --orm advantage;
# --beta 0 drops the KL reference, so only three roles hold cards.
#
# --sampler_mode standalone, cards in order: --parallel_spec dp4 = trainer [0,1,2,3] (one LoRA replica per card),
# --sampler_parallel_spec dp2 = two policy sampler replicas [4,5], --teacher_sampler_parallel_spec dp2 = two
# Qwen3.5-9B teacher replicas [6,7].
#
# Layout (standalone, dp2 = one replica per card):
#   [0][1][2][3] trainer dp4 | [4] [5] policy sampler dp2 | [6] [7] teacher sampler dp2
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 swift rl \
    --rlhf_type grpo \
    --model Qwen/Qwen3.5-4B \
    --teacher_model Qwen/Qwen3.5-9B \
    --teacher_kl_coef 1.0 \
    --teacher_sampler_parallel_spec dp2 \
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
    --output_dir output/grpo-opd-rl-standalone
