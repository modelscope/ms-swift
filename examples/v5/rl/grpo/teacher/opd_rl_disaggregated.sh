#!/usr/bin/env bash
# v5 GRPO OPD-RL (the teacher-student logp gap is injected into the advantage), DISAGGREGATED on eight
# 100 GB cards: the trainer, the sampler and the teacher each own their cards. The three-card form is
# opd_rl.sh.
export USE_SWIFT_V5=1
set -euo pipefail

# Disaggregated placement: the sampler and the teacher do not share the trainer's cards, so every role
# names its own layout.
#   --parallel_spec dp4                      trainer: four data-parallel ranks, one LoRA replica of
#                                            Qwen3.5-4B per card.
#   --sampler_parallel_spec dp2            sampler: two vLLM replicas of the policy, one per card.
#   --teacher_sampler_parallel_spec dp2    teacher: two vLLM replicas of Qwen3.5-9B, one per card.
# The groups take the visible cards in order: trainer [0,1,2,3], sampler [4,5], teacher [6,7].
# MEASURED: not run -- the layout is sized from memory arithmetic, not measured (2026-12-10).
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
    --sampler_mode disaggregated \
    --num_generations 4 \
    --max_completion_length 1024 \
    --max_steps 2 \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 2 \
    --output_dir output/grpo-opd-rl-disaggregated
