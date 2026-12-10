#!/usr/bin/env bash
# v5 GRPO OPD-RL (the teacher-student logp gap is injected into the advantage) on Qwen4-35B-A3B,
# DISAGGREGATED on eight 100 GB cards: the trainer, the sampler and the teacher each own their cards. The
# 4B form is opd_rl_disaggregated.sh.
export USE_SWIFT_V5=1
set -euo pipefail

# Disaggregated placement: the sampler and the teacher do not share the trainer's cards, so every role
# names its own layout.
#   --parallel_spec dp3                      trainer: three data-parallel ranks. Each card holds the
#                                            policy in bf16 (about 70 GB) plus the adapter, which is why
#                                            this example is LoRA.
#   --sampler_parallel_spec dp1               sampler: one vLLM replica of the policy on one card.
#   --teacher_sampler_parallel_spec tp4       teacher: one vLLM replica of Qwen3.5-122B-A10B,
#                                            tensor-parallel over four cards, about 60 GB of weights
#                                            per card.
#   --target_modules q_proj k_proj v_proj o_proj
#                                            MoE LoRA targets the attention projections only; see
#                                            grpo_disaggregated_qwen4_35b.sh.
# The groups take the visible cards in order: trainer [0,1,2], sampler [3], teacher [4,5,6,7].
# MEASURED: not run -- the layout is sized from memory arithmetic, not measured (2026-12-10).
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 swift rl \
    --rlhf_type grpo \
    --model Qwen/Qwen4-35B-A3B \
    --teacher_model Qwen/Qwen3.5-122B-A10B \
    --teacher_kl_coef 1.0 \
    --teacher_sampler_parallel_spec tp4 \
    --dataset 'AI-MO/NuminaMath-TIR#64' \
    --orm accuracy \
    --beta 0 \
    --target_modules q_proj k_proj v_proj o_proj \
    --parallel_spec dp2 \
    --sampler_parallel_spec dp2 \
    --sampler_mode disaggregated \
    --num_generations 4 \
    --max_completion_length 1024 \
    --max_steps 2 \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 2 \
    --output_dir output/grpo-opd-rl-qwen4_35b
