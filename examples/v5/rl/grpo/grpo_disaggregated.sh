#!/usr/bin/env bash
# v5 GRPO with LoRA, DISAGGREGATED on eight 100 GB cards: the trainer and the sampler each own their cards,
# so generation never waits for the trainer to hand a GPU over. The colocate form is grpo.sh.
export USE_SWIFT_V5=1
set -euo pipefail

# Disaggregated placement: the sampler does not share the trainer's cards, so every role names its own
# layout (an online run is disaggregated whenever --sampler_mode is left unwritten).
#   --parallel_spec dp4            trainer: four data-parallel ranks, one LoRA replica of Qwen3.5-4B per card.
#   --sampler_parallel_spec dp4    sampler: four vLLM replicas, one per card (tp=pp=1).
# The groups take the visible cards in order: trainer [0,1,2,3], sampler [4,5,6,7].
# A 4B LoRA trainer is light, so the split is even: move cards to the sampler when trainer_idle_ratio is
# high, and to the trainer when the sampler cannot keep it fed.
# MEASURED: not run -- the layout is sized from memory arithmetic, not measured (2026-12-10).
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 swift rl \
    --rlhf_type grpo \
    --model Qwen/Qwen3.5-4B \
    --attn_impl flash_attention_2 \
    --dataset 'AI-MO/NuminaMath-TIR#5000' \
    --system "You are a helpful math assistant. Solve the problem step by step and put your final answer within \boxed{}." \
    --orm accuracy \
    --parallel_spec dp4 \
    --sampler_parallel_spec dp4 \
    --sampler_mode disaggregated \
    --max_completion_length 2048 \
    --max_length 3072 \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 4 \
    --logging_steps 1 \
    --save_steps 100 \
    --save_total_limit 2 \
    --log_completions true \
    --output_dir output/grpo_disaggregated
