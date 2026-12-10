#!/usr/bin/env bash
# v5 GRPO with LoRA on Qwen4-35B-A3B, DISAGGREGATED on eight 100 GB cards: the trainer and the sampler each
# own their cards. The 4B form is grpo_disaggregated.sh.
export USE_SWIFT_V5=1
set -euo pipefail

# Disaggregated placement: the sampler does not share the trainer's cards, so every role names its own
# layout (an online run is disaggregated whenever --sampler_mode is left unwritten).
#   --parallel_spec dp4              trainer: four data-parallel ranks. Each card holds the whole model in
#                                    bf16 (about 70 GB) plus the adapter and its gradients, which is why
#                                    this example is LoRA: full-parameter optimizer states do not fit
#                                    beside the sampler on eight cards.
#   --sampler_parallel_spec tp2dp2    sampler: two vLLM replicas, each tensor-parallel over two cards.
#                                    The split of a replica over two cards leaves about 50 GB per card
#                                    for the KV cache.
#   --target_modules q_proj k_proj v_proj o_proj
#                                    MoE LoRA targets the attention projections only. all-linear also
#                                    wraps the packed expert tensors, which bloats the adapter and every
#                                    weight sync.
# The groups take the visible cards in order: trainer [0,1,2,3], sampler replicas [4,5] and [6,7].
# MEASURED: not run -- the layout is sized from memory arithmetic, not measured (2026-12-10).
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 swift rl \
    --rlhf_type grpo \
    --model Qwen/Qwen4-35B-A3B \
    --attn_impl flash_attention_2 \
    --dataset 'AI-MO/NuminaMath-TIR#5000' \
    --system "You are a helpful math assistant. Solve the problem step by step and put your final answer within \boxed{}." \
    --orm accuracy \
    --target_modules q_proj k_proj v_proj o_proj \
    --parallel_spec dp4 \
    --sampler_parallel_spec tp2dp2 \
    --sampler_mode disaggregated \
    --max_completion_length 2048 \
    --max_length 3072 \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 4 \
    --logging_steps 1 \
    --save_steps 100 \
    --save_total_limit 2 \
    --log_completions true \
    --output_dir output/grpo_disaggregated_qwen4_35b
