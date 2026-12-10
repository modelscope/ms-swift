#!/usr/bin/env bash
# v5 GRPO with LoRA on Qwen4-35B-A3B, the sampler on its own GPUs (eight cards). The 4B form is grpo_standalone.sh.
export USE_SWIFT_V5=1
set -euo pipefail

# --parallel_spec dp4 = trainer on [0,1,2,3], one bf16 replica (~70 GB) plus adapter per card, which is why
# this stays LoRA; --sampler_parallel_spec tp2dp2 = two vLLM replicas on [4,5] and [6,7], each tensor-parallel
# over two cards so roughly half the weights per card leave room for the KV cache.
#
# --target_modules q_proj k_proj v_proj o_proj limits MoE LoRA to the attention projections: all-linear also
# wraps the packed expert tensors, which bloats the adapter and every weight sync.
#
# Layout (standalone):
#   [0][1][2][3]   trainer dp4     -- one bf16 replica (~70 GB) + adapter per card
#   [4][5] [6][7]  sampler tp2dp2  -- two vLLM replicas, each tensor-parallel over 2 cards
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
    --sampler_mode standalone \
    --max_completion_length 2048 \
    --max_length 3072 \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 4 \
    --logging_steps 1 \
    --save_steps 100 \
    --save_total_limit 2 \
    --log_completions true \
    --output_dir output/grpo_standalone_qwen4_35b
