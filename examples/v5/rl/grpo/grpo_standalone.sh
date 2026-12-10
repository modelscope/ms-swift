#!/usr/bin/env bash
# v5 GRPO with LoRA on eight cards, the sampler on its own GPUs. The colocate form is grpo.sh.
export USE_SWIFT_V5=1
set -euo pipefail

# --sampler_mode standalone keeps generation off the trainer's cards (NCCL weight sync), so each role names
# its layout: --parallel_spec dp4 = trainer on [0,1,2,3], --sampler_parallel_spec dp4 = four vLLM replicas on
# [4,5,6,7]. Groups take the visible cards in order; under LoRA no reference model holds a card.
#
# Move cards between the two specs to balance the run: more to the sampler if the trainer waits for rollouts,
# more to the trainer if the sampler cannot keep it fed. Standalone is also what --async_mode requires.
#
# Layout (standalone, cards taken in order):
#   [0][1][2][3]  trainer dp4  -- one LoRA replica per card
#   [4][5][6][7]  sampler dp4  -- one vLLM replica per card
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 swift rl \
    --rlhf_type grpo \
    --model Qwen/Qwen3.5-4B \
    --attn_impl flash_attention_2 \
    --dataset 'AI-MO/NuminaMath-TIR#5000' \
    --system "You are a helpful math assistant. Solve the problem step by step and put your final answer within \boxed{}." \
    --orm accuracy \
    --parallel_spec dp4 \
    --sampler_parallel_spec dp4 \
    --sampler_mode standalone \
    --max_completion_length 2048 \
    --max_length 3072 \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 4 \
    --logging_steps 1 \
    --save_steps 100 \
    --save_total_limit 2 \
    --log_completions true \
    --output_dir output/grpo_standalone
