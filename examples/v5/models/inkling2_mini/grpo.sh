#!/usr/bin/env bash
export USE_SWIFT_V5=1
# inkling2_mini LoRA GRPO: vLLM colocate on 8 GPUs (--parallel_spec fsdp8). The installed vLLM must register
# Inkling2Loop (transformers>=5.24) since rollout decodes inside it; otherwise use dpo.sh. --attn_impl eager is
# REQUIRED (4D looped mask). --orm accuracy scores the answer; --num_generations 8 is the group size.
#
# Layout (colocate, fsdp8): [0..7] trainer = one FSDP2 shard group, sampler = one vLLM replica per card
#   both share the same 8 cards; the engine sleeps while the trainer holds them
NPROC_PER_NODE=8 \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
swift rl \
    --rlhf_type grpo \
    --model thinkingmachines/Inkling-2-Mini \
    --dataset AI-MO/NuminaMath-TIR#5000 \
    --system "You are a helpful math assistant. Solve the problem step by step and put your final answer within \boxed{}." \
    --tuner lora \
    --lora_rank 8 \
    --lora_alpha 32 \
    --lora_dropout 0 \
    --target_modules all-linear \
    --freeze_vit true \
    --freeze_aligner true \
    --torch_dtype bfloat16 \
    --attn_impl eager \
    --orm accuracy \
    --fsdp fsdp2 \
    --parallel_spec fsdp8 \
    --sampler_mode colocate \
    --vllm_gpu_memory_utilization 0.5 \
    --num_generations 8 \
    --epsilon 0.2 \
    --num_iterations 1 \
    --beta 0.04 \
    --temperature 1.0 \
    --max_completion_length 1024 \
    --max_length 2048 \
    --num_train_epochs 1 \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 4 \
    --gradient_checkpointing true \
    --gradient_checkpointing_kwargs '{"use_reentrant": false}' \
    --learning_rate 1e-4 \
    --warmup_ratio 0.05 \
    --logging_steps 1 \
    --save_steps 100 \
    --save_total_limit 2 \
    --log_completions true \
    --report_to tensorboard \
    --output_dir output/inkling2_mini-grpo
