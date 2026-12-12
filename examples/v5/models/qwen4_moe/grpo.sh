#!/usr/bin/env bash
export USE_SWIFT_V5=1
# qwen4_moe LoRA GRPO: vLLM colocate on 8 GPUs (--parallel_spec fsdp8). The installed vLLM must register
# Qwen4Moe since rollout decodes inside it; the frozen PLE table is loaded by the sampler from the checkpoint.
# --orm accuracy reads the dataset `solution` column; --num_generations 8 is the group size, --beta the KL weight.
#
# Layout (colocate, fsdp8): [0..7] trainer = one FSDP2 shard group, sampler = one vLLM replica per card
#   both share the same 8 cards; the engine sleeps while the trainer holds them
NGRAM_EMBEDDING_CPU_OFFLOAD=1 \
PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' \
NPROC_PER_NODE=8 \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
swift rl \
    --rlhf_type grpo \
    --model Qwen/Qwen4-35B-A3B \
    --dataset AI-MO/NuminaMath-TIR#5000 \
    --system "You are a helpful math assistant. Solve the problem step by step and put your final answer within \boxed{}." \
    --tuner lora \
    --lora_rank 8 \
    --lora_alpha 32 \
    --target_modules all-linear \
    --torch_dtype bfloat16 \
    --attn_impl sdpa \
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
    --max_completion_length 2048 \
    --max_length 3072 \
    --num_train_epochs 1 \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 4 \
    --gradient_checkpointing true \
    --learning_rate 1e-4 \
    --warmup_ratio 0.05 \
    --logging_steps 1 \
    --save_steps 100 \
    --save_total_limit 2 \
    --log_completions true \
    --report_to tensorboard \
    --output_dir output/Qwen4-35B-A3B-grpo
