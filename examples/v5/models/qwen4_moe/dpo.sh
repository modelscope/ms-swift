#!/usr/bin/env bash
export USE_SWIFT_V5=1
# qwen4_moe LoRA DPO: offline preference training, no sampler (--parallel_spec fsdp8 on 8 GPUs). --beta
# weights the KL anchor to the reference, which under LoRA is the policy with its adapter disabled.
# NGRAM_EMBEDDING_CPU_OFFLOAD keeps the frozen PLE n-gram table on host memory.
#
# Layout (fsdp8, offline -- no sampler): [0..7] = one FSDP2 shard group; LoRA reference = adapter-disabled policy
NGRAM_EMBEDDING_CPU_OFFLOAD=1 \
PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' \
NPROC_PER_NODE=8 \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
swift rl \
    --rlhf_type dpo \
    --model Qwen/Qwen4-35B-A3B \
    --dataset hjh0119/shareAI-Llama3-DPO-zh-en-emoji#10000 \
    --tuner lora \
    --lora_rank 8 \
    --lora_alpha 32 \
    --target_modules all-linear \
    --torch_dtype bfloat16 \
    --attn_impl sdpa \
    --beta 0.1 \
    --fsdp fsdp2 \
    --parallel_spec fsdp8 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --gradient_checkpointing true \
    --learning_rate 1e-4 \
    --warmup_ratio 0.05 \
    --max_length 2048 \
    --num_train_epochs 1 \
    --logging_steps 5 \
    --save_steps 100 \
    --save_total_limit 2 \
    --packing false \
    --report_to tensorboard \
    --output_dir output/Qwen4-35B-A3B-dpo
