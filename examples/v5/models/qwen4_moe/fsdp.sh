#!/usr/bin/env bash
export USE_SWIFT_V5=1
# qwen4_moe LoRA SFT: FSDP2 on 8 GPUs through Ray (--parallel_spec fsdp8, run once on the head node).
# NGRAM_EMBEDDING_CPU_OFFLOAD keeps the frozen PLE n-gram table on host memory; all-linear skips the QSA
# indexer. --experts_impl grouped_mm runs the experts as one grouped GEMM; --gradient_checkpointing saves memory.
#
# Layout (fsdp8): [0..7] = one FSDP2 shard group, params/grads/optimizer split across all 8 cards
NGRAM_EMBEDDING_CPU_OFFLOAD=1 \
PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' \
NPROC_PER_NODE=8 \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
swift sft \
    --model Qwen/Qwen4-35B-A3B \
    --dataset AI-ModelScope/alpaca-gpt4-data-en#2000 \
    --tuner lora \
    --lora_rank 8 \
    --lora_alpha 32 \
    --target_modules all-linear \
    --experts_impl grouped_mm \
    --router_aux_loss_coef 1e-3 \
    --torch_dtype bfloat16 \
    --attn_impl sdpa \
    --fsdp fsdp2 \
    --parallel_spec fsdp8 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 1 \
    --gradient_checkpointing true \
    --learning_rate 1e-4 \
    --max_length 2048 \
    --num_train_epochs 1 \
    --logging_steps 1 \
    --save_steps 100 \
    --save_total_limit 2 \
    --packing false \
    --report_to tensorboard \
    --output_dir output/Qwen4-35B-A3B-lora-fsdp2
