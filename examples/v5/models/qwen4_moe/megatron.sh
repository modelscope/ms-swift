#!/usr/bin/env bash
export USE_SWIFT_V5=1
# qwen4_moe LoRA SFT: Megatron backend, EP8 on 8 GPUs through Ray (run once on the head node).
# Reference-only. Requires an mcore-bridge build registering the qwen4_moe -> qwen4_exp alias (the
# current bridge main lacks it; same prerequisite as examples/v4/models/qwen4_moe/megatron_sft.sh).
# The frozen PLE n-gram table stays on host memory. Multi-node: join one Ray cluster first.
NGRAM_EMBEDDING_CPU_OFFLOAD=1 \
PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' \
NPROC_PER_NODE=8 \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
swift sft \
    --backend megatron \
    --model Qwen/Qwen4-35B-A3B \
    --dataset AI-ModelScope/alpaca-gpt4-data-en#2000 \
    --tuner lora \
    --lora_rank 8 \
    --lora_alpha 32 \
    --target_modules in_proj out_proj linear_proj linear_qkv \
    --tensor_model_parallel_size 1 \
    --expert_model_parallel_size 8 \
    --pipeline_model_parallel_size 1 \
    --moe_permute_fusion true \
    --moe_aux_loss_coeff 1e-3 \
    --per_device_train_batch_size 1 \
    --global_batch_size 8 \
    --recompute_granularity full \
    --recompute_method uniform \
    --recompute_num_layers 1 \
    --mtp_num_layers 0 \
    --torch_dtype bfloat16 \
    --learning_rate 1e-4 \
    --num_train_epochs 3 \
    --max_length 2048 \
    --padding_free false \
    --logging_steps 1 \
    --save_steps 100 \
    --output_dir output/Qwen4-35B-A3B-megatron
