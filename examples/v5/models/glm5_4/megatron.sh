#!/usr/bin/env bash
export USE_SWIFT_V5=1
# GLM-5.4 (glm_loop) LoRA SFT with the BF16 weights: Megatron backend (megatron-core 0.21),
# TP2 x EP4 per node through Ray. The default GLM-5.4 release is MXFP8: use GLM-5.4-BF16 here
# (mcore-bridge rejects quantized checkpoints for BF16 training).
# NOTE: ~0.75T params (~1.5TB BF16 weights) need multi-node EP (e.g. EP32/EP64); scale
# --expert_model_parallel_size and the node count, this single-node layout is a template.
# Prerequisites: a megatron-core build + mcore-bridge registering `glm_loop` (multimodal:
# image + video). LoRA freezes the vision tower and adapts the text tower only; full-parameter
# training updates the vision tower unless `--freeze_vit true` / `--freeze_aligner true`. Add
# `--language_model_only true` to train the text tower only (vision weights ignored with a warning).
# For image/video data pass a multimodal dataset (e.g. AI-ModelScope/LaTeX_OCR or a jsonl with
# `messages` containing image/video paths plus `images`/`videos`).
# V1 layout guards: pipeline_model_parallel_size=1 (loop regions and cross-cycle KV banks do not
# cross ranks); context_parallel_size>1 auto-configures all-gather CP with the zigzag layout; TP>1 needs
# sequence_parallel (AbsorbedMLA).
# MTP: omit --mtp_num_layers to disable it; pass --mtp_num_layers 1 (single non-shared step) to train the head.
# The cycle-1 two-bank attention uses the chunked PyTorch sparse fallback (dsa_kernel_backend=none
# only; cudnn/tilelang are rejected in V1).
# Export the Megatron LoRA checkpoint (merged to HF layout) without a native transformers class:
#   swift export --to_hf true --model ZhipuAI/GLM-5.4-BF16 \
#     --mcore_adapter output/GLM-5.4-megatron/vx-xxx/checkpoint-final --output_dir output/GLM-5.4-merged
#
# Layout (tp2 ep4 on 8 ranks, pp1 cp1): tp pairs share attention/MLP weights; each EP rank holds
# 1/4 of the routed experts; dense and attention weights replicated across the EP groups.
NPROC_PER_NODE=8 \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
swift sft \
    --backend megatron \
    --model ZhipuAI/GLM-5.4-BF16 \
    --dataset swift/self-cognition#500 \
    --tuner lora \
    --lora_rank 8 \
    --lora_alpha 32 \
    --lora_dropout 0 \
    --target_modules linear_q_down_proj linear_q_up_proj linear_kv_down_proj linear_kv_up_proj linear_proj \
    --torch_dtype bfloat16 \
    --attn_impl flash \
    --tensor_model_parallel_size 2 \
    --pipeline_model_parallel_size 1 \
    --context_parallel_size 1 \
    --expert_model_parallel_size 4 \
    --sequence_parallel true \
    --moe_grouped_gemm true \
    --moe_permute_fusion true \
    --recompute_granularity full \
    --recompute_method uniform \
    --recompute_num_layers 1 \
    --max_length 2048 \
    --per_device_train_batch_size 1 \
    --global_batch_size 16 \
    --num_train_epochs 1 \
    --learning_rate 1e-4 \
    --min_lr 1e-5 \
    --warmup_ratio 0.05 \
    --lr_decay_style cosine \
    --weight_decay 0.0 \
    --logging_steps 1 \
    --save_steps 200 \
    --save_total_limit 2 \
    --no_save_optim true \
    --no_save_rng true \
    --report_to tensorboard \
    --output_dir output/GLM-5.4-megatron
