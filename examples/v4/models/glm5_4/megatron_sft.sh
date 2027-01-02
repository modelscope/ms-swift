export USE_SWIFT_V5=0
# GLM-5.4 (glm_loop) LoRA SFT with the BF16 weights (Megatron, megatron-core 0.21, TP2 x EP4 per node).
# NOTE: ~0.75T params (~1.5TB BF16 weights) need multi-node EP (e.g. EP32/EP64); scale
# --expert_model_parallel_size and the node count, this single-node layout is a template.
# Prerequisites: mcore-bridge registering `glm_loop` (multimodal: image + video). mcore-bridge
# registers the `glm_loop` AutoConfig classes through swift's loader; keep `--mtp_num_layers 0`
# (set 1 for the single non-shared MTP step).
# Multimodal: build the processor with the checkpoint (Glm5NextProcessor); LoRA freezes the vision
# tower and adapts the text tower only. Full-parameter training (`--tuner_type full`) updates the
# vision tower unless `--freeze_vit true` / `--freeze_aligner true`. Add `--language_model_only true`
# to train the text tower only (vision weights are ignored with a warning). For image/video data,
# pass a multimodal dataset (e.g. `--dataset 'AI-ModelScope/LaTeX_OCR#2000'` or your own jsonl with
# `messages` containing image/video paths and `images`/`videos`).
# V1 layout guards: pipeline_model_parallel_size=1; context parallelism (context_parallel_size>1)
# auto-configures all-gather CP with the zigzag layout; TP>1 requires sequence_parallel (AbsorbedMLA).
# The cycle-1 two-bank attention uses the chunked PyTorch sparse
# fallback (dsa_kernel_backend=none only; cudnn/tilelang are rejected in V1).
# LoRA export (v4): `swift export --to_hf true --mcore_adapter <adapter_dir>` writes the
# adapter with the explicit --target_modules list above; v4 LoRA conversion rejects regex
# `target_modules` (use `--merge_lora true`, or export from v5, for regex targets).
#
# Layout (tp2 ep4 on 8 ranks, pp1 cp1): tp pairs share attention/MLP weights; each EP rank holds
# 1/4 of the routed experts; dense and attention weights replicated across the EP groups.
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}

PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' \
NPROC_PER_NODE=8 \
megatron sft \
    --model ${MODEL:-ZhipuAI/GLM-5.4-BF16} \
    --dataset 'swift/self-cognition#500' \
    --tuner_type lora \
    --lora_rank 8 \
    --lora_alpha 32 \
    --target_modules linear_q_down_proj linear_q_up_proj linear_kv_down_proj linear_kv_up_proj linear_proj \
    --finetune true \
    --torch_dtype bfloat16 \
    --mtp_num_layers 0 \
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
    --cross_entropy_loss_fusion true \
    --micro_batch_size 1 \
    --global_batch_size 16 \
    --lr 1e-4 \
    --lr_warmup_fraction 0.05 \
    --min_lr 1e-5 \
    --num_train_epochs 1 \
    --max_length 2048 \
    --bf16 true \
    --split_dataset_ratio 0.01 \
    --eval_steps 200 \
    --save_steps 200 \
    --save_safetensors true \
    --no_save_optim true \
    --no_save_rng true \
    --dataloader_num_workers 4 \
    --dataset_num_proc 4 \
    --load_from_cache_file true \
    --logging_steps 1 \
    --output_dir megatron_output/GLM-5.4
