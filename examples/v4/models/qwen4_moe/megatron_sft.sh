export USE_SWIFT_V5=0
# LoRA SFT for Qwen4-35B-A3B (qwen4_moe) on the Megatron backend.
# The architecture is identical to qwen4_exp (Qwen3.8-Flash-Next); the mcore-bridge
# weight mapping is reused through the qwen4_moe alias.
#
# Parallel shape for 8-GPU LoRA: TP1/EP8/PP1. At seq=2048 this measures 1.25 s/it;
# TP2/EP4 measures 3.21 s/it.
#
# NGRAM_EMBEDDING_CPU_OFFLOAD=1 moves the ~20B n-gram table to host memory (it is only sharded along TP):
# 59.9 -> 21.8 GiB per GPU at seq=2048, with step time unchanged. The table is frozen while
# offloaded: LoRA is unaffected, full fine-tuning would leave it untrained. Newer mcore-bridge
# versions default to this; setting it explicitly also covers 1.7.0.
#
# --mtp_num_layers 0 turns off the one MTP layer Megatron trains by default. With MTP on,
# seq=2048 measures 1.43 s/it / 23.9 GiB.

PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' \
NGRAM_EMBEDDING_CPU_OFFLOAD=1 \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
NPROC_PER_NODE=8 \
megatron sft \
    --model Qwen/Qwen4-35B-A3B \
    --dataset 'AI-ModelScope/alpaca-gpt4-data-en#2000' \
    --tuner_type lora \
    --lora_rank 8 \
    --lora_alpha 32 \
    --target_modules in_proj out_proj linear_proj linear_qkv \
    --tensor_model_parallel_size 1 \
    --expert_model_parallel_size 8 \
    --pipeline_model_parallel_size 1 \
    --moe_permute_fusion true \
    --moe_aux_loss_coeff 1e-3 \
    --micro_batch_size 1 \
    --global_batch_size 8 \
    --recompute_granularity full \
    --recompute_method uniform \
    --recompute_num_layers 1 \
    --mtp_num_layers 0 \
    --lr 1e-4 \
    --num_train_epochs 3 \
    --max_length 2048 \
    --padding_free false \
    --output_dir output/Qwen4-35B-A3B-megatron
