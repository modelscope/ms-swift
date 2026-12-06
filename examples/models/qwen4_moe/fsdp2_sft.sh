# LoRA SFT for Qwen4-35B-A3B (qwen4_moe) on the transformers backend.
#
# `--fsdp fsdp2` expands to swift/config/fsdp2.json. With FSDP2 recomputation is driven by
# that config's activation_checkpointing, so --gradient_checkpointing is turned off here.
# For seq=2048 LoRA, activation_checkpointing off measures 56.1 GiB / 0.96 s/it against
# 21.2 GiB / 1.32 s/it with it on.
#
# Under LoRA the PLE table (~20B, ~38 GiB in bf16) is offloaded to host memory and frozen by
# default, so it does not occupy VRAM (76 GiB measured on one GPU). Full fine-tuning keeps it
# on the accelerator and shards it like any other weight. Set
# NGRAM_EMBEDDING_CPU_OFFLOAD=0 to keep even LoRA on the accelerator.

PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
NPROC_PER_NODE=8 \
swift sft \
    --model Qwen/Qwen4-35B-A3B \
    --dataset 'AI-ModelScope/alpaca-gpt4-data-en#2000' \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 1 \
    --learning_rate 1e-4 \
    --lora_rank 8 \
    --lora_alpha 32 \
    --target_modules all-linear \
    --experts_impl grouped_mm \
    --router_aux_loss_coef 1e-3 \
    --max_length 2048 \
    --num_train_epochs 1 \
    --gradient_checkpointing false \
    --attn_impl sdpa \
    --output_dir output/Qwen4-35B-A3B-fsdp2 \
    --fsdp fsdp2
