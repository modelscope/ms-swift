# v5 FlashAttention-3 (--attn_impl flash_attention_3).
export USE_SWIFT_V5=1

# --attn_impl is passed straight to the transformers model: eager / sdpa / flash_attention_2 /
# flash_attention_3 (a multimodal model's vision tower has its own --vit_attn_impl).
# FA3 needs a Hopper GPU (H100/H800/H20) and the flash-attn 3.x package; otherwise it fails at kernel dispatch.
CUDA_VISIBLE_DEVICES=0 \
swift sft \
    --model Qwen/Qwen3.5-4B \
    --dataset 'swift/self-cognition#600' \
    --attn_impl flash_attention_3 \
    --num_train_epochs 3 \
    --gradient_accumulation_steps 8 \
    --warmup_ratio 0.05 \
    --max_length 2048 \
    --save_steps 100 \
    --save_total_limit 2 \
    --split_dataset_ratio 0.01 \
    --output_dir output
