# v5 text SFT (causal_lm) with LoRA on a single GPU.
export USE_SWIFT_V5=1

# --tuner lora trains an adapter (drop it or use --tuner full for full-parameter training); the learning rate
# defaults to 1e-4 for LoRA. --dataset 'id#600' takes a 600-row slice, --split_dataset_ratio carves the val set,
# and --max_length caps each row. self-cognition is new knowledge, so the loss visibly falls.
CUDA_VISIBLE_DEVICES=0 \
swift sft \
    --model Qwen/Qwen3.5-4B \
    --attn_impl flash_attention_2 \
    --dataset 'swift/self-cognition#600' \
    --tuner lora \
    --num_train_epochs 3 \
    --gradient_accumulation_steps 8 \
    --warmup_ratio 0.05 \
    --max_length 2048 \
    --save_steps 100 \
    --save_total_limit 2 \
    --split_dataset_ratio 0.01 \
    --output_dir output
