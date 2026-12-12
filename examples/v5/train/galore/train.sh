# v5 SFT with GaLore gradient projection (causal_lm, single GPU).
export USE_SWIFT_V5=1

# --use_galore true projects the full-parameter gradient into a low-rank subspace before the AdamW step:
# memory savings without an adapter, so it requires --tuner full (rejected with LoRA). --galore_rank is the
# subspace rank, --galore_update_proj_gap how often it is recomputed, --galore_scale the update scale.
CUDA_VISIBLE_DEVICES=0 \
swift sft \
    --model Qwen/Qwen3.5-4B \
    --attn_impl flash_attention_2 \
    --dataset 'AI-ModelScope/alpaca-gpt4-data-zh#500' \
    --tuner full \
    --optim adamw_torch \
    --use_galore true \
    --galore_rank 128 \
    --galore_update_proj_gap 50 \
    --galore_scale 1.0 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 8 \
    --learning_rate 1e-4 \
    --warmup_ratio 0.05 \
    --max_length 2048 \
    --save_steps 100 \
    --output_dir output
