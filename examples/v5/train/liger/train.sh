# v5 SFT with the Liger fused kernels (causal_lm, single GPU).
export USE_SWIFT_V5=1

# --use_liger_kernel true replaces the decoder's per-layer ops (rms_norm / rotary / swiglu ...) with fused
# kernels. --liger_kernel_config is a JSON object; fused_linear_cross_entropy also fuses the lm_head GEMM into
# the loss, so the full-vocab logits are never materialized.
CUDA_VISIBLE_DEVICES=0 \
swift sft \
    --model Qwen/Qwen3.5-4B \
    --attn_impl flash_attention_2 \
    --dataset 'AI-ModelScope/alpaca-gpt4-data-zh#500' \
    --use_liger_kernel true \
    --liger_kernel_config '{"fused_linear_cross_entropy": true}' \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 8 \
    --warmup_ratio 0.05 \
    --max_length 2048 \
    --save_steps 100 \
    --output_dir output
