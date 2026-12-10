# v5 SFT with the Liger fused kernels (causal_lm, single GPU).
export USE_SWIFT_V5=1

#
# `--use_liger_kernel true` patches the HF decoder's per-layer ops (rms_norm / rotary / swiglu / ...) in
# place via twinkle.kernel.kernelize. Adding `fused_linear_cross_entropy` to `--liger_kernel_config`
# (a JSON object) additionally fuses the lm_head GEMM into the loss, so the forward never materialises
# the full-vocab logits -- a large memory win. dict-valued Config fields are passed as a JSON string.
# MEASURED: peak VRAM ~3 GiB/card (Qwen3.5-0.8B, 4-step smoke, 1 card(s), 2026-11-24)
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
