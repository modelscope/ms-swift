# v5 export: FP8 load-time quantization.
export USE_SWIFT_V5=1

# Load-time scheme: the model is loaded with the fp8 quantization_config and saved as a directly loadable
# directory. fp8 is the one method that needs no --quant_bits. Needs compressed-tensors installed; for a MoE
# model use `swift export --backend megatron` instead (examples/v4/megatron/fp8/quant.sh).
CUDA_VISIBLE_DEVICES=0 \
swift export \
    --model Qwen/Qwen3.5-4B \
    --attn_impl flash_attention_2 \
    --quant_method fp8 \
    --output_dir Qwen3.5-4B-FP8
