# v5 export: HQQ load-time quantization (4-bit).
export USE_SWIFT_V5=1

# Load-time scheme like bnb/fp8. --hqq_axis is the axis the scales are computed along, --group_size is how
# many weights share one scale, and --quant_bits accepts {1, 2, 3, 4, 8}. Needs the hqq package installed.
CUDA_VISIBLE_DEVICES=0 \
swift export \
    --model Qwen/Qwen3.5-4B \
    --attn_impl flash_attention_2 \
    --quant_method hqq \
    --quant_bits 4 \
    --group_size 64 \
    --output_dir Qwen3.5-4B-HQQ-Int4
