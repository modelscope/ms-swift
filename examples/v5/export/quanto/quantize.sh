# v5 export: Quanto load-time quantization (INT4).
export USE_SWIFT_V5=1

# Load-time scheme: the model is loaded with the quanto quantization_config and saved as a directly loadable
# directory. --quant_bits accepts {2, 4, 8, float8}. Needs the quanto package installed.
CUDA_VISIBLE_DEVICES=0 \
swift export \
    --model Qwen/Qwen3.5-4B \
    --attn_impl flash_attention_2 \
    --quant_method quanto \
    --quant_bits 4 \
    --output_dir Qwen3.5-4B-Quanto-Int4
