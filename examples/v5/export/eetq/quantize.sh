# v5 export: EETQ load-time quantization (INT8).
export USE_SWIFT_V5=1

# Load-time scheme: the model is loaded with the eetq quantization_config and saved as a directly loadable
# directory. EETQ only supports INT8, so --quant_bits is 8. Needs the eetq package installed.
CUDA_VISIBLE_DEVICES=0 \
swift export \
    --model Qwen/Qwen3.5-4B \
    --attn_impl flash_attention_2 \
    --quant_method eetq \
    --quant_bits 8 \
    --output_dir Qwen3.5-4B-EETQ-Int8
