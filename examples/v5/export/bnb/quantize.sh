# v5 export: bitsandbytes load-time quantization (4-bit NF4).
export USE_SWIFT_V5=1

# Load-time scheme: the model is loaded with the bnb quantization_config and saved as a directly loadable
# directory. --quant_bits is required (every method except fp8); --bnb_4bit_quant_type / --bnb_4bit_use_double_quant
# are the bnb knobs. --max_shard_size shards the saved weights. Needs bitsandbytes installed.
CUDA_VISIBLE_DEVICES=0 \
swift export \
    --model Qwen/Qwen3.5-4B \
    --attn_impl flash_attention_2 \
    --quant_method bnb \
    --quant_bits 4 \
    --bnb_4bit_quant_type nf4 \
    --bnb_4bit_use_double_quant true \
    --output_dir Qwen3.5-4B-BNB-NF4
