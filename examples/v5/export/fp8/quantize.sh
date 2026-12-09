# v5 export: FP8 load-time quantization.
export USE_SWIFT_V5=1

#
# Like bnb, fp8 is a LOAD-TIME scheme (compressed_tensors fits the scales as transformers materializes
# the weights), so dev loads the model with the fp8 quantization_config and saves a full, directly
# loadable directory -- mirroring legacy `swift export --quant_method fp8`. fp8 is the one method that
# does NOT require --quant_bits (the bit-width is implied by the scheme).
#
# Due to the structural changes made to the MoE architecture in transformers>=5.0, if you need FP8 on a
# MoE model, use `swift export --backend megatron` instead (compatible with vLLM inference). See
# examples/v4/megatron/fp8/quant.sh. Needs compressed-tensors installed.
# MEASURED: peak VRAM ~3 GiB/card (Qwen3.5-0.8B, export smoke, 1 card(s), 2026-11-24)
CUDA_VISIBLE_DEVICES=0 \
swift export \
    --model Qwen/Qwen3.5-4B \
    --attn_impl flash_attention_2 \
    --quant_method fp8 \
    --output_dir Qwen3.5-4B-FP8
