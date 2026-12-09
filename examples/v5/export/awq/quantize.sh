# v5 export: AWQ calibration-based quantization (4-bit).
export USE_SWIFT_V5=1

#
# awq is a CALIBRATION method (unlike bnb/fp8): dev loads the model in full precision, builds calibration
# batches from --dataset, fits the activation-aware scales, packs the weights and saves a full loadable
# directory. The MoE expert grouping (modules_in_block_to_quantize) and the lm_head exclusion are handled
# inside twinkle's AwqQuantizer, so no extra flags are needed for them here.
#
# --quant_n_samples calibration rows, --quant_batch_size rows per forward, --max_length the truncation
# length, --group_size weights per scale. Device placement is the runtime's business (--device_map is
# retired); to keep a large model off the GPU during the (slow) calibration pass, run with
# CUDA_VISIBLE_DEVICES='' as below. Requires autoawq installed.
# MEASURED: not run — autoawq not installed (2026-11-24)
CUDA_VISIBLE_DEVICES='' \
swift export \
    --model Qwen/Qwen3.5-4B \
    --attn_impl flash_attention_2 \
    --dataset 'AI-ModelScope/alpaca-gpt4-data-zh#500' \
              'AI-ModelScope/alpaca-gpt4-data-en#500' \
    --quant_n_samples 256 \
    --quant_batch_size 1 \
    --max_length 2048 \
    --quant_method awq \
    --quant_bits 4 \
    --output_dir Qwen3.5-4B-AWQ
