# v5 export: GPTQ calibration-based quantization (4-bit).
export USE_SWIFT_V5=1

# Calibration method: per-group scales are fitted on --dataset (--max_length caps each calibration row),
# then the packed weights are saved. Needs auto-gptq or gptqmodel; OMP_NUM_THREADS=14 avoids an AutoGPTQ
# threading issue (https://github.com/AutoGPTQ/AutoGPTQ/issues/439).
OMP_NUM_THREADS=14 \
CUDA_VISIBLE_DEVICES=0 \
swift export \
    --model Qwen/Qwen3.5-4B \
    --attn_impl flash_attention_2 \
    --dataset 'AI-ModelScope/alpaca-gpt4-data-zh#500' \
              'AI-ModelScope/alpaca-gpt4-data-en#500' \
    --max_length 2048 \
    --quant_method gptq \
    --quant_bits 4 \
    --output_dir Qwen3.5-4B-GPTQ-Int4
