# v5 export: GPTQ-v2 calibration-based quantization (4-bit).
export USE_SWIFT_V5=1

# Same calibration flow as ../gptq/ with --quant_method gptq_v2 (the newer checkpoint format); needs
# gptqmodel. OMP_NUM_THREADS=14 avoids an AutoGPTQ threading issue. Run with CUDA_VISIBLE_DEVICES='' to keep
# calibration off the GPU.
OMP_NUM_THREADS=14 \
CUDA_VISIBLE_DEVICES=0 \
swift export \
    --model Qwen/Qwen3.5-4B \
    --attn_impl flash_attention_2 \
    --dataset 'AI-ModelScope/alpaca-gpt4-data-zh#500' \
              'AI-ModelScope/alpaca-gpt4-data-en#500' \
    --max_length 2048 \
    --quant_method gptq_v2 \
    --quant_bits 4 \
    --output_dir Qwen3.5-4B-GPTQ-V2-Int4
