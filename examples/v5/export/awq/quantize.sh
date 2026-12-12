# v5 export: AWQ calibration-based quantization (4-bit).
export USE_SWIFT_V5=1

# Calibration method: activation-aware scales are fitted on --dataset, then the packed weights are saved.
# --quant_n_samples is the number of calibration rows, --quant_batch_size rows per forward, --max_length the
# truncation length, --group_size weights per scale. Needs autoawq; CUDA_VISIBLE_DEVICES='' keeps it on CPU.
CUDA_VISIBLE_DEVICES='' \
swift export \
    --model Qwen/Qwen3.5-4B \
    --attn_impl flash_attention_2 \
    --dataset 'AI-ModelScope/alpaca-gpt4-data-zh#500' \
              'AI-ModelScope/alpaca-gpt4-data-en#500' \
    --max_length 2048 \
    --quant_method awq \
    --quant_bits 4 \
    --output_dir Qwen3.5-4B-AWQ
