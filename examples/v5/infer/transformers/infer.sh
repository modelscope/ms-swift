# v5 batch inference with the transformers (HF) backend over a DATASET.
export USE_SWIFT_V5=1

# --sampler transformers is the plain HF engine ('pt' is an alias) and batches --max_batch_size requests per
# call; vllm/sglang do their own continuous batching. A --dataset makes it a batch run writing --result_path.
# --adapters loads trained adapters (optionally name=path) and restores the base model from their args.json.
# Qwen3.5-4B is thinking-first (its checkpoint jinja defaults enable_thinking to True): with a small
# --max_new_tokens the whole budget goes into reasoning and the empty-answer rows are dropped. Pair the
# budget with --enable_thinking false so every prompt yields a visible answer within --max_new_tokens.
CUDA_VISIBLE_DEVICES=0 \
swift infer \
    --model Qwen/Qwen3.5-4B \
    --attn_impl flash_attention_2 \
    --sampler transformers \
    --dataset 'AI-ModelScope/alpaca-gpt4-data-zh#500' \
    --max_batch_size 8 \
    --max_new_tokens 1024 \
    --enable_thinking false \
    --temperature 0.7 \
    --output_format all \
    --result_path ./output/transformers_infer.jsonl
