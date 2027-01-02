# v5 cached_dataset: tokenize a dataset ONCE, save it to disk, then train straight from the cache.
export USE_SWIFT_V5=1

# Stage 1 (--to_cached_dataset) tokenizes once on CPU and saves <output_dir>/train (+ /val); stage 2 reads it
# with --cached_dataset / --cached_val_dataset pointing at those SUBDIRECTORIES and skips encoding. The cache is
# tokenizer-bound (same --model and --template_mode in both stages) and map-style, so not with --streaming.

# --- stage 1: build the cache ---------------------------------------------------------------------
CUDA_VISIBLE_DEVICES=0 \
swift export \
    --model Qwen/Qwen3.5-4B \
    --attn_impl flash_attention_2 \
    --dataset 'swift/self-cognition#2000' \
    --split_dataset_ratio 0.02 \
    --to_cached_dataset true \
    --template_mode train \
    --dataset_num_proc 4 \
    --output_dir ./self_cognition_cached

# --- stage 2: train from the cache ----------------------------------------------------------------
CUDA_VISIBLE_DEVICES=0 \
swift sft \
    --model Qwen/Qwen3.5-4B \
    --cached_dataset ./self_cognition_cached/train \
    --cached_val_dataset ./self_cognition_cached/val \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 8 \
    --warmup_ratio 0.05 \
    --max_length 2048 \
    --eval_strategy steps \
    --eval_steps 20 \
    --save_steps 100 \
    --save_total_limit 2 \
    --output_dir output
