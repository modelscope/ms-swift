# v5 export: precompute (tokenize) a dataset once and cache it to disk.
export USE_SWIFT_V5=1

# --to_cached_dataset tokenizes once (CPU only, no model) and saves under <output_dir>/train (+ /val when
# --split_dataset_ratio > 0); training then reads it with --cached_dataset <output_dir>/train and the same
# tokenizer. --template_mode picks the objective: 'train', 'rlhf' (chosen+rejected) or 'kto' (chosen+label).
swift export \
    --model Qwen/Qwen3.5-4B \
    --attn_impl flash_attention_2 \
    --dataset 'swift/Chinese-Qwen3-235B-2507-Distill-data-110k-SFT' \
    --dataset_num_proc 64 \
    --split_dataset_ratio 0.01 \
    --to_cached_dataset true \
    --template_mode train \
    --output_dir ./qwen3_5_cached_dataset
