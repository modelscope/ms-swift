# v5 sequence packing: concatenate short samples into few dense fixed-length rows.
export USE_SWIFT_V5=1

# --packing true fills rows of --packing_length tokens (keep it <= --max_length); --packing_strategy binpack
# fills greedily for the fewest rows, 'sequential' concatenates in dataset order. Padding-free is turned on
# automatically and --attn_impl flash_attention_2 is required for the block-diagonal attention it needs.
#
# causal_lm only: embedding / reranker / seq_cls pool per sequence and are rejected with packing.
CUDA_VISIBLE_DEVICES=0 \
swift sft \
    --model Qwen/Qwen3.5-4B \
    --dataset 'swift/self-cognition#2000' \
    --packing true \
    --packing_length 1024 \
    --packing_strategy binpack \
    --attn_impl flash_attention_2 \
    --num_train_epochs 1 \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 4 \
    --warmup_ratio 0.05 \
    --max_length 2048 \
    --save_steps 100 \
    --save_total_limit 2 \
    --split_dataset_ratio 0.01 \
    --output_dir output
