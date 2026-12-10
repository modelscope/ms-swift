# v5 padding-free training: flatten a batch into one sequence so no pad tokens are computed.
export USE_SWIFT_V5=1

# --padding_free true concatenates the batch into a [1, sum_len] row with per-sample position_ids; the result
# equals the padded batch but skips padding, so throughput rises with uneven sample lengths. It requires
# --attn_impl flash_attention_2 (only the varlen kernel honours the layout) and is causal_lm-only.
#
# Unlike --packing, samples stay 1:1 with the dataset -- padding is removed at collate time, not across rows.
CUDA_VISIBLE_DEVICES=0 \
swift sft \
    --model Qwen/Qwen3.5-4B \
    --dataset 'swift/self-cognition#2000' \
    --padding_free true \
    --attn_impl flash_attention_2 \
    --num_train_epochs 1 \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 4 \
    --warmup_ratio 0.05 \
    --max_length 2048 \
    --save_steps 100 \
    --save_total_limit 2 \
    --split_dataset_ratio 0.01 \
    --output_dir output
