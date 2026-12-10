# v5 streaming: read the dataset as a lazy stream instead of loading it up front.
export USE_SWIFT_V5=1

# --streaming true pulls, encodes and batches rows on the fly, so memory stays flat; lazy_tokenize is implied
# and --shuffle_buffer_size sets the rolling buffer shuffled in place. A stream has no length, so bound the run
# with --max_steps rather than --num_train_epochs, and use --val_dataset instead of --split_dataset_ratio.
#
# --truncation_strategy delete drops rows over --max_length; the default rejects them with an error, which a
# stream cannot avoid up front. Other values: left / right truncate, split chunks the row.
CUDA_VISIBLE_DEVICES=0 \
swift sft \
    --model Qwen/Qwen3.5-4B \
    --attn_impl flash_attention_2 \
    --dataset 'swift/Chinese-Qwen3-235B-2507-Distill-data-110k-SFT' \
    --streaming true \
    --max_steps 50 \
    --truncation_strategy delete \
    --gradient_accumulation_steps 4 \
    --warmup_ratio 0.05 \
    --max_length 4096 \
    --save_steps 100 \
    --save_total_limit 2 \
    --split_dataset_ratio 0 \
    --output_dir output
