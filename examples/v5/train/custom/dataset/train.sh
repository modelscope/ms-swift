# v5 custom dataset, declared as DATA (no Python): --custom_dataset_info + a dataset_info JSON.
export USE_SWIFT_V5=1

# --custom_dataset_info takes a dataset_info JSON: each entry names a file/hub id, its subsets and a `columns`
# map from raw column names to query/response. --dataset selects the entry's `dataset_type` key (my_qa here) and
# `dataset_path` resolves relative to the JSON. For a row -> messages transform use --external_plugins instead.
CUDA_VISIBLE_DEVICES=0 \
swift sft \
    --model Qwen/Qwen3.5-4B \
    --attn_impl flash_attention_2 \
    --custom_dataset_info examples/v5/train/custom/dataset/dataset_info.json \
    --dataset my_qa \
    --num_train_epochs 5 \
    --gradient_accumulation_steps 2 \
    --warmup_ratio 0.05 \
    --max_length 1024 \
    --logging_steps 2 \
    --save_steps 100 \
    --save_total_limit 2 \
    --split_dataset_ratio 0.1 \
    --output_dir output
