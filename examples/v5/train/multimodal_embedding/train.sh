# v5 multimodal embedding: pool each conversation into a vector and train it with InfoNCE.
export USE_SWIFT_V5=1

# --task_type embedding + --loss infonce, same objective as train/embedding. `<image>` may appear in the
# anchor and in each candidate conversation, with parallel media columns `images` / `positive_images` /
# `negative_images` (list-of-list: outer = candidate conversation, inner = `<image>` tags in it).
#
# MAX_PIXELS caps the tokens the vision tower spends per image. Rows: data/vl_embedding.jsonl; for a real
# run use a multimodal embedding checkpoint (e.g. Qwen/Qwen3-VL-Embedding) and a retrieval dataset.
CUDA_VISIBLE_DEVICES=0 \
MAX_PIXELS=1003520 \
swift sft \
    --model Qwen/Qwen3.5-4B \
    --attn_impl flash_attention_2 \
    --task_type embedding \
    --loss infonce \
    --dataset examples/v5/train/data/vl_embedding.jsonl \
    --num_train_epochs 3 \
    --per_device_train_batch_size 2 \
    --warmup_ratio 0.05 \
    --max_length 2048 \
    --logging_steps 1 \
    --save_steps 100 \
    --save_total_limit 2 \
    --split_dataset_ratio 0 \
    --dataset_num_proc 4 \
    --output_dir output
