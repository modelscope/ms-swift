# v5 reranker training: a num_labels=1 scoring head over query + document.
export USE_SWIFT_V5=1

# --task_type reranker + --loss pointwise_reranker trains BCE against relevant=1 / irrelevant=0; use
# listwise_reranker for a list-wise softmax, or --task_type generative_reranker to score off the vocab head.
# Rows carry `messages` plus `positive_messages` / `negative_messages`, as in train/embedding.
#
# The head is freshly initialized, so --tuner full. Use the registered name `scidocs-reranking`, not the raw
# MTEB id, so the preprocessor emits those columns; offline fallback: examples/v5/train/data/reranker.jsonl.
CUDA_VISIBLE_DEVICES=0 \
swift sft \
    --model Qwen/Qwen3.5-4B \
    --attn_impl flash_attention_2 \
    --task_type reranker \
    --loss pointwise_reranker \
    --dataset 'scidocs-reranking#2000' \
    --tuner full \
    --num_train_epochs 3 \
    --per_device_train_batch_size 2 \
    --warmup_ratio 0.05 \
    --max_length 512 \
    --logging_steps 1 \
    --save_steps 100 \
    --save_total_limit 2 \
    --output_dir output
