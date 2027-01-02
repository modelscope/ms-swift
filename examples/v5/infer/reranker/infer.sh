# v5 RERANKER inference: score query/passage relevance with a cross-encoder.
export USE_SWIFT_V5=1

# --task_type reranker reads a (query, passage) pair and emits one score: rows are messages = [user=query,
# assistant=passage], no system turn. --reranker_use_activation (default true) maps the score to [0, 1] via a
# sigmoid; false returns the raw logit. A decoder-only reranker uses --task_type generative_reranker instead.
CUDA_VISIBLE_DEVICES=0 \
swift infer \
    --model BAAI/bge-reranker-base \
    --task_type reranker \
    --sampler transformers \
    --dataset examples/v5/infer/data/reranker.jsonl \
    --max_batch_size 8 \
    --output_format all \
    --result_path ./output/reranker_infer.jsonl
