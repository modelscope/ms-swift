# v5 EMBEDDING inference: turn each input into one pooled vector.
export USE_SWIFT_V5=1

# --task_type embedding selects the pooling head; --sampler transformers forwards each row through HF
# (vllm/sglang use their own encode). Data is one text per row (messages = [user=text]); each row's
# `response` is the vector as a list of floats, width = the model's hidden_size.
CUDA_VISIBLE_DEVICES=0 \
swift infer \
    --model google/embeddinggemma-300m \
    --task_type embedding \
    --sampler transformers \
    --dataset examples/v5/infer/data/embedding.jsonl \
    --max_batch_size 8 \
    --output_format all \
    --result_path ./output/embedding_infer.jsonl
