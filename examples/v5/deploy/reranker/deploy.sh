# v5 deploy: serve a cross-encoder reranker behind the sampler's classify (pooling) forward.
export USE_SWIFT_V5=1

# --task_type reranker scores a (query, passage) pair; --use_chat_template false tokenizes the raw text.
# --vllm_enable_prefix_caching false is required for a pooling model. There is no OpenAI route for classify:
# the client calls {route_prefix}/sampler/{name}/twinkle/encode directly (see client.py).
CUDA_VISIBLE_DEVICES=0 \
swift deploy \
    --model BAAI/bge-reranker-base \
    --task_type reranker \
    --sampler vllm \
    --use_chat_template false \
    --served_model_name reranker \
    --host 0.0.0.0 \
    --route_prefix /api/v1 \
    --api_key EMPTY \
    --vllm_max_model_len 512 \
    --vllm_enable_prefix_caching false \
    --vllm_enforce_eager true
