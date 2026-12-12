# v5 deploy: serve an embedding model behind the OpenAI /embeddings route.
export USE_SWIFT_V5=1

# --task_type embedding selects the pooling forward; --use_chat_template false tokenizes the raw text.
# --vllm_enable_prefix_caching false is required: prefix caching fails at startup on a pooling model.
CUDA_VISIBLE_DEVICES=0 \
swift deploy \
    --model google/embeddinggemma-300m \
    --task_type embedding \
    --sampler vllm \
    --use_chat_template false \
    --served_model_name embedder \
    --host 0.0.0.0 \
    --route_prefix /api/v1 \
    --api_key EMPTY \
    --vllm_max_model_len 2048 \
    --vllm_enable_prefix_caching false \
    --vllm_enforce_eager true
