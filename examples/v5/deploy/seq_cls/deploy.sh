# v5 deploy: serve a text classifier behind the sampler's classify (pooling) forward.
export USE_SWIFT_V5=1

# Point --model at a checkpoint trained by `swift sft --task_type seq_cls` and match --num_labels to it.
# --vllm_enable_prefix_caching false is required for a pooling model; classify has no OpenAI route, so the
# client calls {route_prefix}/sampler/{name}/twinkle/encode directly (see client.py).
CUDA_VISIBLE_DEVICES=0 \
swift deploy \
    --model /path/to/your/seq_cls-checkpoint \
    --task_type seq_cls \
    --num_labels 2 \
    --sampler vllm \
    --use_chat_template false \
    --served_model_name classifier \
    --host 0.0.0.0 \
    --route_prefix /api/v1 \
    --api_key EMPTY \
    --vllm_enable_prefix_caching false \
    --vllm_enforce_eager true
