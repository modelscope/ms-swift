# v5 deploy: serve a reward model (scalar score for a whole conversation) via the classify pooling forward.
export USE_SWIFT_V5=1

# A reward model is seq_cls with --num_labels 1 on a causal backbone, so the pooling runner is pinned with
# --vllm_engine_kwargs and prefix caching is off. Public reward checkpoints ship custom modelling code:
# pass --model_kwargs '{"trust_remote_code":true}'. The client calls /twinkle/encode (see client.py).
CUDA_VISIBLE_DEVICES=0 \
swift deploy \
    --model Shanghai_AI_Laboratory/internlm2-1_8b-reward \
    --task_type seq_cls \
    --num_labels 1 \
    --sampler vllm \
    --model_kwargs '{"trust_remote_code": true}' \
    --vllm_engine_kwargs '{"runner": "pooling"}' \
    --served_model_name reward \
    --host 0.0.0.0 \
    --route_prefix /api/v1 \
    --api_key EMPTY \
    --vllm_enable_prefix_caching false \
    --vllm_enforce_eager true
