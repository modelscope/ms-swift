# v5 deploy: serve a model as an OpenAI endpoint.
export USE_SWIFT_V5=1

# --sampler picks the engine; --served_model_name is the `model` clients pass. The endpoint is
# {--route_prefix}/chat/completions. --mode ray attaches to an existing cluster instead of starting one.
# Generation knobs (temperature / top_p / max_new_tokens) are request parameters, not deploy flags.
#
# Layout (no --parallel_spec -> deploy pins dp1 instead of filling the machine):
#   [0] = one vLLM replica | [1][2][3] idle; --parallel_spec dp4 gives one replica per card, tp2dp2 two 2-card ones
CUDA_VISIBLE_DEVICES=0,1,2,3 \
swift deploy \
    --model Qwen/Qwen3.5-4B \
    --sampler vllm \
    --served_model_name policy \
    --host 0.0.0.0 \
    --route_prefix /api/v1 \
    --api_key EMPTY \
    --vllm_gpu_memory_utilization 0.85
