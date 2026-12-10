# v5 deploy: serve a generation model on the SGLang engine behind the OpenAI /chat/completions route.
export USE_SWIFT_V5=1

# Needs SGLang installed (pip install "sglang[all]"). Engine knobs take the sglang_ prefix: --sglang_tp_size
# is tensor parallel, --sglang_mem_fraction_static is vLLM's gpu_memory_utilization, --sglang_context_length
# caps the sequence. The bare --gpu_memory_utilization spelling is a vLLM knob and is rejected here.
#
# Layout (--sglang_tp_size 2, no replica count written -> dp1): [0][1] = one SGLang engine over both cards
CUDA_VISIBLE_DEVICES=0,1 \
swift deploy \
    --model Qwen/Qwen3-8B \
    --sampler sglang \
    --served_model_name policy \
    --host 0.0.0.0 \
    --route_prefix /api/v1 \
    --api_key EMPTY \
    --sglang_tp_size 2 \
    --sglang_mem_fraction_static 0.85 \
    --sglang_context_length 8192
