# v5 interactive inference (TUI) on multiple GPUs.
export USE_SWIFT_V5=1

# No --dataset => the REPL opens with streaming on. Multi-GPU is tensor parallelism
# (--vllm_tensor_parallel_size 2); the REPL rejects dp>1 because each DP worker would open its own REPL.
#
# Layout (tp2 = engine width, one replica): [0][1] = a single vLLM engine split over both cards
CUDA_VISIBLE_DEVICES=0,1 \
swift infer \
    --model Qwen/Qwen3.5-4B \
    --sampler vllm \
    --vllm_tensor_parallel_size 2 \
    --max_new_tokens 2048 \
    --temperature 0.7 \
    --stream true
