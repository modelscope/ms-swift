# v5 batch inference on the SGLang engine (tensor-parallel).
export USE_SWIFT_V5=1

# Needs SGLang installed (pip install "sglang[all]"). Engine knobs take the sglang_ prefix: --sglang_tp_size
# (tensor parallel), --sglang_mem_fraction_static (vLLM's gpu_memory_utilization), --sglang_context_length,
# --sglang_dp_size / --sglang_ep_size. A --dataset makes it a batch run writing --result_path.
CUDA_VISIBLE_DEVICES=0,1 \
swift infer \
    --model Qwen/Qwen3-8B \
    --sampler sglang \
    --dataset 'AI-ModelScope/alpaca-gpt4-data-zh#2000' \
    --sglang_tp_size 2 \
    --sglang_mem_fraction_static 0.85 \
    --sglang_context_length 8192 \
    --max_new_tokens 2048 \
    --temperature 0.7 \
    --output_format all \
    --result_path ./output/sglang_infer.jsonl
