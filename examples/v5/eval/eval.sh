# v5 eval: score a model on an EvalScope Native benchmark.
export USE_SWIFT_V5=1

# --sampler picks the engine (vllm / sglang / transformers); --eval_dataset names a benchmark (gsm8k, mmlu,
# arc) and --eval_limit caps the samples. --eval_num_proc is the request concurrency, generation settings go
# in --eval_generation_config, and --eval_output_dir / --result_jsonl are where the reports land.
CUDA_VISIBLE_DEVICES=0 \
swift eval \
    --model Qwen/Qwen3.5-4B \
    --attn_impl flash_attention_2 \
    --sampler vllm \
    --eval_dataset gsm8k \
    --eval_limit 10 \
    --eval_num_proc 16 \
    --eval_generation_config '{"max_tokens": 1024, "temperature": 0.0}' \
    --vllm_gpu_memory_utilization 0.85 \
    --eval_output_dir ./eval_output \
    --result_jsonl ./eval_output/results.jsonl
