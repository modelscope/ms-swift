# v5 eval: score a LoRA adapter, loaded live into the engine.
export USE_SWIFT_V5=1

# --adapters loads a trained checkpoint live on top of --model, with no merge step; only the first adapter
# is scored. Everything else matches eval.sh. To score a merged model, merge first and drop --adapters.
CUDA_VISIBLE_DEVICES=0 \
swift eval \
    --model Qwen/Qwen3.5-4B \
    --attn_impl flash_attention_2 \
    --adapters output/vx-xxx/checkpoint-xxx \
    --sampler vllm \
    --eval_dataset gsm8k \
    --eval_limit 10 \
    --eval_num_proc 16 \
    --eval_generation_config '{"max_tokens": 1024, "temperature": 0.0}' \
    --vllm_gpu_memory_utilization 0.85 \
    --eval_output_dir ./eval_output \
    --result_jsonl ./eval_output/results.jsonl
