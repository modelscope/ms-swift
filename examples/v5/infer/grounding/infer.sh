# v5 GROUNDING (visual object detection) inference with a vision-language model.
export USE_SWIFT_V5=1

# Grounding is plain generation over an image, no special task_type; a VL checkpoint needs --sampler vllm or
# sglang (the transformers sampler loads through AutoModelForCausalLM and rejects a VL config). Each data row
# holds an `<image>` placeholder plus an `images` list; MAX_PIXELS caps the vision tower's image resolution.
CUDA_VISIBLE_DEVICES=0 \
MAX_PIXELS=1003520 \
swift infer \
    --model Qwen/Qwen3.5-4B \
    --attn_impl flash_attention_2 \
    --sampler vllm \
    --dataset examples/v5/infer/data/grounding.jsonl \
    --max_new_tokens 512 \
    --temperature 0 \
    --output_format all \
    --result_path ./output/grounding_infer.jsonl
