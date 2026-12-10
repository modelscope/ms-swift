# v5 infer wiring EVERY hand-writable plugin kind from examples/v5/infer/plugin/custom_plugins.py at once.
export USE_SWIFT_V5=1

# --external_plugins imports custom_plugins.py, so --model_type / --template / --dataset / --orm / --tools
# resolve the names registered there; a custom sampler is given by file path (--sampler <file.py>). --model
# still names the checkpoint. --tools requires --max_turns; --num_samples + --output_format all keep scores.
CUDA_VISIBLE_DEVICES=0 \
swift infer \
    --model Qwen/Qwen2.5-0.5B-Instruct \
    --model_type demo_qwen2 \
    --template demo_chatml \
    --external_plugins examples/v5/infer/plugin/custom_plugins.py \
    --dataset demo_synthetic \
    --sampler examples/v5/infer/plugin/custom_sampler.py \
    --orm length_bonus async_length_bonus \
    --tools word_count \
    --max_turns 4 \
    --num_samples 4 \
    --output_format all \
    --max_new_tokens 256 \
    --temperature 1.0 \
    --result_path ./output/custom_plugins_infer.jsonl
