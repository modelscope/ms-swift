# v5 SFT with generative evaluation (predict_with_generate) on a single GPU.
export USE_SWIFT_V5=1

# --predict_with_generate true runs an EvalScope benchmark every --eval_steps instead of validation loss:
# --eval_dataset general_qa plus --eval_dataset_args point it at a local {question, answer} jsonl.
# --eval_sampler_backend transformers reuses the training module; vllm/sglang need ray and --parallel_spec dp2.
#
# Layout (no --parallel_spec -> trainer takes every visible card):
#   [0] trainer dp1 + generative eval on the same module (transformers backend, no second engine)
CUDA_VISIBLE_DEVICES=0 \
swift sft \
    --model Qwen/Qwen3.5-4B \
    --attn_impl flash_attention_2 \
    --dataset 'AI-ModelScope/alpaca-gpt4-data-zh#500' \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 8 \
    --warmup_ratio 0.05 \
    --max_length 2048 \
    --predict_with_generate true \
    --eval_strategy steps \
    --eval_steps 50 \
    --eval_dataset general_qa \
    --eval_dataset_args '{"general_qa": {"local_path": "examples/v5/train/data/eval_qa.jsonl"}}' \
    --eval_limit 8 \
    --eval_generation_config '{"max_tokens": 32, "temperature": 0.0}' \
    --eval_sampler_backend transformers \
    --save_steps 100 \
    --output_dir output
