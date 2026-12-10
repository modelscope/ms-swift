# v5 thinking-mode control: train a hybrid-reasoning model in think or non-think mode.
export USE_SWIFT_V5=1

# --enable_thinking is a template switch on the same weights: true trains the reasoning span as part of the
# target, false trains direct answers, unset follows the checkpoint default (Qwen3 defaults to thinking on).
#
# --preserve_thinking keeps think blocks already in the data verbatim instead of re-deriving them;
# --add_non_thinking_prefix (default true) prepends an empty think block to make a non-thinking turn explicit.
# For a real reasoning run use data whose responses contain rationales, with --preserve_thinking true.
CUDA_VISIBLE_DEVICES=0 \
swift sft \
    --model Qwen/Qwen3-0.6B \
    --enable_thinking true \
    --dataset 'swift/self-cognition#600' \
    --num_train_epochs 3 \
    --gradient_accumulation_steps 8 \
    --warmup_ratio 0.05 \
    --max_length 4096 \
    --save_steps 100 \
    --save_total_limit 2 \
    --split_dataset_ratio 0.01 \
    --output_dir output
