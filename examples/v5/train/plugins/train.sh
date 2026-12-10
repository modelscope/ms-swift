# v5 plugins: load a custom training callback with --external_plugins and select it with --callbacks.
export USE_SWIFT_V5=1

# --external_plugins imports my_plugin.py before anything is built, so its registered name
# 'progress_printer' resolves when --callbacks installs it. Watch `[progress_printer] ...` lines in the log.
# The eval split below (eval_strategy/eval_steps + split_dataset_ratio) makes its on_evaluate hook fire.
#
# reward / tool / sampler plugins load through the same --external_plugins flag; see examples/v5/rl and infer.
CUDA_VISIBLE_DEVICES=0 \
swift sft \
    --model Qwen/Qwen3.5-4B \
    --attn_impl flash_attention_2 \
    --external_plugins examples/v5/train/plugins/my_plugin.py \
    --callbacks progress_printer \
    --dataset 'swift/self-cognition#600' \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 8 \
    --warmup_ratio 0.05 \
    --max_length 2048 \
    --eval_strategy steps \
    --eval_steps 20 \
    --save_steps 100 \
    --save_total_limit 2 \
    --split_dataset_ratio 0.05 \
    --output_dir output
