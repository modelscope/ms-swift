# v5 early stopping (--early_stop_interval N): stop as soon as the eval metric stalls, instead of running all epochs.
export USE_SWIFT_V5=1

# --early_stop_interval 3 stops after 3 evals without improvement (a count of evals, so --eval_steps sets the
# granularity). --metric_for_best_model must be the literal eval key 'eval_loss' and --greater_is_better false
# says lower is better.
#
# --load_best_model_at_end true needs the best step to still exist: --save_steps must equal --eval_steps and
# --save_total_limit must be large enough not to prune it.
CUDA_VISIBLE_DEVICES=0 \
swift sft \
    --model Qwen/Qwen3.5-4B \
    --attn_impl flash_attention_2 \
    --dataset 'swift/self-cognition#600' \
    --num_train_epochs 10 \
    --gradient_accumulation_steps 8 \
    --warmup_ratio 0.05 \
    --max_length 2048 \
    --eval_strategy steps \
    --eval_steps 20 \
    --metric_for_best_model eval_loss \
    --greater_is_better false \
    --load_best_model_at_end true \
    --early_stop_interval 3 \
    --save_steps 20 \
    --save_total_limit 10 \
    --split_dataset_ratio 0.05 \
    --output_dir output
