# v5 KTO with LoRA: preference learning from unpaired good / bad completions.
export USE_SWIFT_V5=1

# --rlhf_type kto needs one completion per row plus a boolean `label` (true = desirable), not a chosen/rejected
# pair. The loss raises the implicit reward beta * (logp_policy - logp_reference) of desirable rows and lowers
# it for undesirable ones, each measured against a detached KL estimate over a mismatched batch.
#
# --desirable_weight / --undesirable_weight (both 1.0) rebalance the two branches on a lopsided dataset.
# KTO cannot be reference-free (--reference_free is rejected); under LoRA the reference is the base with the
# adapter disabled, so no extra card, and --ref_model is rejected.
#
# Unpaired means no reward margin / accuracy: judge by the loss falling with finite grad_norm. There is no eval
# loop (--eval_steps / --split_dataset_ratio raise). --padding_free true is supported; --attn_impl
# flash_attention_2 avoids a cuDNN SDPA kernel whose bf16 backward returns NaN.
CUDA_VISIBLE_DEVICES=0 \
swift rl \
    --rlhf_type kto \
    --model Qwen/Qwen3.5-4B \
    --dataset 'AI-ModelScope/ultrafeedback-binarized-preferences-cleaned-kto#10000' \
    --attn_impl flash_attention_2 \
    --desirable_weight 1.0 \
    --undesirable_weight 1.0 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 8 \
    --learning_rate 1e-4 \
    --warmup_ratio 0.05 \
    --max_length 2048 \
    --save_steps 100 \
    --save_total_limit 2 \
    --output_dir output
