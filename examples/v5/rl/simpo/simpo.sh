# v5 SimPO with LoRA: reference-free preference loss on length-normalized log-probs.
export USE_SWIFT_V5=1

# --rlhf_type simpo uses the mean per-token logp as the implicit reward, so no reference model is needed and a
# long answer cannot win by accumulating logp. loss = -log sigmoid(beta * (r_chosen - r_rejected) - gamma).
# Tune --beta (2.0, larger than DPO's since the reward is a mean) with --simpo_gamma (target margin, 1.0).
#
# --ref_model and --reference_free are rejected, and there are no rewards/margins or rewards/accuracies. The
# logged logps/chosen|rejected are sequence sums, not the normalized reward, so read their widening gap.
# The paper trains full-parameter: use --tuner full with a lower learning rate (e.g. 1e-5) for that recipe.
#
# There is no eval loop (--eval_steps / --split_dataset_ratio raise). --padding_free true is supported;
# --attn_impl flash_attention_2 avoids a cuDNN SDPA kernel whose bf16 backward returns NaN.
CUDA_VISIBLE_DEVICES=0 \
swift rl \
    --rlhf_type simpo \
    --model Qwen/Qwen3.5-4B \
    --dataset 'hjh0119/shareAI-Llama3-DPO-zh-en-emoji#10000' \
    --attn_impl flash_attention_2 \
    --beta 2.0 \
    --simpo_gamma 1.0 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 8 \
    --learning_rate 1e-4 \
    --warmup_ratio 0.05 \
    --max_length 2048 \
    --save_steps 100 \
    --save_total_limit 2 \
    --output_dir output
