# v5 ORPO with LoRA: SFT and preference alignment in one stage, no reference model.
export USE_SWIFT_V5=1

# --rlhf_type orpo trains loss = NLL(chosen) + lambda_orpo * odds_ratio_penalty: the SFT term anchors the policy
# to the preferred answer while the odds-ratio term separates chosen from rejected. --beta carries lambda_orpo
# (default 0.1); a larger value leans harder on preference separation relative to the SFT term.
#
# No reference is loaded, so --ref_model and --reference_free are rejected, and there are no rewards/margins or
# rewards/accuracies. Read the widening gap between logps/chosen and logps/rejected for the preference signal;
# the loss itself mixes the SFT fit with the odds-ratio separation.
#
# There is no eval loop (--eval_steps / --split_dataset_ratio raise). --padding_free true is supported;
# --attn_impl flash_attention_2 avoids a cuDNN SDPA kernel whose bf16 backward returns NaN.
CUDA_VISIBLE_DEVICES=0 \
swift rl \
    --rlhf_type orpo \
    --model Qwen/Qwen3.5-4B \
    --dataset 'hjh0119/shareAI-Llama3-DPO-zh-en-emoji#10000' \
    --attn_impl flash_attention_2 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 8 \
    --learning_rate 1e-4 \
    --warmup_ratio 0.05 \
    --max_length 2048 \
    --save_steps 100 \
    --save_total_limit 2 \
    --output_dir output
