# v5 CPO with LoRA: DPO's preference margin without a reference, plus a behaviour-cloning term.
export USE_SWIFT_V5=1

# --rlhf_type cpo pushes the chosen completion's logp above the rejected one's with no reference logp subtracted,
# and adds an NLL loss on the chosen response weighted by --cpo_alpha. That term replaces the reference's role
# of keeping the policy sensible, so no second model is loaded: --ref_model and --reference_free are rejected.
#
# Reference-free means no rewards/margins or rewards/accuracies: watch logps/chosen rising and logps/rejected
# falling, i.e. the gap widening. --per_device_train_batch_size counts preference pairs.
#
# There is no eval loop (--eval_steps / --split_dataset_ratio raise). --padding_free true helps on length-varied
# pairs; --attn_impl flash_attention_2 avoids a cuDNN SDPA kernel whose bf16 backward returns NaN.
CUDA_VISIBLE_DEVICES=0 \
swift rl \
    --rlhf_type cpo \
    --model Qwen/Qwen3.5-4B \
    --dataset 'hjh0119/shareAI-Llama3-DPO-zh-en-emoji#10000' \
    --attn_impl flash_attention_2 \
    --cpo_alpha 1.0 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 8 \
    --learning_rate 1e-4 \
    --warmup_ratio 0.05 \
    --max_length 2048 \
    --save_steps 100 \
    --save_total_limit 2 \
    --output_dir output
