# v5 reward-model training with LoRA: a scalar scorer that online RL later uses as --orm.
export USE_SWIFT_V5=1

# --rlhf_type rm derives task_type=seq_cls with num_labels=1 itself (do not pass them) and trains the pairwise
# loss -log sigmoid(r_chosen - r_rejected) on chosen/rejected data. No policy logprobs and no reference:
# --ref_model and --beta are rejected.
#
# --center_rewards_coefficient (off by default, e.g. 0.01) penalises reward scale drifting away from zero, which
# can destabilise the downstream RL run. --per_device_train_batch_size counts preference pairs.
#
# There is no eval loop (no --split_dataset_ratio / --eval_steps) and no reward-margin metrics: judge by the
# loss falling. --padding_free / --packing are rejected, since the head pools one score per sequence.
# --attn_impl flash_attention_2 avoids a cuDNN SDPA kernel whose bf16 backward returns NaN.
CUDA_VISIBLE_DEVICES=0 \
swift rl \
    --rlhf_type rm \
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
