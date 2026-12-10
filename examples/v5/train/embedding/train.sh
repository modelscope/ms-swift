# v5 embedding training (task_type=embedding) with the InfoNCE objective on a single GPU.
export USE_SWIFT_V5=1

# --task_type embedding pools the last token into a vector; --loss infonce contrasts each anchor with the
# other rows of the batch, so --per_device_train_batch_size 8 gives 7 in-batch negatives (keep it >= 8).
# Rows carry `messages` plus `positive_messages` / `negative_messages`, each a LIST of conversations.
#
# Use the registered dataset name (`stsb:positive`) so the InfoNCE preprocessor emits positive_messages.
# Watch pos_sim rising and neg_sim flat/falling. Keep --attn_impl flash_attention_2: the default SDPA path can
# pick a cuDNN kernel whose bf16 backward returns NaN (eager also avoids it).
CUDA_VISIBLE_DEVICES=0 \
swift sft \
    --model Qwen/Qwen3.5-4B \
    --task_type embedding \
    --loss infonce \
    --attn_impl flash_attention_2 \
    --dataset 'stsb:positive#2000' \
    --num_train_epochs 3 \
    --per_device_train_batch_size 8 \
    --learning_rate 5e-5 \
    --warmup_ratio 0.05 \
    --max_length 512 \
    --logging_steps 1 \
    --save_steps 100 \
    --save_total_limit 2 \
    --output_dir output
