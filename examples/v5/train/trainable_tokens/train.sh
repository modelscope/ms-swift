# v5 trainable_tokens tuner: train only chosen embedding rows, freezing the rest of the model.
export USE_SWIFT_V5=1

# --tuner trainable_tokens requires --trainable_token_indices (int token ids); nothing else gets gradients.
# To learn embeddings for new tokens, extend the vocabulary with --new_special_tokens and list the new ids:
# they start at the pre-extension tokenizer length (248077 for Qwen3.5-4B, so 248077, 248078, ...).
#
# Combine with --tuner lora --trainable_token_indices ... to adapt the model and learn those rows together.
# The ids below are frequent existing tokens, so the demo moves the loss without needing new-token data.
CUDA_VISIBLE_DEVICES=0 \
swift sft \
    --model Qwen/Qwen3.5-4B \
    --attn_impl flash_attention_2 \
    --dataset 'swift/self-cognition#600' \
    --tuner trainable_tokens \
    --trainable_token_indices 9053 532 1719 74455 3710 40 64 951 \
    --num_train_epochs 3 \
    --gradient_accumulation_steps 8 \
    --learning_rate 1e-3 \
    --warmup_ratio 0.05 \
    --max_length 2048 \
    --save_steps 100 \
    --save_total_limit 2 \
    --split_dataset_ratio 0.01 \
    --output_dir output
