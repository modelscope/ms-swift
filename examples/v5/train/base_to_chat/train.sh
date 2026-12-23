# v5 base -> chat: turn a BASE (pretrained, non-instruct) model into a chat model with full-parameter SFT.
export USE_SWIFT_V5=1

# --model points at the BASE checkpoint (not -Instruct) and --use_chat_template true wraps every row in the
# family's chat template, which is what imposes the turn-taking format. --tuner full updates all weights: a
# base model has no chat behaviour to nudge. For a real conversion use a broad instruction corpus.
CUDA_VISIBLE_DEVICES=0 \
swift sft \
    --model Qwen/Qwen3.5-4B-Base \
    --attn_impl flash_attention_2 \
    --use_chat_template true \
    --dataset 'swift/self-cognition#600' \
    --tuner full \
    --num_train_epochs 3 \
    --gradient_accumulation_steps 8 \
    --warmup_ratio 0.05 \
    --max_length 2048 \
    --save_steps 100 \
    --save_total_limit 2 \
    --split_dataset_ratio 0.01 \
    --output_dir output
