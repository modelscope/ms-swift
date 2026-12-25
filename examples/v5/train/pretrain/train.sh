# v5 continued PRETRAINING (causal_lm on raw text), full-parameter, on a single GPU.
export USE_SWIFT_V5=1

# `swift pt` pins causal_lm + use_chat_template=false + loss_scale='all', so every token of each document is
# a target: the dataset is raw text, one document per row (a `text` column). --learning_rate stays small to
# keep the pretrained distribution. For a real corpus add --streaming true --packing true and more GPUs.
CUDA_VISIBLE_DEVICES=0 \
swift pt \
    --model Qwen/Qwen3.5-4B-Base \
    --attn_impl flash_attention_2 \
    --dataset examples/v5/train/data/pretrain.jsonl \
    --tuner full \
    --num_train_epochs 5 \
    --learning_rate 2e-5 \
    --warmup_ratio 0.05 \
    --max_length 1024 \
    --logging_steps 1 \
    --save_steps 100 \
    --save_total_limit 2 \
    --split_dataset_ratio 0 \
    --dataset_num_proc 4 \
    --output_dir output
