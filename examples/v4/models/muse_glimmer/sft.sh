export USE_SWIFT_V5=0
# 2 * 65GiB
# Muse-Glimmer-1.5-30B image-text SFT with LoRA: the vision tower and the two-stage aligner stay frozen, so
# only the language model adapts. The 1.5 checkpoint declares max_position_embeddings=1048576, so --max_length
# has to be set explicitly; leaving it to the config would size every row to a million tokens.
# Video rows work the same way (the template expands `<video>` through the processor's video processor);
# `swift/VideoChatGPT` is a registered video dataset if you need one.
# --attn_impl sdpa needs no extra package; the model also supports flash_attention_2 once flash-attn is installed.
CUDA_VISIBLE_DEVICES=0,1 \
NPROC_PER_NODE=2 \
swift sft \
    --model meta-models/Muse-Glimmer-1.5-30B \
    --dataset 'swift/OK-VQA_train#64' \
    --split_dataset_ratio 0 \
    --tuner_type lora \
    --lora_rank 8 \
    --lora_alpha 32 \
    --target_modules all-linear \
    --freeze_vit true \
    --freeze_aligner true \
    --torch_dtype bfloat16 \
    --attn_impl sdpa \
    --max_length 2048 \
    --max_steps 4 \
    --num_train_epochs 1 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 4 \
    --learning_rate 1e-4 \
    --warmup_ratio 0.05 \
    --logging_steps 1 \
    --save_steps 1000 \
    --save_total_limit 1 \
    --dataset_num_proc 4 \
    --output_dir output/muse-glimmer-1.5-30b-sft
