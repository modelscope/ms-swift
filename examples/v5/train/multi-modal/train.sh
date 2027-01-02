# v5 image-text multimodal SFT (Qwen3.5, multimodal) with LoRA on a single GPU.
export USE_SWIFT_V5=1

# Template and model_type come from the checkpoint. Each data row is a `messages` conversation with an
# `<image>` placeholder plus a parallel `images` list (URL or local path); MAX_PIXELS caps the per-image token
# budget of the vision tower. 'OK-VQA_train#2000' takes a 2000-row slice; offline data: ../data/vl.jsonl.
CUDA_VISIBLE_DEVICES=0 \
MAX_PIXELS=1003520 \
swift sft \
    --model Qwen/Qwen3.5-4B \
    --attn_impl flash_attention_2 \
    --dataset 'OK-VQA_train#2000' \
    --num_train_epochs 3 \
    --gradient_accumulation_steps 4 \
    --warmup_ratio 0.05 \
    --max_length 4096 \
    --save_steps 100 \
    --save_total_limit 2 \
    --split_dataset_ratio 0 \
    --dataset_num_proc 4 \
    --output_dir output
