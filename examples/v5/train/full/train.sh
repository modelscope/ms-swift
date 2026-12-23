# v5 text SFT (causal_lm), FULL-PARAMETER, on a single GPU.
export USE_SWIFT_V5=1

# --tuner full trains every weight, no adapter; the learning rate defaults to 1e-5, ten times smaller than
# LoRA's, so the pretrained weights are not perturbed too hard. --gradient_accumulation_steps multiplies the
# per-device batch into the effective one. A real full run spans several GPUs (see ../multi-gpu).
CUDA_VISIBLE_DEVICES=0 \
swift sft \
    --model Qwen/Qwen3.5-4B \
    --attn_impl flash_attention_2 \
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
