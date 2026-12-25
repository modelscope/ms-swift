# v5 SFT launched through Ray on the transformers backend (mode=ray, 2 data-parallel workers).
export USE_SWIFT_V5=1

# ray is the training default: the driver holds no GPU and the workers take the visible cards, so pure dp
# needs no --parallel_spec. --per_device_train_batch_size is per rank: the global batch is
# per_device x dp x --gradient_accumulation_steps.
#
# --attn_impl flash_attention_2 avoids a cuDNN SDPA kernel whose bf16 backward returns NaN on long rows;
# --attn_impl eager is the fallback where flash-attn is absent.
#
# Layout (pure dp2, no --parallel_spec needed): [0] rank0 | [1] rank1 -- one full model replica per card
CUDA_VISIBLE_DEVICES=0,1 \
swift sft \
    --model Qwen/Qwen3.5-4B \
    --attn_impl flash_attention_2 \
    --dataset 'AI-ModelScope/alpaca-gpt4-data-zh#500' \
    --num_train_epochs 1 \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 4 \
    --warmup_ratio 0.05 \
    --max_length 2048 \
    --save_steps 100 \
    --output_dir output
