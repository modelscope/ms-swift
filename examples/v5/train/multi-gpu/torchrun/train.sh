# v5 SFT under torchrun: data parallel (dp2), with the sequence-parallel (Ulysses) variant noted.
export USE_SWIFT_V5=1

# --mode local opts into torchrun: NPROC_PER_NODE relaunches the command under torch.distributed.run and the
# mesh is pure data parallel. --per_device_train_batch_size is per rank and must be >= the dp size.
#
# Add --sequence_parallel_size 2 for Ulysses sequence parallel (or --parallel_spec dp2sp2 with
# NPROC_PER_NODE=4), and --deepspeed zero2/zero3 or --fsdp fsdp2 to shard optimizer state / grads / parameters.
#
# --attn_impl flash_attention_2 avoids a cuDNN SDPA kernel whose bf16 backward returns NaN on long rows.
#
# Layout (dp2): [0] rank0 | [1] rank1 -- one full replica per card
#   dp2sp2 on 4 cards: [0][1] = Ulysses sp group of rank0 | [2][3] = sp group of rank1
NPROC_PER_NODE=2 \
CUDA_VISIBLE_DEVICES=0,1 \
swift sft \
    --mode local \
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
