#!/usr/bin/env bash
# STATUS: Tested on one A2 node with eight 910B3 devices for two epochs and a final LoRA adapter save.
set -euo pipefail

export USE_SWIFT_V5=1
export TASK_QUEUE_ENABLE=2
export CPU_AFFINITY_CONF=2
export PYTORCH_NPU_ALLOC_CONF='expandable_segments:True'

NNODES=1 NPROC_PER_NODE=8 \
swift sft \
    --mode local \
    --fsdp fsdp2 \
    --parallel_spec fsdp8 \
    --memory_efficient_init false \
    --model "${MODEL_PATH:-Qwen/Qwen3-32B}" \
    --tuner lora \
    --dataset 'swift/self-cognition#1000' \
    --torch_dtype bfloat16 \
    --per_device_train_batch_size 10 \
    --gradient_accumulation_steps 2 \
    --gradient_checkpointing true \
    --gradient_checkpointing_kwargs '{"use_reentrant": false}' \
    --max_length 1200 \
    --num_train_epochs 2 \
    --eval_strategy no \
    --save_steps 500 \
    --logging_steps 1 \
    --dataloader_num_workers 8 \
    --dataset_num_proc 8 \
    --save_total_limit 2 \
    --save_only_model true \
    --output_dir "${OUTPUT_DIR:-output/ascend/qwen3-32b-fsdp2-a2}" \
    --attn_impl 'flash_attention_2' \
    --packing true
