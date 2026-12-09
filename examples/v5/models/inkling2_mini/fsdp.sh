#!/usr/bin/env bash
export USE_SWIFT_V5=1
# inkling2_mini LoRA SFT: transformers backend + FSDP2, 8 GPUs through Ray (run once on the head node).
# Reference-only (not smoke-run). Requires transformers>=5.24.0. --attn_impl eager is REQUIRED: the
# looped sliding attention builds a 4D mask, so packing/padding_free are rejected. all-linear auto-excludes
# sink_proj/sconv/message_gate/mlp.gate; the vision tower and aligner stay frozen. The loader registers the
# Inkling2Loop FSDP wrap classes itself (no v4 custom wrap json needed). Multi-node: join one Ray cluster first.
NPROC_PER_NODE=8 \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
swift sft \
    --model thinkingmachines/Inkling-2-Mini \
    --dataset swift/self-cognition#500 \
    --tuner lora \
    --lora_rank 8 \
    --lora_alpha 32 \
    --lora_dropout 0 \
    --target_modules all-linear \
    --freeze_vit true \
    --freeze_aligner true \
    --torch_dtype bfloat16 \
    --attn_impl eager \
    --fsdp fsdp2 \
    --parallel_spec fsdp8 \
    --gradient_checkpointing true \
    --gradient_checkpointing_kwargs '{"use_reentrant": false}' \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 1 \
    --learning_rate 1e-4 \
    --max_length 1024 \
    --num_train_epochs 1 \
    --logging_steps 1 \
    --save_steps 100 \
    --save_total_limit 2 \
    --packing false \
    --report_to tensorboard \
    --output_dir output/inkling2_mini-lora-fsdp2
