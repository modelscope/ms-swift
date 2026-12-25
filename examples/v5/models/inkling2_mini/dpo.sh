#!/usr/bin/env bash
export USE_SWIFT_V5=1
# inkling2_mini LoRA DPO: offline preference training, no sampler (--parallel_spec fsdp8 on 8 GPUs). Needs
# transformers>=5.24.0; --attn_impl eager is REQUIRED (4D looped mask) so packing/padding_free stay off.
# --beta weights the KL anchor to the reference, which under LoRA is the policy with its adapter disabled.
#
# Layout (fsdp8, offline -- no sampler): [0..7] = one FSDP2 shard group; LoRA reference = adapter-disabled policy
NPROC_PER_NODE=8 \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
swift rl \
    --rlhf_type dpo \
    --model thinkingmachines/Inkling-2-Mini \
    --dataset hjh0119/shareAI-Llama3-DPO-zh-en-emoji#10000 \
    --tuner lora \
    --lora_rank 8 \
    --lora_alpha 32 \
    --lora_dropout 0 \
    --target_modules all-linear \
    --freeze_vit true \
    --freeze_aligner true \
    --torch_dtype bfloat16 \
    --attn_impl eager \
    --beta 0.1 \
    --fsdp fsdp2 \
    --parallel_spec fsdp8 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --gradient_checkpointing true \
    --gradient_checkpointing_kwargs '{"use_reentrant": false}' \
    --learning_rate 1e-4 \
    --warmup_ratio 0.05 \
    --max_length 1024 \
    --num_train_epochs 1 \
    --logging_steps 5 \
    --save_steps 100 \
    --save_total_limit 2 \
    --packing false \
    --report_to tensorboard \
    --output_dir output/inkling2_mini-dpo
