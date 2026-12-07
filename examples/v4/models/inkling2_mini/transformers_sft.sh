export USE_SWIFT_V5=0
# 8 * B200, FSDP2, LoRA; measured 1.67 s/it, 21.3 GiB peak (L=1024).
# Without `--fsdp` (8-GPU DDP) it is 1.27 s/it at 59.4 GiB.
# Do not enable padding_free/packing: eager attention takes a 4D mask, and the arguments reject it.
NPROC_PER_NODE=${NPROC_PER_NODE:-8} \
swift sft \
    --tuner_type lora \
    --model thinkingmachines/Inkling-2-Mini \
    --dataset "${DATASET:-swift/self-cognition#500}" \
    --target_modules all-linear \
    --lora_rank 8 \
    --lora_alpha 32 \
    --lora_dropout 0 \
    --torch_dtype bfloat16 \
    --attn_impl eager \
    --gradient_checkpointing true \
    --gradient_checkpointing_kwargs '{"use_reentrant": false}' \
    --fsdp examples/v4/models/inkling2_mini/fsdp2_inkling2.json \
    --max_length 1024 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 1 \
    --num_train_epochs 1 \
    --learning_rate 1e-4 \
    --logging_steps 1 \
    --save_steps 100 \
    --save_total_limit 2 \
    --output_dir output/inkling2_mini_transformers "$@"

# `all-linear` maps to the six attention projections here; expert LoRA is Megatron-only.
# ZeRO needs the same non-reentrant checkpointing, plus DeepSpeed >= 0.19.3.
