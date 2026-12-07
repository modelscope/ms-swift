#!/usr/bin/env bash
# v5 models / inkling2_mini: LoRA DPO of Inkling-2-Mini, offline preference training through Ray
# (no sampler). Reference-only (not smoke-run in v5). Requires transformers>=5.24.0.
# Under LoRA the frozen reference is the policy's own base weights with the adapter disabled --
# no second model, no extra GPUs. --attn_impl eager is REQUIRED (4D looped-attention mask);
# packing/padding_free stay off. Judge convergence by rewards/margins and rewards/accuracies.
set -euo pipefail
export USE_SWIFT_V5=1
export RAY_ADDRESS=${RAY_ADDRESS:-auto}
WORLD=${NPROC_TOTAL:-8}
swift rl \
    --rlhf_type dpo \
    --model "${MODEL:-thinkingmachines/Inkling-2-Mini}" --model_type inkling2_loop \
    --dataset "${DATASET:-hjh0119/shareAI-Llama3-DPO-zh-en-emoji#10000}" \
    --tuner lora --lora_rank 8 --lora_alpha 32 --lora_dropout 0 --target_modules all-linear \
    --freeze_vit true --freeze_aligner true \
    --torch_dtype bfloat16 --attn_impl eager \
    --beta 0.1 \
    --nproc_per_node "${WORLD}" \
    --fsdp fsdp2 --parallel_spec "fsdp${WORLD}" \
    --per_device_train_batch_size 1 --gradient_accumulation_steps 8 \
    --gradient_checkpointing true --gradient_checkpointing_kwargs '{"use_reentrant": false}' \
    --learning_rate 1e-4 --warmup_ratio 0.05 --max_length 1024 --num_train_epochs 1 \
    --logging_steps 5 --save_steps 100 --save_total_limit 2 \
    --packing false --report_to tensorboard \
    --output_dir "${OUTPUT_DIR:-output/inkling2_mini-dpo}" "$@"
