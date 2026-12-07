#!/usr/bin/env bash
# v5 models / inkling2_mini: LoRA SFT of Inkling-2-Mini (vision-language, looped MoE decoder),
# transformers backend + FSDP2, 8 GPUs through Ray. Ported from
# examples/v4/models/inkling2_mini/transformers_sft.sh; reference-only (not smoke-run in v5).
# Requires transformers>=5.24.0. --attn_impl eager is REQUIRED: the looped sliding attention builds
# a 4D mask, and packing/padding_free are rejected with it (unlike the FA2 convention elsewhere).
# all-linear automatically excludes sink_proj/sconv/message_gate/mlp.gate; the vision tower and
# aligner stay frozen. The v4 custom FSDP wrap json is unnecessary in v5: the loader registers the
# Inkling2Loop wrap classes itself. Megatron backend is unavailable in v5 (no mcore bridge) --
# use the v4 megatron_sft.sh for the EP8 recipe.
set -euo pipefail
export USE_SWIFT_V5=1
export RAY_ADDRESS=${RAY_ADDRESS:-auto}
WORLD=${NPROC_TOTAL:-8}
swift sft \
    --model "${MODEL:-thinkingmachines/Inkling-2-Mini}" --model_type inkling2_loop \
    --dataset "${DATASET:-swift/self-cognition#500}" \
    --tuner lora --lora_rank 8 --lora_alpha 32 --lora_dropout 0 --target_modules all-linear \
    --freeze_vit true --freeze_aligner true \
    --torch_dtype bfloat16 --attn_impl eager \
    --nproc_per_node "${WORLD}" \
    --fsdp fsdp2 --parallel_spec "fsdp${WORLD}" \
    --gradient_checkpointing true --gradient_checkpointing_kwargs '{"use_reentrant": false}' \
    --per_device_train_batch_size 1 --gradient_accumulation_steps 1 \
    --learning_rate 1e-4 --max_length 1024 --num_train_epochs 1 \
    --logging_steps 1 --save_steps 100 --save_total_limit 2 \
    --packing false --report_to tensorboard \
    --output_dir "${OUTPUT_DIR:-output/inkling2_mini-lora-fsdp2}" "$@"
