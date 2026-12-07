#!/usr/bin/env bash
# v5 models / qwen4_moe: LoRA SFT of Qwen4-35B-A3B, transformers backend + FSDP2, 8 GPUs through Ray.
# Ported from examples/v4/models/qwen4_moe/fsdp2_sft.sh; reference-only (35B-A3B uncached, not smoke-run).
# v5 deltas: --tuner_type -> --tuner; recomputation is --gradient_checkpointing (twinkle drives it,
# the v4 fsdp2.json activation_checkpointing key does not exist in v5); the indexer is excluded from
# all-linear automatically. Megatron backend is unavailable in v5 (no mcore bridge for qwen4_moe) --
# use the v4 megatron_sft.sh for the EP8 recipe.
# Training defaults to ray: join every node to one Ray cluster, then run this ONCE on the head.
set -euo pipefail
export USE_SWIFT_V5=1
export RAY_ADDRESS=${RAY_ADDRESS:-auto}
WORLD=${NPROC_TOTAL:-8}
# The frozen PLE n-gram table (~20B params) stays on host memory, out of the optimizer and FSDP shards.
NGRAM_EMBEDDING_CPU_OFFLOAD=1 \
PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' \
swift sft \
    --model "${MODEL:-Qwen/Qwen4-35B-A3B}" --model_type qwen4_moe \
    --dataset "${DATASET:-AI-ModelScope/alpaca-gpt4-data-en#2000}" \
    --tuner lora --lora_rank 8 --lora_alpha 32 --target_modules all-linear \
    --experts_impl grouped_mm --router_aux_loss_coef 1e-3 \
    --torch_dtype bfloat16 --attn_impl sdpa \
    --nproc_per_node "${WORLD}" \
    --fsdp fsdp2 --parallel_spec "fsdp${WORLD}" \
    --per_device_train_batch_size 1 --gradient_accumulation_steps 1 \
    --gradient_checkpointing true --learning_rate 1e-4 \
    --max_length 2048 --num_train_epochs 1 \
    --logging_steps 1 --save_steps 100 --save_total_limit 2 \
    --packing false --report_to tensorboard \
    --output_dir "${OUTPUT_DIR:-output/Qwen4-35B-A3B-lora-fsdp2}" "$@"
