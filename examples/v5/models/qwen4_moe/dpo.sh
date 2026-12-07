#!/usr/bin/env bash
# v5 models / qwen4_moe: LoRA DPO of Qwen4-35B-A3B, offline preference training through Ray (no sampler).
# Reference-only (35B-A3B uncached, not smoke-run). Under LoRA the frozen reference is the policy's own
# base weights with the adapter disabled -- no second model, no extra GPUs. The PLE n-gram table stays
# frozen on host memory for both policy and reference forward passes.
# Judge convergence by rewards/margins and rewards/accuracies, not the raw loss (see examples/v5/rl/dpo).
set -euo pipefail
export USE_SWIFT_V5=1
export RAY_ADDRESS=${RAY_ADDRESS:-auto}
WORLD=${NPROC_TOTAL:-8}
NGRAM_EMBEDDING_CPU_OFFLOAD=1 \
PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' \
swift rl \
    --rlhf_type dpo \
    --model "${MODEL:-Qwen/Qwen4-35B-A3B}" --model_type qwen4_moe \
    --dataset "${DATASET:-hjh0119/shareAI-Llama3-DPO-zh-en-emoji#10000}" \
    --tuner lora --lora_rank 8 --lora_alpha 32 --target_modules all-linear \
    --torch_dtype bfloat16 --attn_impl sdpa \
    --beta 0.1 \
    --nproc_per_node "${WORLD}" \
    --fsdp fsdp2 --parallel_spec "fsdp${WORLD}" \
    --per_device_train_batch_size 1 --gradient_accumulation_steps 8 \
    --gradient_checkpointing true --learning_rate 1e-4 --warmup_ratio 0.05 \
    --max_length 2048 --num_train_epochs 1 \
    --logging_steps 5 --save_steps 100 --save_total_limit 2 \
    --packing false --report_to tensorboard \
    --output_dir "${OUTPUT_DIR:-output/Qwen4-35B-A3B-dpo}" "$@"
