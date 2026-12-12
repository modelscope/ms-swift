#!/bin/bash
# Ascend NPU (8/16-NPU) FSDP2 + LoRA SFT for Qwen4-35B-A3B (qwen4_moe).
# Run from ms-swift repo root:
#   bash examples/ascend/train/qwen4_moe/qwen4_moe_35b_lora_fsdp2.sh
#
# Examples:
#   # 8-NPU short smoke run with local checkpoint:
#   MODEL=/path/to/Qwen4-35B-A3B MAX_STEPS=3 bash examples/ascend/train/qwen4_moe/qwen4_moe_35b_lora_fsdp2.sh
#   # 16-NPU Atlas 800T A3 run:
#   NPROC_PER_NODE=16 ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 \
#       bash examples/ascend/train/qwen4_moe/qwen4_moe_35b_lora_fsdp2.sh
#
# Target modules are anchored via --target_regex to match the vLLM-Ascend LoRA serving
# contract (QSA full attention, GDN linear attention, and MoE shared expert under
# model[.language_model].layers.*) and guarantee zero leak into visual, merger, QSA indexer,
# hyper_connection, PLE key_proj/value_proj, shared_expert_gate, mlp.gate, mtp, or lm_head.

set -euo pipefail

export TASK_QUEUE_ENABLE=2
export CPU_AFFINITY_CONF=2
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export NGRAM_EMBEDDING_CPU_OFFLOAD="${NGRAM_EMBEDDING_CPU_OFFLOAD:-1}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-.triton_cache}"
mkdir -p "${TRITON_CACHE_DIR}"

MODEL="${MODEL:-Qwen/Qwen4-35B-A3B}"
DATASET="${DATASET:-AI-ModelScope/alpaca-gpt4-data-en#2000}"
LOG_DIR="${LOG_DIR:-output/Qwen4-35B-A3B-lora-fsdp2}"
MAX_LENGTH="${MAX_LENGTH:-2048}"
MAX_STEPS="${MAX_STEPS:--1}"

if [ -z "${NPROC_PER_NODE:-}" ]; then
    if [ -n "${ASCEND_RT_VISIBLE_DEVICES:-}" ]; then
        IFS=',' read -ra _visible_devices <<< "${ASCEND_RT_VISIBLE_DEVICES}"
        NPROC_PER_NODE="${#_visible_devices[@]}"
    else
        NPROC_PER_NODE=8
    fi
fi

if [ -z "${ASCEND_RT_VISIBLE_DEVICES:-}" ]; then
    _default_devices=()
    for ((i = 0; i < NPROC_PER_NODE; i++)); do
        _default_devices+=("${i}")
    done
    ASCEND_RT_VISIBLE_DEVICES="$(IFS=,; echo "${_default_devices[*]}")"
fi

if [ -z "${SAVE_STEPS:-}" ]; then
    if [ "${MAX_STEPS}" -gt 0 ] 2>/dev/null; then
        SAVE_STEPS="${MAX_STEPS}"
    else
        SAVE_STEPS=100
    fi
fi

mkdir -p "${LOG_DIR}"

ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES}" \
NPROC_PER_NODE="${NPROC_PER_NODE}" \
swift sft \
    --model "${MODEL}" \
    --model_type qwen4_moe \
    --tuner_type lora \
    --lora_rank 8 \
    --lora_alpha 32 \
    --target_regex '^model\.(?:language_model\.)?layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|linear_attn\.(in_proj_qkv|in_proj_z|in_proj_b|in_proj_a|out_proj)|mlp\.shared_expert\.(gate_proj|up_proj|down_proj))$' \
    --freeze_vit true \
    --freeze_aligner true \
    --dataset "${DATASET}" \
    --load_from_cache_file true \
    --torch_dtype bfloat16 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 1 \
    --gradient_checkpointing false \
    --router_aux_loss_coef 1e-3 \
    --learning_rate 1e-4 \
    --warmup_ratio 0.05 \
    --max_length "${MAX_LENGTH}" \
    --max_steps "${MAX_STEPS}" \
    --num_train_epochs 1 \
    --eval_strategy no \
    --save_strategy steps \
    --save_steps "${SAVE_STEPS}" \
    --logging_strategy steps \
    --logging_steps 1 \
    --dataloader_num_workers 4 \
    --dataset_num_proc 8 \
    --save_only_model true \
    --output_dir "${LOG_DIR}" \
    --report_to none \
    --attn_impl sdpa \
    --packing false \
    --use_logits_to_keep true \
    --fsdp "./examples/ascend/train/qwen4_moe/qwen4_moe_fsdp2.json" \
    "$@"
