#!/usr/bin/env bash
# Qwen4-35B-A3B LoRA SFT on a single Ascend host. Defaults run a two-NPU smoke test.
# Activate the Ascend Megatron environment with this checkout and flash-linear-attention[npu]==0.6.1 installed.
set -euo pipefail

MODEL_PATH=${MODEL_PATH:?Set MODEL_PATH to the local Qwen4-35B-A3B checkpoint directory}
DATASET_PATH=${DATASET_PATH:?Set DATASET_PATH to a text SFT dataset such as /path/to/train.jsonl}
OUTPUT_DIR=${OUTPUT_DIR:-megatron_output/Qwen4-35B-A3B-npu-lora}
MAX_LENGTH=${MAX_LENGTH:-256}
TRAIN_ITERS=${TRAIN_ITERS:-2}
SAVE_STEPS=${SAVE_STEPS:-$TRAIN_ITERS}

export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-0,1}
IFS=, read -r -a visible_devices <<< "$ASCEND_RT_VISIBLE_DEVICES"
export NPROC_PER_NODE=${NPROC_PER_NODE:-${#visible_devices[@]}}
export NNODES=1 NODE_RANK=0
export MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
export HCCL_CONNECT_TIMEOUT=${HCCL_CONNECT_TIMEOUT:-600}
export PYTORCH_NPU_ALLOC_CONF=${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}
export USE_MCORE_GDN=1
export NGRAM_EMBEDDING_CPU_OFFLOAD=1
export QSA_SPARSE_KERNEL=0

exec megatron sft \
    --model "$MODEL_PATH" \
    --model_type qwen4_moe \
    --dataset "$DATASET_PATH" \
    --tuner_type lora \
    --lora_rank 8 \
    --lora_alpha 32 \
    --lora_dropout 0 \
    --target_modules in_proj out_proj linear_proj linear_qkv \
    --freeze_vit true \
    --freeze_aligner true \
    --tensor_model_parallel_size 1 \
    --expert_model_parallel_size "${EXPERT_MODEL_PARALLEL_SIZE:-$NPROC_PER_NODE}" \
    --expert_tensor_parallel_size 1 \
    --pipeline_model_parallel_size 1 \
    --context_parallel_size 1 \
    --mtp_num_layers 0 \
    --bf16 true \
    --attention_backend flash \
    --padding_free false \
    --packing false \
    --moe_grouped_gemm true \
    --moe_permute_fusion false \
    --moe_aux_loss_coeff 1e-3 \
    --gradient_accumulation_fusion false \
    --masked_softmax_fusion false \
    --micro_batch_size 1 \
    --global_batch_size "${GLOBAL_BATCH_SIZE:-$NPROC_PER_NODE}" \
    --recompute_granularity full \
    --recompute_method uniform \
    --recompute_num_layers 1 \
    --max_length "$MAX_LENGTH" \
    --lr 1e-4 \
    --train_iters "$TRAIN_ITERS" \
    --logging_steps 1 \
    --eval_iters 0 \
    --split_dataset_ratio 0 \
    --dataloader_num_workers 1 \
    --dataset_num_proc 1 \
    --streaming true \
    --save_safetensors true \
    --merge_lora false \
    --no_save_optim true \
    --no_save_rng true \
    --save_steps "$SAVE_STEPS" \
    --output_dir "$OUTPUT_DIR"
