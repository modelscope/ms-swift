#!/usr/bin/env bash
export USE_SWIFT_V5=1
# DeepSeek-V4.1-Flash-1214 LoRA SFT: Megatron backend, EP8 on one 8-GPU node.
# Text-only self-cognition recipe; the trainer shards the 384 routed experts across the 8 ranks
# and keeps the Engram n-gram tables in host memory. DeepSeek-V4.1 does not support TP/SP, so
# tensor_model_parallel_size stays 1 and expert parallelism carries the model width.
#
# Layout (tp1 pp1 ep8 on 8 ranks): [0]..[7] each hold 1/8 of the routed experts; dense weights
# are replicated. LoRA adapts the attention projections only (the routed experts stay frozen
# and keep their MXFP4 / NVFP4 storage) and trains on the short self-cognition conversations.
#
# Prerequisites: ms-swift v5, mcore-bridge, Megatron-LM with DeepSeek-V4.1 (CSA2 / Engram /
# HybridModel), and the DeepSeek-V4.1-Flash-1214 checkpoint (MXFP4 routed experts + block-32
# FP8 dense weights). fp4_format/fp4_param_gather need Blackwell and TransformerEngine >= 2.7.
#
# TensorBoard curves are written under the run directory's runs/:
#   tensorboard --logdir "${OUTPUT_DIR}"
# Adapter-only checkpoints are saved every 100 steps and at the end (--no_save_optim/--no_save_rng).

MODEL=${MODEL:-deepseek-ai/DeepSeek-V4.1-Flash-1214}
DATASET=${DATASET:-'swift/self-cognition#600'}
OUTPUT_DIR=${OUTPUT_DIR:-output/DeepSeek-V4.1-Flash-1214-sft}
NPROC_PER_NODE=${NPROC_PER_NODE:-8}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-29500}
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}

# DeepSeek-V4.1 runtime / memory setup.
export NGRAM_EMBEDDING_CPU_OFFLOAD=1
export MEGATRON_NO_HIGH_PRECISION_INIT_VAL=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_NVLS_ENABLE=0
export NCCL_MAX_NCHANNELS=8
export NCCL_BUFFSIZE=1048576
export MALLOC_MMAP_THRESHOLD_=131072
export MALLOC_TRIM_THRESHOLD_=131072
export MALLOC_ARENA_MAX=2

NPROC_PER_NODE=${NPROC_PER_NODE} \
MASTER_ADDR=${MASTER_ADDR} \
MASTER_PORT=${MASTER_PORT} \
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} \
swift sft \
    --backend megatron \
    --model "${MODEL}" \
    --torch_dtype bfloat16 \
    --attn_impl flash \
    --masked_softmax_fusion false \
    --language_model_only true \
    --fp4_format e2m1 \
    --fp4_param_gather true \
    --megatron_extra_kwargs '{"dspark_block_size": 0}' \
    --dataset "${DATASET}" \
    --tuner lora \
    --lora_rank 16 \
    --lora_alpha 32 \
    --lora_dropout 0.0 \
    --target_modules linear_q_down_proj linear_q_up_proj linear_kv_proj linear_proj \
    --tensor_model_parallel_size 1 \
    --pipeline_model_parallel_size 1 \
    --expert_model_parallel_size 8 \
    --micro_batch_size 1 \
    --global_batch_size 8 \
    --max_length 2048 \
    --padding_free true \
    --recompute_granularity full \
    --recompute_method uniform \
    --recompute_num_layers 1 \
    --gradient_accumulation_fusion false \
    --learning_rate 1e-4 \
    --min_lr 1e-5 \
    --warmup_ratio 0.05 \
    --lr_decay_style cosine \
    --weight_decay 0.0 \
    --num_train_epochs 3 \
    --logging_steps 1 \
    --save_steps 100 \
    --save_total_limit 2 \
    --no_save_optim true \
    --no_save_rng true \
    --report_to tensorboard \
    --output_dir "${OUTPUT_DIR}" \
    "$@"
