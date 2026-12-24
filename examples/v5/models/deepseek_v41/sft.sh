#!/usr/bin/env bash
export USE_SWIFT_V5=1
# DeepSeek-V4.1-Flash-1214 LoRA SFT (Megatron, EP8 on one 8-GPU node).
# V4.1 does not support TP/SP: tensor parallel stays 1 and EP8 shards the 384 experts.
# LoRA adapts the attention projections only; TensorBoard curves land under ${OUTPUT_DIR}/runs.
# SFT leaves MCORE_BRIDGE_V41_FAKE_QAT unset (no rollout logprob alignment needed); GRPO enables it.
#
# Install (conda env, Python 3.12; SFT needs no vLLM):
#   # Megatron-LM with DeepSeek-V4.1 support (PR #10982, pending upstream merge)
#   pip install "git+https://github.com/NVIDIA/Megatron-LM.git@refs/pull/10982/head"
#   pip install -e . && pip install git+https://github.com/modelscope/mcore-bridge.git

MODEL=${MODEL:-deepseek-ai/DeepSeek-V4.1-Flash-1214}
DATASET=${DATASET:-swift/self-cognition#600}
OUTPUT_DIR=${OUTPUT_DIR:-output/DeepSeek-V4.1-Flash-1214-sft}

# Keep the 8-rank checkpoint load within host/CPU limits: trim NCCL channels/buffers and glibc arenas.
export NCCL_NVLS_ENABLE=0 NCCL_MAX_NCHANNELS=8 NCCL_BUFFSIZE=1048576 \
    MALLOC_MMAP_THRESHOLD_=131072 MALLOC_TRIM_THRESHOLD_=131072 MALLOC_ARENA_MAX=2

NPROC_PER_NODE=8 \
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7} \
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
