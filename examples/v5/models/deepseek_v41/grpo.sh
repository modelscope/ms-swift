#!/usr/bin/env bash
export USE_SWIFT_V5=1
# DeepSeek-V4.1-Flash-1214 LoRA GRPO (Megatron EP8 trainer + vLLM TP8 colocated rollout, 8 GPUs).
# DAPO math recipe: math_dapo (+1/-1) + soft_overlong reward, token-level IS, R3 routing replay.
# The FAKE_QAT envs emulate the 1214 rollout's low-precision operators in the trainer; the
# memory envs keep the colocated trainer shard and vLLM engine within device memory limits.
#
# Install (conda env, Python 3.12):
#   # rollout needs native DeepSeek-V4.1 support in vLLM >= 0.35
#   # Megatron-LM with DeepSeek-V4.1 support (PR #10982, pending upstream merge)
#   pip install "git+https://github.com/NVIDIA/Megatron-LM.git@refs/pull/10982/head"
#   pip install -e . && pip install git+https://github.com/modelscope/mcore-bridge.git

MODEL=${MODEL:-deepseek-ai/DeepSeek-V4.1-Flash-1214}
DATASET=${DATASET:-DAPO-Math-17k#2048}
OUTPUT_DIR=${OUTPUT_DIR:-output/DeepSeek-V4.1-Flash-1214-grpo}
MAX_STEPS=${MAX_STEPS:-80}
ROUTER_REPLAY_MODE=${ROUTER_REPLAY_MODE:-R3}
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

export MCORE_BRIDGE_V41_FAKE_QAT=1 MCORE_BRIDGE_V41_MOE_TP8_SPLIT=1
export VLLM_DEEP_GEMM_WARMUP=skip VLLM_MXFP8_EMULATION_DEQUANT_AT_LOAD=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    NCCL_NVLS_ENABLE=0 NCCL_MAX_NCHANNELS=8 NCCL_BUFFSIZE=1048576 \
    MALLOC_MMAP_THRESHOLD_=131072 MALLOC_TRIM_THRESHOLD_=131072 MALLOC_ARENA_MAX=2 \
    TWINKLE_CHECKPOINT_BUCKET_MB=64 TWINKLE_VLLM_BUCKET_SIZE_MB=128

NPROC_PER_NODE=8 \
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7} \
swift rl \
    --rlhf_type grpo \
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
    --external_plugins "${SCRIPT_DIR}/math_dapo_reward.py" \
    --orm math_dapo soft_overlong \
    --orm_weights 1.0 1.0 \
    --soft_cache_length 512 \
    --sampler_mode colocate \
    --parallel_spec dp8ep8 \
    --sampler_parallel_spec tp8 \
    --vllm_tensor_parallel_size 8 \
    --vllm_pipeline_parallel_size 1 \
    --vllm_enable_expert_parallel false \
    --vllm_gpu_memory_utilization 0.22 \
    --vllm_max_model_len 3072 \
    --vllm_max_num_seqs 64 \
    --vllm_enforce_eager false \
    --vllm_enable_prefix_caching true \
    --vllm_engine_kwargs '{"enable_flashinfer_autotune": false, "max_num_batched_tokens": 4096, "enable_lora": true, "kv_cache_memory_bytes": 5368709120}' \
    --sleep_level 1 \
    --offload_model false \
    --offload_optimizer true \
    --tuner lora \
    --lora_rank 16 \
    --lora_alpha 32 \
    --lora_dropout 0.0 \
    --target_modules linear_q_down_proj linear_q_up_proj linear_kv_proj linear_proj \
    --num_generations 8 \
    --generation_batch_size 1 \
    --max_completion_length 2048 \
    --max_length 3072 \
    --temperature 1.0 \
    --enable_thinking false \
    --loss_type dapo \
    --epsilon 0.2 \
    --epsilon_high 0.28 \
    --beta 0.0 \
    --importance_sampling_level token \
    --dynamic_sample false \
    --router_replay_mode "${ROUTER_REPLAY_MODE}" \
    --overlong_filter true \
    --log_rollout_offpolicy_metrics true \
    --log_completions true \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 8 \
    --num_train_epochs 1 \
    --max_steps "${MAX_STEPS}" \
    --learning_rate 1e-4 \
    --lr_decay_style cosine \
    --min_lr 1e-5 \
    --warmup_ratio 0.05 \
    --weight_decay 0.0 \
    --adam_beta1 0.9 \
    --adam_beta2 0.98 \
    --recompute_granularity full \
    --recompute_method uniform \
    --recompute_num_layers 1 \
    --gradient_accumulation_fusion false \
    --padding_free true \
    --torch_empty_cache_steps 1 \
    --logging_steps 1 \
    --save_steps 1000 \
    --save_total_limit 2 \
    --report_to none \
    --output_dir "${OUTPUT_DIR}" \
    "$@"
