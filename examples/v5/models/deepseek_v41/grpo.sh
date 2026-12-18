#!/usr/bin/env bash
export USE_SWIFT_V5=1
# DeepSeek-V4.1-Flash-1214 LoRA GRPO on one 8xB200 node (Megatron EP8 trainer +
# vLLM TP8 colocated rollout). Recipe parameters (DAPO-style GRPO, aligned with
# the reference DAPO math recipes):
#   - DAPO-Math-17k, 16 prompts x 8 generations per optimizer step, completion <= 2048
#   - DAPO math reward via --external_plugins (math_dapo, +1/-1) plus
#     soft_overlong penalty (buffer 512); non-thinking mode (--enable_thinking false)
#   - token-level IS ratio, clip-higher 0.2 / 0.28, token-level aggregation
#     (loss_type dapo -> BNPO), overlong_filter
#   - LoRA rank 16 / alpha 32 on the attention projections, lr 1e-4 cosine to 1e-5 with 5% warmup
#   - R3 MoE routing replay on (remote vLLM routing from sampling); vLLM's
#     AuxOutputConnector requires enable_prefix_caching, so prefix caching stays on
#
# Alignment requirements on the rollout side:
#   - the colocated direct LoRA weight sync must refresh the sampler's synced LoRA
#     request so sampling actually runs with the adapter;
#   - MegaAttn permutes wq_b rows at load (q_fused_permutation); the LoRA B rows for
#     attn.wq_b must receive the same row permutation or the adapter delta is added
#     in the wrong layout.
#
# Requirements:
#   - ms-swift v5, mcore-bridge, Megatron-LM with DeepSeek-V4.1 (CSA2/Engram/HybridModel)
#   - vLLM with native DeepSeek-V4.1 (FLASHMLA_MEGA_ATTN_DSV41 / Marlin MXFP4 experts)
#   - DeepSeek-V4.1-Flash-1214 checkpoint: MXFP4 routed experts + block-32 FP8 dense weights
#
# The trainer emulates the rollout's operator QDQ points and kernel parity via V41_FAKE_QAT
# (MXFP8 dense activations, quantization orders and low precision caches) so both sides run
# the same policy. Routed experts are frozen; LoRA targets attention projections only.
# MOE_TP8_SPLIT (accuracy vs speed) and the runtime memory envs below fit the 130 GiB-class
# trainer shard next to the rollout engine.

MODEL=${MODEL:-deepseek-ai/DeepSeek-V4.1-Flash-1214}
DATASET=${DATASET:-DAPO-Math-17k#2048}
OUTPUT_DIR=${OUTPUT_DIR:-output/DeepSeek-V4.1-Flash-1214-grpo}
NPROC_PER_NODE=${NPROC_PER_NODE:-8}
MASTER_PORT=${MASTER_PORT:-29500}
MAX_STEPS=${MAX_STEPS:-80}
ROUTER_REPLAY_MODE=${ROUTER_REPLAY_MODE:-R3}
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

# Trainer-side vLLM operator parity and quantized 1214 checkpoint emulation.
export MCORE_BRIDGE_V41_FAKE_QAT=1
# Accuracy vs speed: emulate MarlinExperts' TP8 GEMM2 split (8 bf16 partials weighted by router probs).
export MCORE_BRIDGE_V41_MOE_TP8_SPLIT=1

# DeepSeek-V4.1 runtime / memory setup.
export NGRAM_EMBEDDING_CPU_OFFLOAD=1
export MEGATRON_NO_HIGH_PRECISION_INIT_VAL=1
export VLLM_DEEP_GEMM_WARMUP=skip
export VLLM_MXFP8_EMULATION_DEQUANT_AT_LOAD=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_NVLS_ENABLE=0
export NCCL_MAX_NCHANNELS=8
export NCCL_BUFFSIZE=1048576
export MALLOC_MMAP_THRESHOLD_=131072
export MALLOC_TRIM_THRESHOLD_=131072
export MALLOC_ARENA_MAX=2
export TWINKLE_CHECKPOINT_BUCKET_MB=64
export TWINKLE_VLLM_BUCKET_SIZE_MB=128

NPROC_PER_NODE=${NPROC_PER_NODE} \
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1} \
MASTER_PORT=${MASTER_PORT} \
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
