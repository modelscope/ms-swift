#!/usr/bin/env bash
# v5 models / qwen4_moe: LoRA GRPO of Qwen4-35B-A3B, Ray + vLLM colocate on 8 GPUs.
# Reference-only, two unverified prerequisites: (1) the installed vLLM must register the Qwen4Moe
# architecture (the template ships an engine-mode arch fallback, the sampler side needs vLLM support);
# (2) weight sync of the host-offloaded PLE n-gram table -- it is frozen and excluded from the
# optimizer/shards, so the sampler must load it from the checkpoint itself. Verify both before a long run.
# Reward: --orm accuracy (math_verify) reads the dataset `solution` column; watch train/total_reward,
# not the oscillating policy loss. LoRA reference = base weights with the adapter disabled (beta 0.04).
set -euo pipefail
export USE_SWIFT_V5=1
export RAY_ADDRESS=${RAY_ADDRESS:-auto}
WORLD=${NPROC_TOTAL:-8}
NGRAM_EMBEDDING_CPU_OFFLOAD=1 \
PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' \
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7} \
swift rl \
    --rlhf_type grpo \
    --model "${MODEL:-Qwen/Qwen4-35B-A3B}" --model_type qwen4_moe \
    --dataset "${DATASET:-AI-MO/NuminaMath-TIR#5000}" \
    --system "You are a helpful math assistant. Solve the problem step by step and put your final answer within \boxed{}." \
    --tuner lora --lora_rank 8 --lora_alpha 32 --target_modules all-linear \
    --torch_dtype bfloat16 --attn_impl sdpa \
    --orm accuracy \
    --nproc_per_node "${WORLD}" \
    --fsdp fsdp2 --parallel_spec "fsdp${WORLD}" \
    --vllm_mode colocate --vllm_gpu_memory_utilization 0.5 \
    --num_generations 8 --epsilon 0.2 --num_iterations 1 --beta 0.04 --temperature 1.0 \
    --max_completion_length 2048 --max_length 3072 \
    --num_train_epochs 1 \
    --per_device_train_batch_size 2 --gradient_accumulation_steps 4 \
    --gradient_checkpointing true --learning_rate 1e-4 --warmup_ratio 0.05 \
    --logging_steps 1 --save_steps 100 --save_total_limit 2 \
    --log_completions true --report_to tensorboard \
    --output_dir "${OUTPUT_DIR:-output/Qwen4-35B-A3B-grpo}" "$@"
