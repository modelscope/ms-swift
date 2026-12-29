#!/usr/bin/env bash
export USE_SWIFT_V5=1
# Muse-Glimmer-1.5-30B LoRA GRPO on eight cards: the trainer and the vLLM sampler each own four.
# The installed vLLM must register MuseGlimmerForConditionalGeneration since rollout decodes inside it.
# vLLM 0.29 maps that name to a text-only implementation (no multimodal forward), so prompts carrying
# image/video need a newer build; text-only prompts work because swift then zeroes --vllm_limit_mm_per_prompt.
# --orm accuracy reads the dataset `solution` column; the `grpo` view of modelscope/gsm8k keeps the worked
# answer a second time as that column. `cosine` adds the length-shaped continuous reward, so a group whose
# rollouts all score the same on accuracy still has reward variance and therefore a non-zero advantage.
# --num_generations 4 is the group size, --beta the KL weight (under LoRA the reference is the base model
# with the adapter disabled, so it costs no cards).
# --vllm_max_model_len caps the engine context: the 1.5 checkpoint declares 1048576 positions, which vLLM would
# otherwise size its KV cache for.
#
# Layout (standalone): --parallel_spec dp4 = trainer on four cards (one LoRA replica each),
#   --sampler_parallel_spec dp4 = four vLLM sampler replicas on the other four. Ray picks the physical cards,
#   so the exact card numbers vary; `twinkle initialized with DeviceGroups` in the log prints the groups.
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
swift rl \
    --rlhf_type grpo \
    --model meta-models/Muse-Glimmer-1.5-30B \
    --dataset 'modelscope/gsm8k:grpo#64' \
    --system "You are a helpful math assistant. Solve the problem step by step and put your final answer within \boxed{}." \
    --tuner lora \
    --lora_rank 8 \
    --lora_alpha 32 \
    --target_modules all-linear \
    --freeze_vit true \
    --freeze_aligner true \
    --torch_dtype bfloat16 \
    --attn_impl sdpa \
    --orm accuracy cosine \
    --parallel_spec dp4 \
    --sampler_parallel_spec dp4 \
    --sampler_mode standalone \
    --vllm_max_model_len 4096 \
    --vllm_gpu_memory_utilization 0.6 \
    --num_generations 4 \
    --max_completion_length 1024 \
    --max_length 2048 \
    --max_steps 2 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 1 \
    --beta 0.04 \
    --temperature 1.0 \
    --learning_rate 1e-4 \
    --logging_steps 1 \
    --save_steps 1000 \
    --save_total_limit 1 \
    --log_completions true \
    --output_dir output/muse-glimmer-1.5-30b-grpo
