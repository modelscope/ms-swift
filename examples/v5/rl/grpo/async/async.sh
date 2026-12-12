# v5 GRPO with overlapping rollout (async), LoRA on 3 GPUs. Read ../grpo.sh first; only the cadence changes.
export USE_SWIFT_V5=1

# --async_mode sets how many policy versions a rollout may run ahead: none (0, synchronous), one_step_off (1,
# below), fully_async (up to --max_staleness N). The sampler generates the next window while the trainer
# updates on the current one; groups that fall further behind are dropped and counted in dropped_stale.
#
# Staleness > 0 requires two companions: --sampler_mode standalone (colocate time-shares one device group and
# cannot generate while training) and --rollout_importance_sampling_mode token_truncate / sequence_mask, the
# token-level correction a stale GRPO batch needs. Validation rejects the run without them.
#
# Layout: --parallel_spec dp2 = trainer on [0,1], --sampler_parallel_spec dp1 = one vLLM replica on [2].
# For a smoke run use --parallel_spec dp1 (2 cards) and --max_steps 4, keeping the three flags above.
#
# Async proof: policy_version must advance every window while version_span_mean / max_partial_span stay
# <= max_staleness (a fast run legitimately shows 0). Also watch partial_ratio and trainer_idle_ratio.
#
# Layout (standalone):
#   [0][1]  trainer dp2  -- updates on window N | [2]  sampler dp1  -- generates window N+1
CUDA_VISIBLE_DEVICES=0,1,2 \
swift rl \
    --rlhf_type grpo \
    --model Qwen/Qwen3.5-4B \
    --attn_impl flash_attention_2 \
    --dataset 'AI-MO/NuminaMath-TIR#5000' \
    --system "You are a helpful math assistant. Solve the problem step by step and put your final answer within \boxed{}." \
    --orm accuracy \
    --parallel_spec dp2 \
    --sampler_mode standalone \
    --sampler_parallel_spec dp1 \
    --vllm_gpu_memory_utilization 0.5 \
    --async_mode one_step_off \
    --rollout_importance_sampling_mode token_truncate \
    --max_completion_length 2048 \
    --max_length 3072 \
    --num_train_epochs 1 \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 4 \
    --learning_rate 1e-4 \
    --warmup_ratio 0.05 \
    --logging_steps 1 \
    --save_steps 100 \
    --save_total_limit 2 \
    --log_completions true \
    --output_dir output
