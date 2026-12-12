# v5 GRPO with LoRA: policy gradient without a critic, on one GPU through Ray + vLLM.
export USE_SWIFT_V5=1

# --rlhf_type grpo samples --num_generations completions per prompt (group size, >= 2), scores them with
# --orm, and uses (r - mean) / std of the group as the advantage, so no value model is needed. Groups whose
# rewards are all equal give zero gradient, which is why rollouts must stay stochastic (--temperature).
#
# --orm accuracy is a rule that checks the completion's \boxed{} answer against the dataset's `solution`
# column. Add channels (`--orm accuracy format`) and weight them with --orm_weights, or pass a reward-model
# id as --orm; a reward model needs its own cards via --orm_parallel_spec.
#
# --epsilon clips the policy update, --beta (default 0.04) adds KL to a reference. Under LoRA the reference is
# the base model with the adapter disabled -- no extra weights or GPUs; --beta 0 drops it. Full-parameter runs
# load a frozen reference on its own cards (--ref_parallel_spec).
#
# --sampler_mode colocate shares the trainer's GPUs with the sampler (CUDA-IPC weight sync), so
# --vllm_gpu_memory_utilization must leave room for training. Without --parallel_spec the trainer takes every
# visible card. Use --sampler_mode standalone for a sampler on its own cards, required by --async_mode.
#
# Judge convergence by the reward curve, not the loss: watch `train/total_reward`, `train/completion_length`
# and `train/clip_ratio` / `train/approx_kl`. --log_entropy true adds `train/entropy` (logging only).
# For a quick smoke run shrink the policy, take a `#64` slice and cap --max_steps 4.
#
# Layout (colocate, no --parallel_spec -> trainer takes every visible card):
#   [0]  trainer dp1 + vLLM sampler dp1  -- same card, time-shared; engine sleeps while training
CUDA_VISIBLE_DEVICES=0 \
swift rl \
    --rlhf_type grpo \
    --model Qwen/Qwen3.5-4B \
    --attn_impl flash_attention_2 \
    --dataset 'AI-MO/NuminaMath-TIR#5000' \
    --system "You are a helpful math assistant. Solve the problem step by step and put your final answer within \boxed{}." \
    --orm accuracy \
    --sampler_mode colocate \
    --vllm_gpu_memory_utilization 0.5 \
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
