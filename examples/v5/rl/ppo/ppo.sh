# v5 PPO with LoRA: online RL with a learned critic, on one GPU through Ray + vLLM.
export USE_SWIFT_V5=1

# --rlhf_type ppo samples --num_generations completions per prompt, scores them with a frozen reward model, and
# computes a per-token advantage with GAE (--gamma, --lam) against a trained critic. --cliprange clips the policy
# update, --cliprange_value the value loss, --kl_coef the per-token KL to the reference.
#
# Four models: policy (LoRA), critic (built automatically with a per-token value head, initialised from the
# first reward model in --orm), reference (under LoRA the base with the adapter disabled, no extra card), and
# the reward model itself, passed as a model-id item of --orm.
#
# The reward model must share the policy's tokenizer and template. Train one with rl/rm/rm.sh and point --orm at
# that checkpoint, or attach its LoRA with --orm_adapters. The bare base below has a random score head, so the
# reward is untrained -- useful for exercising the plumbing, not for alignment.
#
# --num_ppo_epochs replays each rollout's captured advantages / returns / old logprobs that many times;
# --whiten_rewards standardises advantages across the rollout. --sequence_parallel_size > 1, --padding_free,
# --packing and GRPO-only flags such as --log_completions are rejected on this path.
#
# --sampler_mode colocate puts every role on the trainer's cards; --critic_parallel_spec / --orm_parallel_spec
# give a role its own layout. Watch train/total_reward climbing with train/explained_variance (how well the
# critic predicts returns). --attn_impl flash_attention_2 avoids a cuDNN SDPA kernel with NaN bf16 backward.
#
# Layout (colocate, no --parallel_spec -> every role inherits the trainer's cards):
#   [0] policy + critic + reward model + vLLM sampler, time-sharing one card (LoRA reference = adapter-disabled base)
CUDA_VISIBLE_DEVICES=0 \
swift rl \
    --rlhf_type ppo \
    --model Qwen/Qwen3.5-4B \
    --attn_impl flash_attention_2 \
    --dataset 'AI-ModelScope/alpaca-gpt4-data-zh#20000' \
    --orm Qwen/Qwen3.5-4B \
    --sampler_mode colocate \
    --vllm_gpu_memory_utilization 0.4 \
    --num_generations 2 \
    --num_ppo_epochs 4 \
    --cliprange 0.2 \
    --cliprange_value 0.2 \
    --gamma 1.0 \
    --lam 0.95 \
    --kl_coef 0.05 \
    --temperature 0.7 \
    --max_length 2048 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 8 \
    --warmup_ratio 0.05 \
    --logging_steps 1 \
    --save_steps 100 \
    --save_total_limit 2 \
    --output_dir output
