# v5 rejection-sampling fine-tuning (RFT / RAFT / ReST) with LoRA, on one GPU through Ray + vLLM.
export USE_SWIFT_V5=1

# --rlhf_type rft reuses the rollout + reward machinery but trains with plain cross-entropy: each of
# --rft_iterations rounds samples --rft_num_samples completions per prompt, scores them with --orm, keeps the
# good ones and runs SFT on them. No advantage estimator, reference model or importance ratio.
#
# --rft_select best_of_n keeps the top completion per prompt (never empty); threshold keeps everything scoring
# >= --rft_threshold, top_k keeps --rft_top_k per prompt, and --rft_max_samples_per_prompt caps a prompt's share.
# A kept set smaller than the train batch skips the round, so keep --rft_num_samples above that width.
#
# Judge the bootstrap by train/total_reward rising round over round -- it is measured on the whole rollout
# before rejection, so it tracks sample quality rather than the kept subset. --log_completions is GRPO-only
# and rejected here.
#
# --sampler_mode colocate shares the trainer's cards with the sampler; standalone gives them separate groups.
# The run is bounded by --rft_iterations, not --max_steps. For a smoke run take a `#64` slice and
# --rft_iterations 1.
#
# Layout (colocate, one card): [0] = trainer dp1 + vLLM sampler, time-shared between rollout and SFT rounds
CUDA_VISIBLE_DEVICES=0 \
swift rl \
    --rlhf_type rft \
    --model Qwen/Qwen3.5-4B \
    --attn_impl flash_attention_2 \
    --dataset 'AI-MO/NuminaMath-TIR#2000' \
    --system "You are a helpful math assistant. Solve the problem step by step and put your final answer within \boxed{}." \
    --orm accuracy \
    --sampler_mode colocate \
    --vllm_gpu_memory_utilization 0.5 \
    --rft_num_samples 8 \
    --rft_select best_of_n \
    --rft_iterations 3 \
    --max_completion_length 2048 \
    --max_length 3072 \
    --per_device_train_batch_size 2 \
    --learning_rate 1e-4 \
    --warmup_ratio 0.05 \
    --logging_steps 1 \
    --save_steps 100 \
    --save_total_limit 2 \
    --output_dir output
