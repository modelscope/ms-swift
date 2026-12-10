# v5 CODING GRPO: the policy writes a web page in a sandbox, a reward model scores a screenshot of it.
#
# Builds on ../agentic/agentic.sh (read it first for the sandboxed multi-turn rollout). What makes it
# CODING is where the reward comes from:
#   1. `--sandbox_rewards true` hands the reward model of --orm to the rollout. The rollout serves it on
#      its own HTTP endpoint, next to the policy: POST {base_url}/rewards/<reward model name>.
#   2. When an episode ends, the rollout runs the 'episode_end' plugin `score_page` (score_page.py,
#      loaded by --external_plugins) in the episode's sandbox. The script screenshots index.html with
#      Playwright and POSTs the screenshot to that address.
#   3. The rollout asks the reward model for a score, answers the script with it, and adds the same
#      score to the episode's reward: that score is the training reward (an env reward, so
#      --env_reward_weight weights it). The driver scores nothing itself.
# The rollout hands TWINKLE_BASE_URL, TWINKLE_API_KEY (the episode id) and TWINKLE_REWARDS (the
# reward model names) to every script it runs in the sandbox; score_page.py reads them.
#
# RM_ADAPTER is the seq_cls adapter of the reward model (a local checkpoint directory, or a twinkle://
# URI of the training server); RM_MODEL is its base model (default Qwen/Qwen3.5-4B). Train one first,
# for example from screenshots labelled by how good the page looks:
#   swift sft --model Qwen/Qwen3.5-4B --task_type seq_cls --num_labels 1 --problem_type regression \
#       --tuner lora --dataset rm_train.jsonl --output_dir output/rm
#
# The sandbox needs Playwright with Chromium: pip install playwright && playwright install chromium.
# Chromium needs more address space than the default per-script cap (2 GB): coding.py turns the
# cap off (sandbox_memory_limit_gb=None), the CLI below raises it to 9999 GB (the CLI cannot spell
# None). With the 2 GB default the screenshot step dies with "Browser.new_page: Target crashed";
# any cap up to 64 GB still crashes Chromium, 512 GB and above work.
#
# mode=remote (twinkle-server): drop CUDA_VISIBLE_DEVICES, --parallel_spec and --vllm_mode (the sampler
# is the server's own) and --attn_impl / --torch_dtype (the server owns the served model), add the
# server's flags, and point the adapter at its saved checkpoint:
#   --mode remote --backend megatron --server_base_url <url> --orm_adapters twinkle://<training id>/...
#
# For a fast smoke run shrink the bounded dimensions only: a tiny policy, --max_steps 4, a short
# --max_completion_length and --sandbox_num_envs 1. Keep --tools sandbox, --sandbox_rewards true and
# --episode_end score_page.
# MEASURED: not run (added 2026-12-09).
CUDA_VISIBLE_DEVICES=1,3 \
RM_ADAPTER=output/rm/checkpoint-final \
swift rl \
    --rlhf_type grpo \
    --model Qwen/Qwen3.5-4B \
    --attn_impl flash_attention_2 \
    --dataset prompts.jsonl \
    --system "You are a front-end engineer. Write the page the user asks for to index.html with your file tools, then open it in a browser to check it." \
    --tuner lora \
    --lora_rank 8 \
    --lora_alpha 32 \
    --target_modules all-linear \
    --torch_dtype bfloat16 \
    --external_plugins score_page.py \
    --orm "Qwen/Qwen3.5-4B" \
    --orm_adapters "$RM_ADAPTER" \
    --orm_task_type seq_cls \
    --sandbox_rewards true \
    --episode_end score_page \
    --max_turns 8 \
    --tools sandbox \
    --sandbox_num_envs 2 \
    --sandbox_command_timeout 120 \
    --sandbox_memory_limit_gb 9999 \
    --max_trajectory_tokens 6144 \
    --parallel_spec dp2 \
    --vllm_mode colocate \
    --vllm_gpu_memory_utilization 0.5 \
    --num_generations 8 \
    --advantage_estimator grpo \
    --epsilon 0.2 \
    --num_iterations 1 \
    --beta 0.04 \
    --temperature 1.0 \
    --max_completion_length 1024 \
    --max_length 8192 \
    --max_steps 20 \
    --log_completions true \
    --output_dir output/coding \
    --gradient_checkpointing true \
    --save_steps 10 \
    --save_total_limit 2
