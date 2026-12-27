# Step 4: GRPO training of the web-page policy on the Twinkle Server (--mode remote).
# The policy (Qwen4-35B-A3B + LoRA) writes index.html in a local sandbox; at episode end the
# score_page plugin screenshots the page and POSTs it to the rollout's /rewards endpoint, where the
# trained reward model (rm.sh) scores it. That score becomes the episode reward (--env_reward_weight)
# and enters the GRPO advantage. Read ../agentic/agentic.sh for the sandboxed multi-turn rollout.
#
# Train the reward model first (bash rm.sh); RM_ADAPTER defaults to its checkpoint under output/rm.
# A twinkle://<training id>/checkpoint-final URI of a server-side training run also works.
#
# The sandbox runs on THIS machine and needs Playwright with Chromium:
#   pip install playwright && playwright install chromium
# Chromium needs far more address space than the 2 GB default, hence --sandbox_memory_limit_gb 9999;
# otherwise the screenshot step dies with "Target crashed".
#
# Token budget: the 35B server caps training and sampling at max_length 16384. 12288 completion
# tokens leave room for tool observations inside the 16384 trajectory cap. Do not shrink these caps:
# at 1024 completion tokens every trajectory is cut off mid-page, score_page never fires, no row gets
# a score, and loss/grad_norm stay 0 for every step.
export USE_SWIFT_V5=1
TWINKLE_SERVER_URL=${TWINKLE_SERVER_URL:-https://www.modelscope.cn/twinkle}
TWINKLE_API_KEY=${TWINKLE_API_KEY:-${MODELSCOPE_TOKEN:-}}
: "${TWINKLE_API_KEY:?set TWINKLE_API_KEY (or MODELSCOPE_TOKEN) to your ModelScope access token}"
RM_MODEL=${RM_MODEL:-Qwen/Qwen3.5-4B}
RM_ADAPTER=${RM_ADAPTER:-$(find output/rm -type d -name checkpoint-final 2>/dev/null | head -1)}
: "${RM_ADAPTER:?no RM checkpoint found under output/rm -- run rm.sh first, or set RM_ADAPTER}"

swift rl \
    --mode remote \
    --server_base_url "$TWINKLE_SERVER_URL" \
    --server_api_key "$TWINKLE_API_KEY" \
    --rlhf_type grpo \
    --model Qwen/Qwen4-35B-A3B \
    --tuner lora \
    --lora_rank 32 \
    --lora_alpha 64 \
    --dataset prompts.jsonl \
    --system "You are a front-end engineer. Write the page the user asks for to index.html with your file tools, then open it in a browser to check it." \
    --external_plugins score_page.py \
    --orm "$RM_MODEL" \
    --orm_adapters "$RM_ADAPTER" \
    --orm_task_type seq_cls \
    --env_reward_weight 1.0 \
    --sandbox_rewards true \
    --episode_end score_page \
    --max_turns 8 \
    --tools sandbox \
    --sandbox_num_envs 4 \
    --sandbox_command_timeout 120 \
    --sandbox_memory_limit_gb 9999 \
    --max_trajectory_tokens 16384 \
    --max_completion_length 12288 \
    --max_length 16384 \
    --num_generations 4 \
    --enable_thinking false \
    --max_steps 100 \
    --learning_rate 1e-4 \
    --warmup_ratio 0.05 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --log_completions true \
    --output_dir output/coding \
    --save_steps 25 \
    --save_total_limit 3