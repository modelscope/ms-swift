# Step 4: GRPO training of the web-page policy on the Twinkle Server (--mode remote), with the
# generation side driven by the codex CLI harness (--harness codex) in a LocalEnv sandbox.
# Routing: v5 recipe -- run through the swift.dev CLI (USE_SWIFT_V5=1, exported below).
#
# Generation mechanism: instead of the built-in tool-call loop, the rollout runs `codex exec` per
# episode (twinkle_agentic/harness/codex.py). codex speaks the OpenAI *responses* protocol against a
# custom provider whose base_url is the rollout's harness endpoint (env_key=TWINKLE_API_KEY, the
# episode id); approvals and codex's own sandbox are disabled (--dangerously-bypass-approvals-and-sandbox)
# because the episode's LocalEnv session IS the sandbox. codex writes index.html with its own file
# tools inside the episode workspace (-C <workspace>); the agent runs its own loop and the rollout
# answers each generation request, so --max_turns (a tool-loop bound) does not apply here -- the
# episode is bounded by agent exit, --max_trajectory_tokens and the template --max_length.
#
# --tools sandbox is still required under harness: it builds the LocalEnv (sandbox_kind=local default)
# the agent runs in; any OTHER --tools plugin is rejected at build time. --segment_policy collect keeps
# every compaction segment trainable (codex rewrites history as it goes; the default 'drop' would keep
# only the last segment, discarding earlier tokens of a long trajectory).
#
# Reward mechanism (unchanged from the tool-loop form): --sandbox_rewards (the served RM slot, named by
# its adapter directory basename) serves the --orm seq_cls RM on the rollout's /rewards endpoint; at
# episode end --episode_end score_page screenshots index.html with Playwright and POSTs it there BEFORE
# the session closes. The returned RM score becomes the episode env reward (--env_reward_weight) and
# enters the GRPO advantage (rewards.env == rm_score).
#
# KL penalty: --beta 0 is this recipe's default (standard GRPO without a KL penalty; the reward is the
# screenshot RM env score). beta > 0 is also supported -- it enables the KL reference, which under LoRA
# reuses the policy base with its adapter disabled (no separate reference weights), so it runs through
# the same long-sequence path as the policy. Set --beta to a positive value (e.g. 0.04) to add the KL term.
#
# Train the reward model first (bash rm.sh); RM_ADAPTER defaults to its checkpoint under output/rm.
# A twinkle://<training id>/checkpoint-final URI of a server-side training run also works.
# --sandbox_rewards names the served reward SLOT by its service name: an adapter slot by the adapter
# directory's basename (here checkpoint-final), a bare RM by its model id. One base id can broadcast to
# several adapters (--orm_adapters a b c): each is a slot, named by its own basename, and any subset can
# be served while the rest stay on the driver.
#
# Dependencies on THIS machine (the sandbox runs here):
#   - codex CLI (codex-cli >= 0.172.0) on PATH;
#   - Playwright with Chromium (pip install playwright && playwright install chromium).
# Chromium needs far more address space than the 2 GB default, hence --sandbox_memory_limit_gb 9999;
# otherwise the screenshot step dies with "Target crashed". --sandbox_command_timeout >= 120 bounds the
# screenshot script (not the agent).
#
# Token budget: the server policy slots (trainer + sampler) must be raised to MAX_LENGTH (default
# 131072 = 128K); the RM slot only eats screenshot vision tokens (~4300/page) and stays at 16384.
# --harness_timeout (default 7200s) raises the CliAgent episode bound (default 1800s) so a long 128K
# trajectory is not killed mid-run. Do not shrink the completion cap: a trajectory cut off mid-page
# never reaches score_page, no row gets a score, and loss/grad_norm stay 0.
# --truncation_strategy left: with --segment_policy collect a long codex episode's collected compaction
# segments can sum past max_length; left truncation drops the earliest segments (keeping the prompt tail
# and completion the reward conditions on) instead of raising a fatal MaxLengthError. RL rollouts only
# accept left/delete (right would cut the prompt tail; split would fork one prompt into two rollout rows).
# --padding_free true: RL trajectories are variable-length, so the trainer must ride the packed (THD
# cu_seqlens) attention path. Without it the QSA indexer falls back to a dense SBHD bool mask, whose
# unfused softmax is quadratic in sequence length and OOMs around 44K -- far below 128K. padding_free
# routes attention through the variable-length sparse kernel (linear memory); it also covers the beta>0
# KL reference forward, which reuses the same path. For very long packed micro-batches that still OOM on
# activations, add --recompute_granularity full --recompute_method uniform --recompute_num_layers 1.
# --backend megatron: the policy slot runs Megatron, so declare it explicitly -- it is the authority for
# the megatron-only knobs above (padding_free / recompute). Auto-detection from the server capabilities
# works on a ready hosted server but can 404 on a freshly started self-hosted server whose gateway routes
# deploy last; the explicit flag removes that timing dependency.
export USE_SWIFT_V5=1
TWINKLE_SERVER_URL=${TWINKLE_SERVER_URL:-https://www.modelscope.cn/twinkle}
TWINKLE_API_KEY=${TWINKLE_API_KEY:-${MODELSCOPE_TOKEN:-}}
: "${TWINKLE_API_KEY:?set TWINKLE_API_KEY (or MODELSCOPE_TOKEN) to your ModelScope access token}"
RM_MODEL=${RM_MODEL:-Qwen/Qwen3.5-4B}
RM_ADAPTER=${RM_ADAPTER:-$(find output/rm -type d -name checkpoint-final 2>/dev/null | head -1)}
: "${RM_ADAPTER:?no RM checkpoint found under output/rm -- run rm.sh first, or set RM_ADAPTER}"
MAX_LENGTH=${MAX_LENGTH:-131072}
HARNESS_TIMEOUT=${HARNESS_TIMEOUT:-7200}
COMPLETION_LENGTH=${COMPLETION_LENGTH:-12288}

swift rl \
    --mode remote \
    --backend megatron \
    --server_base_url "$TWINKLE_SERVER_URL" \
    --server_api_key "$TWINKLE_API_KEY" \
    --rlhf_type grpo \
    --beta 0 \
    --padding_free true \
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
    --sandbox_rewards "$(basename "$RM_ADAPTER")" \
    --episode_end score_page \
    --harness codex \
    --harness_timeout "$HARNESS_TIMEOUT" \
    --segment_policy collect \
    --tools sandbox \
    --sandbox_num_envs 4 \
    --sandbox_command_timeout 120 \
    --sandbox_memory_limit_gb 9999 \
    --max_trajectory_tokens "$MAX_LENGTH" \
    --max_completion_length "$COMPLETION_LENGTH" \
    --max_length "$MAX_LENGTH" \
    --truncation_strategy left \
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
