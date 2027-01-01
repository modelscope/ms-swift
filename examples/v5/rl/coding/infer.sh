# Step 5: generate pages with the trained policy through the Twinkle Server, codex harness form.
# --sampler openai loads no local engine and occupies no GPU; the rollout starts its own in-process
# responses-protocol endpoint and runs `codex exec` per episode (--harness codex) in a LocalEnv sandbox,
# the same generation machinery as coding.sh. ADAPTER empty = the base model; ADAPTER=twinkle://<training
# id>/checkpoint-final (printed by coding.sh) or a server-visible weight dir = the trained LoRA, which the
# rollout forwards as each request's adapter_uri and the gateway applies. No merge is needed for
# server-side inference; to deploy standalone HF weights instead, see README.md "Use the trained model".
#
# Harness: --tools sandbox builds the LocalEnv only (any other tool plugin is rejected at build time);
# --segment_policy collect keeps every codex compaction segment; --harness_timeout raises the CliAgent
# episode bound (default 1800s) for long trajectories. --max_turns is a tool-loop bound and does not apply
# under harness (the agent runs its own loop; the episode ends on agent exit / token caps).
#
# Dependencies on THIS machine: codex CLI (codex-cli >= 0.172.0) on PATH; Playwright with Chromium.
# Run: ADAPTER=twinkle://<training id>/checkpoint-final bash infer.sh
# Writes output/infer/completions.jsonl (one generation per prompt); each episode's sandbox workspace
# holds the written index.html.
export USE_SWIFT_V5=1
TWINKLE_SERVER_URL=${TWINKLE_SERVER_URL:-https://www.modelscope.cn/twinkle}
TWINKLE_API_KEY=${TWINKLE_API_KEY:-${MODELSCOPE_TOKEN:-}}
: "${TWINKLE_API_KEY:?set TWINKLE_API_KEY (or MODELSCOPE_TOKEN) to your ModelScope access token}"
ADAPTER=${ADAPTER:-}
MAX_LENGTH=${MAX_LENGTH:-131072}
HARNESS_TIMEOUT=${HARNESS_TIMEOUT:-7200}
COMPLETION_LENGTH=${COMPLETION_LENGTH:-12288}
ADAPTER_ARGS=()
if [ -n "$ADAPTER" ]; then
    ADAPTER_ARGS=(--tuner lora --lora_rank 32 --lora_alpha 64 --adapters "$ADAPTER")
fi

swift infer \
    --sampler openai \
    --infer_url "$TWINKLE_SERVER_URL" \
    --infer_api_key "$TWINKLE_API_KEY" \
    --model Qwen/Qwen4-35B-A3B \
    --val_dataset prompts.jsonl \
    --system "You are a front-end engineer. Write the page the user asks for to index.html with your file tools, then open it in a browser to check it." \
    --harness codex \
    --harness_timeout "$HARNESS_TIMEOUT" \
    --segment_policy collect \
    --tools sandbox \
    --sandbox_num_envs 4 \
    --sandbox_command_timeout 120 \
    --sandbox_memory_limit_gb 9999 \
    --max_trajectory_tokens "$MAX_LENGTH" \
    --max_new_tokens "$COMPLETION_LENGTH" \
    --max_length "$MAX_LENGTH" \
    --truncation_strategy left \
    --num_return_sequences 1 \
    --temperature 0.7 \
    --top_p 0.9 \
    --enable_thinking false \
    --override_exist_file true \
    --result_path output/infer/completions.jsonl \
    "${ADAPTER_ARGS[@]}"
