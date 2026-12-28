# One-shot success-rate eval of a frozen adapter: the same rollout machinery, learning rate 0.
# ADAPTER empty = the base model (baseline run); ADAPTER=<checkpoint dir or twinkle:// URI> = trained.
# No RM is served here (no --sandbox_rewards): success is objective, read from rewards.env
# (the check score score_page_pro returns: run gate + checklist all pass) in completions.jsonl;
# score_page_pro still returns the defect census because its RM POST is optional. learning_rate 0
# + LoRA means the adapter never moves, so every row is a single sample of the frozen policy --
# the competition's one-shot protocol.
# max_steps is a cap, not the schedule: num_train_epochs 1 walks all 12 eval prompts.
export USE_SWIFT_V5=1
: "${TWINKLE_SERVER_URL:?set the twinkle-server gateway root}"
: "${TWINKLE_API_KEY:?set the gateway bearer token}"
ADAPTER=${ADAPTER:-}
ADAPTER_ARGS=()
if [ -n "$ADAPTER" ]; then
    ADAPTER_ARGS=(--adapters "$ADAPTER")
fi

swift rl \
    --mode remote \
    --server_base_url "$TWINKLE_SERVER_URL" \
    --server_api_key "$TWINKLE_API_KEY" \
    --rlhf_type grpo \
    --model Qwen/Qwen4-35B-A3B \
    --tuner lora \
    --lora_rank 32 \
    --lora_alpha 64 \
    --dataset eval_prompts_pro.jsonl \
    --system "You are a front-end engineer. Write the page the user asks for to index.html with your file tools, then open it in a browser to check it. Keep the original requirement verbatim in a footer block id=requirement." \
    --external_plugins score_page_pro.py page_rules.py \
    --orm page_defects truncation_penalty \
    --orm_weights 0.5 0.25 \
    --episode_end score_page_pro \
    --max_turns 8 \
    --tools sandbox \
    --sandbox_num_envs 4 \
    --sandbox_command_timeout 120 \
    --sandbox_memory_limit_gb 9999 \
    --max_trajectory_tokens 16384 \
    --max_completion_length 12288 \
    --max_length 16384 \
    --num_generations 1 \
    --enable_thinking false \
    --num_train_epochs 1 \
    --max_steps 1000 \
    --learning_rate 0 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --log_completions true \
    --output_dir output/eval_pro \
    --save_steps 1000 \
    "${ADAPTER_ARGS[@]}"

python eval_pro.py output/eval_pro/completions.jsonl eval_prompts_pro.jsonl
