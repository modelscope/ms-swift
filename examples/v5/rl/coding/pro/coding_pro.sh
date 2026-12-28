# Refined coding GRPO (pro): the full recipe the organizer validates before stripping to the public floor.
# Read ../coding.sh for the basic mechanism; this file adds the four things the basic example lacks:
#   1. a checks column per requirement (make_prompts_pro.py), scored by score_page_pro via run_checks;
#   2. a defect census + full-page screenshot (score_page_pro.py) and two orm rules (page_rules.py);
#   3. the competition target: Qwen4-35B-A3B, LoRA rank 32, server length 16384, mode remote;
#   4. an optional cold-start adapter (COLDSTART_ADAPTER) from sft_coldstart_pro.sh.
#
# Reward fold (three sources, see page_rules.py header):
#   rewards.env = the score vector score_page_pro returns: [weighted checklist pass rate (gate
#                 weight 3, dynamic 2, components/constraints 1), screenshot RM score], weighed
#                 slot-by-slot at --sandbox_reward_weights and folded at --env_reward_weight;
#   rewards.orm = page_defects (0.5) + truncation_penalty (0.25).
# The served RM's own --orm_weights slot is narrowed away by validate (its score comes back through
# the plugin, not the driver), so the 1.0 below is a placeholder, not a tuning knob. The check:RM
# ratio is set by --sandbox_reward_weights and by the RM's label range (rm_pro.sh).
#
# Budget: 35B server caps training at max_length 16384 and sampling at 16384; 12288 completion tokens
# leave ~4k for tool observations inside the 16384 trajectory cap. The 1024-token failure mode of
# ../coding.sh (every trajectory truncated, zero gradient) is why truncation_penalty exists.
#
# RM_ADAPTER must point at a trained screenshot RM: a local checkpoint dir under mode ray, or a
# twinkle://<training id>/<checkpoint> URI under mode remote (the placeholder below is NOT a real id).
# Train one with rm_pro.sh first, or drop the RM from --orm/--sandbox_rewards (and the second
# --sandbox_reward_weights slot) to rely on checks only.
# --sandbox_rewards names the served slot by its service name = the adapter directory basename (here
# checkpoint-final). One base broadcasts to N adapters: --orm_adapters "$RM_ADAPTER" "$RM_ADAPTER2" with
# --sandbox_rewards checkpoint-final checkpoint-final2 serves both; name just one to keep the other on
# the driver. The adapters merge into ONE multi-tenant engine on the base (remote), not N base copies.
#
# Local ray variant (own 8x80GB): drop --mode/--server_*, set --mode ray and the layout the pilot
# freezes (parallel_spec for trainer/sampler/orm); do not guess a layout here.
export USE_SWIFT_V5=1
: "${TWINKLE_SERVER_URL:?set the twinkle-server gateway root}"
: "${TWINKLE_API_KEY:?set the gateway bearer token}"
RM_MODEL=${RM_MODEL:-Qwen/Qwen3.5-4B}
RM_ADAPTER=${RM_ADAPTER:-twinkle://rm-pro/checkpoint-final}
COLDSTART_ADAPTER=${COLDSTART_ADAPTER:-}
ADAPTER_ARGS=()
if [ -n "$COLDSTART_ADAPTER" ]; then
    ADAPTER_ARGS=(--adapters "$COLDSTART_ADAPTER")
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
    --dataset prompts_pro.jsonl \
    --system "You are a front-end engineer. Write the page the user asks for to index.html with your file tools, then open it in a browser to check it. Keep the original requirement verbatim in a footer block id=requirement." \
    --external_plugins score_page_pro.py page_rules.py \
    --orm "$RM_MODEL" page_defects truncation_penalty \
    --orm_weights 1.0 0.5 0.25 \
    --orm_adapters "$RM_ADAPTER" \
    --orm_task_type seq_cls \
    --env_reward_weight 1.0 \
    --sandbox_rewards "$(basename "$RM_ADAPTER")" \
    --sandbox_reward_weights 1.0 1.0 \
    --episode_end score_page_pro \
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
    --max_steps 200 \
    --learning_rate 1e-4 \
    --warmup_ratio 0.05 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --log_completions true \
    --output_dir output/coding_pro \
    --save_steps 25 \
    --save_total_limit 3 \
    "${ADAPTER_ARGS[@]}"
