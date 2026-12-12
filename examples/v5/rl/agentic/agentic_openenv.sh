# v5 agentic GRPO on a custom OpenEnv environment: same run as agentic.sh, but the sandbox is the bundled
# coding_env package. Only the environment backend changes.
export USE_SWIFT_V5=1

# --sandbox_kind openenv --sandbox_env_name coding_env imports the package next to this script and discovers its
# Action / Environment classes in-process (no OpenEnv server). coding_env exposes one tool, run_command, over a
# persistent per-episode workspace, so --tools sandbox binds only that tool.
#
# The package must be importable: this script prepends its own directory to PYTHONPATH, which covers the local
# cluster. When attaching to an existing cluster (RAY_ADDRESS / a separate `ray start`), install the package or
# export PYTHONPATH before `ray start` -- workers inherit the raylet's environment, not the driver's.
#
# Tune the env through --sandbox_env_kwargs (JSON forwarded to its constructor); --sandbox_command_timeout and
# --sandbox_memory_limit_gb only feed the local / microVM builders and are dead here. Scoring is unchanged:
# --orm accuracy scores the finished trajectory. --sandbox_kind openenv_client instead needs --sandbox_api_url.
#
# The caps and --enable_thinking false match agentic.sh, and for the same reason: at 1024/3072 with thinking
# on, reward stays near 0.23 and 75% of rows get a zero advantage. With these caps reward reaches 0.48 and
# 50% of rows get a zero advantage. See agentic.sh for the measured numbers.
#
# Layout (colocate, one card): [0] = trainer dp1 + vLLM sampler; coding_env runs in-process on CPU
HERE="$(cd "$(dirname "$0")" && pwd)"
PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}" \
CUDA_VISIBLE_DEVICES=0 \
swift rl \
    --rlhf_type grpo \
    --model Qwen/Qwen3.5-4B \
    --attn_impl flash_attention_2 \
    --dataset 'AI-MO/NuminaMath-TIR#5000' \
    --system "You are a helpful math assistant. You may run Python in a sandbox to verify computations. Put your final answer within \boxed{}." \
    --orm accuracy \
    --max_turns 3 \
    --tools sandbox \
    --sandbox_kind openenv \
    --sandbox_env_name coding_env \
    --sandbox_env_kwargs '{"command_timeout": 60, "memory_limit_gb": 2.0}' \
    --sandbox_num_envs 2 \
    --max_trajectory_tokens 8192 \
    --sampler_mode colocate \
    --vllm_gpu_memory_utilization 0.5 \
    --max_completion_length 4096 \
    --enable_thinking false \
    --max_length 8192 \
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
