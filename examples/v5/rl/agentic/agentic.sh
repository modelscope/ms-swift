# v5 agentic GRPO: multi-turn rollout with tool calling, LoRA on one GPU. Read ../grpo/grpo.sh for the objective.
export USE_SWIFT_V5=1

# --max_turns turns one episode into several turns: the policy generates, a tool call runs in a sandbox and its
# observation comes back as a `tool` message, then generation continues. All response tokens of the trajectory
# are trained and --orm scores the finished trajectory against --num_generations sibling episodes.
#
# --tools names registered tool plugins and requires --max_turns. `sandbox` exposes the chosen env's own tools
# (LocalEnv: run_command / write_file / read_file). A custom tool is a ToolPlugin registered in a .py, loaded
# with --external_plugins and selected by name.
#
# Without --sandbox_template the pool is local envs, one fresh workspace each; --sandbox_template <id> switches
# to a microVM. --sandbox_num_envs leases one env per concurrent episode, so it also caps rollout concurrency;
# --sandbox_command_timeout / --sandbox_memory_limit_gb bound each tool call.
#
# --max_completion_length caps one turn, --max_trajectory_tokens the whole episode, and --max_length must fit
# the accumulated turns. train/completion_length reports the multi-turn length. For a smoke run take a `#64`
# slice, --max_steps 4 and --sandbox_num_envs 1, keeping --max_turns and --tools.
#
# Layout (colocate, one card): [0] = trainer dp1 + vLLM sampler; sandbox envs are CPU processes, not GPUs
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
    --sandbox_num_envs 2 \
    --max_trajectory_tokens 3072 \
    --sampler_mode colocate \
    --vllm_gpu_memory_utilization 0.5 \
    --max_completion_length 1024 \
    --max_length 4096 \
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
