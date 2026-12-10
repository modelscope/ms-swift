# v5 multi-turn tool-calling rollout over a DATASET with an EXTERNAL tool plugin, no reward scoring.
export USE_SWIFT_V5=1

# --external_plugins loads custom_tools.py and --tools selects the `calculator` tool registered there;
# --max_turns caps the rounds and --sandbox_num_envs the concurrent workspaces. --parallel_spec dp4 puts one
# vLLM replica per visible card. --num_samples 8 + --output_format all keep every candidate and its trajectory.
#
# Layout (--parallel_spec dp4: dp = replica count, each replica owns tp*pp = 1 card):
#   [0] vLLM replica0 | [1] replica1 | [2] replica2 | [3] replica3
CUDA_VISIBLE_DEVICES=0,1,2,3 \
swift infer \
    --model Qwen/Qwen3.5-4B \
    --sampler vllm \
    --dataset 'AI-MO/NuminaMath-TIR#500' \
    --external_plugins examples/v5/infer/plugin/custom_tools.py \
    --tools calculator \
    --max_turns 8 \
    --max_trajectory_tokens 8192 \
    --sandbox_num_envs 4 \
    --num_samples 8 \
    --output_format all \
    --parallel_spec dp4 \
    --vllm_gpu_memory_utilization 0.85 \
    --max_new_tokens 2048 \
    --temperature 1.0 \
    --result_path ./output/tools_rollout.jsonl
