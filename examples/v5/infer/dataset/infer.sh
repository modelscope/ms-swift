# v5 multi-turn tool-calling rollout over a DATASET with an EXTERNAL tool plugin, no reward scoring.
export USE_SWIFT_V5=1

#
# Tools are a plugin kind, selected by registered name via --tools. Instead of the built-in `sandbox`
# (run_command/write_file/read_file), this loads examples/v5/infer/plugin/custom_tools.py through --external_plugins
# and selects the `calculator` tool registered there -- the bring-your-own-tool path. Tool calling is
# inherently multi-turn (the model emits a call, reads the observation back, then answers), so --max_turns
# caps the rounds, and a math dataset like NuminaMath pairs naturally with a calculator. NO reward channel
# here (no --orm / --prm): scores are null and reward is left to training.
#
# --output_format all writes one row per prompt holding the whole sampled group (--num_samples completions):
# ``responses`` for every candidate and, being multi-turn, ``all_messages`` with each candidate's full
# tool-call trajectory. This is an OFF-POLICY corpus (SFT / eval input): GRPO is on-policy and rolls
# out its own completions in `swift rl`, so infer emits no GRPO format. With no reward channel the row
# carries no ``scores``; add --orm / --prm to store per-candidate rewards too.
# Multimodal inputs are not stored as tensors -- the row keeps the dataset's image columns +
# messages, so training re-encodes the vision inputs (deterministic for identical images).
#
# No reward model => no dedicated DeviceGroup, but a multi-DP sampler still needs Ray to drive the
# replicas: --mode ray --parallel_spec dp4 gives sampler dp=4 across GPUs [0,1,2,3] (tp=pp=cp=1).
# --sandbox_num_envs sizes the LocalEnv pool to the concurrency (one env leased per episode); the calculator
# ignores the leased env, but the pool is still built whenever any tool is named.
# MEASURED: peak VRAM ~3 GiB/card (Qwen3.5-0.8B, batch smoke, 1 card(s), 2026-11-24)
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
    --mode ray \
    --parallel_spec dp4 \
    --vllm_gpu_memory_utilization 0.85 \
    --max_new_tokens 2048 \
    --temperature 1.0 \
    --result_path ./output/tools_rollout.jsonl
