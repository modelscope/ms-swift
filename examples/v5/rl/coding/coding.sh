# v5 coding GRPO: the policy writes a web page in a sandbox and a reward model scores a screenshot of it.
# Read ../agentic/agentic.sh first for the sandboxed multi-turn rollout; only the reward source differs.

# --sandbox_rewards true serves the --orm reward model on an HTTP endpoint next to the policy. At episode end
# the --episode_end plugin score_page (loaded by --external_plugins) screenshots index.html with Playwright and
# POSTs it there; the returned score becomes the episode reward, weighted by --env_reward_weight.
#
# --orm_task_type seq_cls with --orm_adapters "$RM_ADAPTER" attaches a trained scoring adapter to the --orm base
# model. Train one first, e.g. swift sft --task_type seq_cls --num_labels 1 --problem_type regression --tuner lora
# on screenshots labelled by page quality. RM_ADAPTER also accepts a twinkle:// URI of a training server.
#
# The sandbox needs Playwright with Chromium (pip install playwright && playwright install chromium), and
# Chromium needs far more address space than the 2 GB default: --sandbox_memory_limit_gb 9999 here, otherwise the
# screenshot step dies with "Target crashed".
#
# For --mode remote drop CUDA_VISIBLE_DEVICES, --sampler_mode, --attn_impl and --torch_dtype (the server owns the
# served model) and add --server_base_url plus --orm_adapters twinkle://<training id>/...
#
# Layout (colocate, one card): [0] = trainer dp1 + vLLM sampler + the --orm reward model behind its HTTP endpoint
#
# Budget: Qwen3.5-4B thinks first, and one episode has to write index.html with file tools AND open it in a
# browser. At --max_completion_length 1024 every trajectory is cut off mid-page (64/64 truncated, only 1 row
# ever reached a tool call), so --episode_end score_page never fires and NO row gets a score: advantages are
# all zero and loss/grad_norm stay 0 for every step. Turning thinking off alone does not help (2/64 scored).
# 4096 completion tokens with thinking off already yields a gradient (28/64 scored, grad_norm 1.0625), but
# --max_trajectory_tokens 6144 then caps the episode: at 8192 completion tokens only 46/64 rows get scored.
# Raising the trajectory cap as well scores 60/64 rows (grad_norm 0.636719). Thinking off is not required at
# these caps -- 8192/16384 with thinking still on scores 61/64 and gives grad_norm 0.383 from step 2 -- it is
# set because it shortens each episode, and because at 4096 completion tokens it is what makes the difference.
export USE_SWIFT_V5=1
CUDA_VISIBLE_DEVICES=0 \
RM_ADAPTER=output/rm/checkpoint-final \
swift rl \
    --rlhf_type grpo \
    --model Qwen/Qwen3.5-4B \
    --attn_impl flash_attention_2 \
    --dataset prompts.jsonl \
    --system "You are a front-end engineer. Write the page the user asks for to index.html with your file tools, then open it in a browser to check it." \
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
    --max_trajectory_tokens 16384 \
    --sampler_mode colocate \
    --vllm_gpu_memory_utilization 0.5 \
    --max_completion_length 8192 \
    --enable_thinking false \
    --max_length 8192 \
    --max_steps 20 \
    --log_completions true \
    --output_dir output/coding \
    --save_steps 10 \
    --save_total_limit 2
