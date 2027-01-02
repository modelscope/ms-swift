# v5 best-of-n scoring over a math dataset with TWO heterogeneous reward channels.
export USE_SWIFT_V5=1

# --orm accuracy is a rule (no GPU); --prm names a reward model that keeps its weights on GPU, so it needs
# its own cards: --parallel_spec dp2 = sampler on [0,1], --prm_parallel_spec dp2 = PRM on [2,3].
# --num_samples 8 draws a best-of-8 group per prompt and --output_format all stores each candidate's scores.
#
# Layout (cards taken in order, --orm accuracy is a rule and holds no card):
#   [0] [1] sampler dp2 (two vLLM replicas) | [2] [3] PRM dp2 (reward model on its own cards)
#
# Qwen3.5-4B is thinking-first (checkpoint jinja defaults enable_thinking to True): at --max_new_tokens
# 2048 the whole budget goes into reasoning, the final answer stays empty and the row is dropped.
# Raising the budget is not a reliable pairing (runaway thinking stays open even at 8192), so pair the
# budget with --enable_thinking false: every candidate then yields a visible answer within 2048.
CUDA_VISIBLE_DEVICES=0,1,2,3 \
swift infer \
    --model Qwen/Qwen3.5-4B \
    --sampler vllm \
    --dataset 'AI-MO/NuminaMath-TIR#500' \
    --num_samples 8 \
    --output_format all \
    --orm accuracy \
    --prm Qwen/Qwen2.5-Math-PRM-7B \
    --parallel_spec dp2 \
    --prm_parallel_spec dp2 \
    --vllm_gpu_memory_utilization 0.85 \
    --max_new_tokens 2048 \
    --enable_thinking false \
    --temperature 1.0 \
    --result_path ./output/math_prm_orm.jsonl
