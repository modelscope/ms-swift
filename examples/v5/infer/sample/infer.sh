# v5 best-of-n scoring over a math dataset with TWO heterogeneous reward channels.
export USE_SWIFT_V5=1

#
#   PRM channel -- a separate process-reward MODEL (Qwen/Qwen2.5-Math-PRM-7B) passed as an item of --prm.
#                  It keeps its own weights resident on GPU.
#   ORM channel -- a pure FUNCTION (accuracy = MathAccuracy, backed by math_verify) passed as an item of
#                  --orm. It scores the sampled text and needs no GPU.
#
# A GPU-resident reward model needs its own Ray DeviceGroup, so the run is mode=ray (the default).
# --parallel_spec dp2 is the SAMPLER's layout here: two vLLM replicas on GPUs [0,1], data parallel
# (tp=pp=1). It is written because the sampler must not take every card: the PRM group is appended after it
# on [2,3], four GPUs in total. Without the flag the sampler would claim all four and leave the PRM none.
#
# --num_samples 8 draws a best-of-8 group per prompt; --output_format all stores every candidate plus
# each channel's score per row (the ranking-only knobs --reward_threshold/--n_best_to_keep apply to
# 'dpo', not 'all', so they are left unset here).
# MEASURED: not run — FAIL: PRM needs dedicated DeviceGroup (2026-11-24)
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
    --vllm_gpu_memory_utilization 0.85 \
    --max_new_tokens 2048 \
    --temperature 1.0 \
    --result_path ./output/math_prm_orm.jsonl
