# v5 export (megatron backend): convert weights between HF safetensors and Megatron-core (mcore) torch_dist.
export USE_SWIFT_V5=1

# --to_mcore converts HF -> torch_dist, --to_hf the other way (--mcore_model is then the source). The
# parallel sizes define the mcore layout, so to_hf must use one that can read those shards.
# --test_convert_precision compares both models' outputs (needs a second model in memory).
#
# Layout (4 ranks = tp2 x pp2, dp1; both legs use these sizes):
#   [0][1] = pp stage0 (tp2) -> [2][3] = pp stage1 (tp2); ep2 shards experts inside the tp2 ranks, no extra cards

# safetensors -> torch_dist
NPROC_PER_NODE=4 \
CUDA_VISIBLE_DEVICES=0,1,2,3 \
swift export \
    --backend megatron \
    --model Qwen/Qwen3-30B-A3B-Instruct-2507 \
    --to_mcore true \
    --tensor_model_parallel_size 2 \
    --expert_model_parallel_size 2 \
    --pipeline_model_parallel_size 2 \
    --test_convert_precision true \
    --output_dir Qwen3-30B-A3B-Instruct-2507-mcore

# torch_dist -> safetensors (--model is still required: the HF config defines the target architecture)
NPROC_PER_NODE=4 \
CUDA_VISIBLE_DEVICES=0,1,2,3 \
swift export \
    --backend megatron \
    --model Qwen/Qwen3-30B-A3B-Instruct-2507 \
    --mcore_model Qwen3-30B-A3B-Instruct-2507-mcore \
    --to_hf true \
    --tensor_model_parallel_size 2 \
    --expert_model_parallel_size 2 \
    --pipeline_model_parallel_size 2 \
    --test_convert_precision true \
    --output_dir Qwen3-30B-A3B-Instruct-2507-hf
