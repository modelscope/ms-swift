# v5 multi-node SFT through Ray: ONE driver command over a pre-started, cluster-wide Ray pool.
export USE_SWIFT_V5=1

# Start one cluster across the nodes, then run this ONCE on the head; there is no per-node command:
#   head:   ray start --head --port=6379 --num-gpus=2      worker: ray start --address=<head_ip>:6379 --num-gpus=2
#   driver: RAY_ADDRESS=<head_ip>:6379 bash train.sh
#
# --parallel_spec dp$NPROC_TOTAL is the TOTAL rank count across all nodes (nodes x gpus-per-node).
# --per_device_train_batch_size is per rank, so the global batch is per_device x dp x gradient_accumulation.
# Single-box simulation: ray start --head --num-gpus=4, then RAY_ADDRESS=auto NPROC_TOTAL=4 bash train.sh.
#
# Layout (dp$NPROC_TOTAL = nodes x gpus-per-node, e.g. 2x2): node0 [0][1] | node1 [2][3], one replica per rank
RAY_ADDRESS=${RAY_ADDRESS:-auto} \
NPROC_TOTAL=${NPROC_TOTAL:-4} \
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3} \
swift sft \
    --model Qwen/Qwen3.5-4B \
    --attn_impl flash_attention_2 \
    --dataset 'AI-ModelScope/alpaca-gpt4-data-zh#500' \
    --parallel_spec "dp$NPROC_TOTAL" \
    --ray_exp_name qwen05b_multinode_ray \
    --num_train_epochs 1 \
    --per_device_train_batch_size 8 \
    --gradient_accumulation_steps 2 \
    --warmup_ratio 0.05 \
    --max_length 2048 \
    --save_steps 100 \
    --save_total_limit 2 \
    --output_dir output
