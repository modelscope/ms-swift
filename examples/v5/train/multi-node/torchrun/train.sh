# v5 multi-node SFT under torchrun: run THIS SAME command on every node, only NODE_RANK differs.
# Training defaults to mode='ray' (one driver on a Ray cluster, see multi-node/ray); this example
# opts into torchrun with an explicit `--mode local`.
export USE_SWIFT_V5=1

# --mode local + NNODES / NPROC_PER_NODE / NODE_RANK / MASTER_ADDR / MASTER_PORT drive torchrun; world size is
# NNODES x NPROC_PER_NODE and --per_device_train_batch_size is per rank.
#
# All nodes must agree on everything except NODE_RANK and their local cards:
#   node 0: NODE_RANK=0 MASTER_ADDR=<rank0_ip> CUDA_VISIBLE_DEVICES=0,1 bash train.sh
#   node 1: NODE_RANK=1 MASTER_ADDR=<rank0_ip> CUDA_VISIBLE_DEVICES=0,1 bash train.sh
#
# Single-box simulation: two terminals, MASTER_ADDR=127.0.0.1 and disjoint CUDA_VISIBLE_DEVICES.
# Add --deepspeed zero2 (or zero3) to shard the optimizer/parameters for full-parameter training.
#
# Layout (NNODES x NPROC_PER_NODE = 4 ranks, pure dp): node0 [0][1] | node1 [0][1] (each node's local indices)
#   one full replica per rank; zero2/zero3 shards optimizer/params across those same 4 ranks
NNODES=${NNODES:-2} \
NPROC_PER_NODE=${NPROC_PER_NODE:-2} \
NODE_RANK=${NODE_RANK:?set NODE_RANK: 0 on the rank-0 node, 1..NNODES-1 on the workers} \
MASTER_ADDR=${MASTER_ADDR:?set MASTER_ADDR to the rank-0 node IP (127.0.0.1 for a single-box sim)} \
MASTER_PORT=${MASTER_PORT:-29500} \
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1} \
swift sft \
    --mode local \
    --model Qwen/Qwen3.5-4B \
    --attn_impl flash_attention_2 \
    --dataset 'AI-ModelScope/alpaca-gpt4-data-zh#500' \
    --num_train_epochs 1 \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 2 \
    --warmup_ratio 0.05 \
    --max_length 2048 \
    --save_steps 100 \
    --save_total_limit 2 \
    --output_dir output
