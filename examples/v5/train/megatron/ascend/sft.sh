#!/usr/bin/env bash
# Use a matching Twinkle checkout, Megatron-Core, MegatronAdaptor, TENPU and mcore-bridge.
# Omitting --megatron_adaptor_config selects the provider and GDN kernels automatically.
set -eu
export USE_SWIFT_V5=1
export NPROC_PER_NODE=1
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-0}

swift sft \
    --mode local --backend megatron \
    --megatron_adaptor_config '{"provider":"ma","gdn_backend":"torch"}' \
    --model "${MODEL:-Qwen/Qwen3.5-0.8B}" \
    --dataset "${DATASET:-swift/self-cognition#32}" \
    --tuner full --micro_batch_size 1 --global_batch_size 1 \
    --learning_rate 1e-5 --max_steps 2 --max_length 256 \
    --logging_steps 1 --output_dir output
