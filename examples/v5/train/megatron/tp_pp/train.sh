# v5 Megatron-backend SFT with tensor parallelism (tp2) on 2 GPUs.
export USE_SWIFT_V5=1

# --backend megatron selects the Megatron path on `swift sft`; the mesh comes from the parallel-size flags
# (--tensor_model_parallel_size, --pipeline_model_parallel_size, or --parallel_spec tp2pp2 at once) and
# NPROC_PER_NODE must equal their product with dp. --sequence_parallel here is Megatron's TP-region SP.
#
# Megatron uses --micro_batch_size (per rank per step) and --global_batch_size (whole optimizer step) instead
# of per_device_train_batch_size, and derives accumulation from them. --recompute_* trades memory for speed.
#
# To fit a bigger model: --use_distributed_optimizer for full-parameter training, and
# --optimizer_cpu_offload true --optimizer_offload_fraction 1 when the optimizer state no longer fits.
#
# Layout (tp2 on 2 cards): [0][1] = one tensor-parallel group, every layer split across both cards
#   --parallel_spec tp2pp2 on 4 cards: [0][1] = pp stage0 (tp2) -> [2][3] = pp stage1 (tp2)
PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' \
NPROC_PER_NODE=2 \
CUDA_VISIBLE_DEVICES=0,1 \
swift sft \
    --backend megatron \
    --model Qwen/Qwen3.5-4B \
    --dataset 'swift/self-cognition#600' \
    --tensor_model_parallel_size 2 \
    --sequence_parallel true \
    --micro_batch_size 1 \
    --global_batch_size 8 \
    --recompute_granularity full \
    --recompute_method uniform \
    --recompute_num_layers 1 \
    --finetune true \
    --min_lr 1e-5 \
    --lr_warmup_fraction 0.05 \
    --num_train_epochs 3 \
    --max_length 2048 \
    --save_steps 100 \
    --output_dir output
