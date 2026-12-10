# v5 Megatron-backend MoE SFT: expert parallelism (ep4) on 4 GPUs, Qwen3-30B-A3B (128 experts, top-8, 3B active).
export USE_SWIFT_V5=1

# --expert_model_parallel_size 4 shards the 128 experts 4-way (32 per rank) and routes each token to its top-8
# experts across ranks (--moe_token_dispatcher_type alltoall). World size = tp x pp x ep x dp, so NPROC_PER_NODE
# is 4. --moe_grouped_gemm runs local experts as one GEMM; --moe_aux_loss_coeff weights load balancing.
#
# --micro_batch_size / --global_batch_size are Megatron's batch knobs. Bigger sparse models raise ep (and add
# --pipeline_model_parallel_size) across more nodes; full-parameter training wants --use_distributed_optimizer,
# plus --optimizer_cpu_offload true when the state does not fit.
#
# Layout (ep4 on 4 ranks, tp1 pp1): [0] experts 0-31 | [1] 32-63 | [2] 64-95 | [3] 96-127
#   dense/attention weights are replicated per rank; tokens alltoall to the ranks owning their top-8 experts
PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' \
NPROC_PER_NODE=4 \
CUDA_VISIBLE_DEVICES=0,1,2,3 \
swift sft \
    --backend megatron \
    --model Qwen/Qwen3-30B-A3B \
    --dataset 'swift/self-cognition#600' \
    --expert_model_parallel_size 4 \
    --moe_token_dispatcher_type alltoall \
    --moe_grouped_gemm true \
    --moe_permute_fusion true \
    --moe_aux_loss_coeff 1e-3 \
    --micro_batch_size 1 \
    --global_batch_size 8 \
    --recompute_granularity full \
    --recompute_method uniform \
    --recompute_num_layers 1 \
    --finetune true \
    --attention_backend flash \
    --min_lr 1e-5 \
    --lr_warmup_fraction 0.05 \
    --num_train_epochs 3 \
    --max_length 2048 \
    --save_steps 100 \
    --output_dir output
