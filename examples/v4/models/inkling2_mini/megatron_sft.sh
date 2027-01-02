export USE_SWIFT_V5=0
# 8 * B200, EP=8, LoRA on attention + experts; measured 2.31 s/it, 21.9 GiB peak (L=1024).
# Experts need EP>=2: 12288 tensors per optimizer apply at EP=1, above the TE limit.
# `--target_modules all-linear` expands to the six attention projections plus `linear_fc1/2`.
NPROC_PER_NODE=${NPROC_PER_NODE:-8} \
EP_SIZE=${EP_SIZE:-8} \
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7} \
megatron sft \
    --tuner_type lora \
    --model thinkingmachines/Inkling-2-Mini \
    --dataset "${DATASET:-swift/self-cognition#500}" \
    --target_modules all-linear \
    --lora_rank 8 \
    --lora_alpha 32 \
    --lora_dropout 0 \
    --torch_dtype bfloat16 \
    --bf16 true \
    --expert_model_parallel_size ${EP_SIZE} \
    --language_model_only true \
    --use_distributed_optimizer false \
    --moe_router_load_balancing_type none \
    --bias_activation_fusion false \
    --attention_backend local \
    --recompute_granularity full \
    --recompute_method uniform \
    --recompute_num_layers 1 \
    --padding_free true \
    --max_length 1024 \
    --micro_batch_size 1 \
    --global_batch_size 8 \
    --num_train_epochs 1 \
    --lr 1e-4 \
    --logging_steps 1 \
    --save_steps 100 \
    --output_dir output/inkling2_mini_megatron "$@"

# Throughput first (needs ~50 GiB per GPU): add
#   --recompute_granularity none   → 1.29 s/it
# Attention-only LoRA (no experts): list the six projections instead of all-linear.
# Full tuning: --tuner_type full --freeze_vit false --freeze_aligner false
