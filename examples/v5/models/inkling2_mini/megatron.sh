#!/usr/bin/env bash
export USE_SWIFT_V5=1
# inkling2_mini LoRA SFT: Megatron backend, EP8 on 8 GPUs through Ray (run once on the head node). Needs an
# mcore-bridge build registering inkling2_loop; --expert_model_parallel_size must be >=2 (EP=1 exceeds the TE
# tensor limit). --attn_impl local is Megatron's attention; --recompute_granularity trades memory for speed.
#
# Layout (ep8 on 8 ranks, tp1 pp1): [0]..[7] each hold 1/8 of the experts; dense weights replicated per rank
NPROC_PER_NODE=8 \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
swift sft \
    --backend megatron \
    --model thinkingmachines/Inkling-2-Mini \
    --dataset swift/self-cognition#500 \
    --tuner lora \
    --lora_rank 8 \
    --lora_alpha 32 \
    --lora_dropout 0 \
    --target_modules all-linear \
    --torch_dtype bfloat16 \
    --attn_impl local \
    --expert_model_parallel_size 8 \
    --language_model_only true \
    --use_distributed_optimizer false \
    --moe_router_load_balancing_type none \
    --bias_activation_fusion false \
    --recompute_granularity full \
    --recompute_method uniform \
    --recompute_num_layers 1 \
    --padding_free true \
    --max_length 1024 \
    --per_device_train_batch_size 1 \
    --global_batch_size 8 \
    --num_train_epochs 1 \
    --learning_rate 1e-4 \
    --logging_steps 1 \
    --save_steps 100 \
    --output_dir output/inkling2_mini-megatron
