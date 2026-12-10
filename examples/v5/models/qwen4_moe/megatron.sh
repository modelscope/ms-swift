#!/usr/bin/env bash
export USE_SWIFT_V5=1
# qwen4_moe LoRA SFT: Megatron backend, EP8 on 8 GPUs through Ray (run once on the head node). Needs an
# mcore-bridge build registering the qwen4_moe -> qwen4_exp alias. --target_modules names the mcore projection
# names; --global_batch_size is the whole-step batch; NGRAM_EMBEDDING_CPU_OFFLOAD keeps the PLE table on host.
#
# Layout (tp1 pp1 ep8 on 8 ranks): [0]..[7] each hold 1/8 of the experts; dense weights replicated per rank
NGRAM_EMBEDDING_CPU_OFFLOAD=1 \
PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' \
NPROC_PER_NODE=8 \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
swift sft \
    --backend megatron \
    --model Qwen/Qwen4-35B-A3B \
    --dataset AI-ModelScope/alpaca-gpt4-data-en#2000 \
    --tuner lora \
    --lora_rank 8 \
    --lora_alpha 32 \
    --target_modules in_proj out_proj linear_proj linear_qkv \
    --tensor_model_parallel_size 1 \
    --expert_model_parallel_size 8 \
    --pipeline_model_parallel_size 1 \
    --moe_permute_fusion true \
    --moe_aux_loss_coeff 1e-3 \
    --per_device_train_batch_size 1 \
    --global_batch_size 8 \
    --recompute_granularity full \
    --recompute_method uniform \
    --recompute_num_layers 1 \
    --mtp_num_layers 0 \
    --torch_dtype bfloat16 \
    --learning_rate 1e-4 \
    --num_train_epochs 3 \
    --max_length 2048 \
    --padding_free false \
    --logging_steps 1 \
    --save_steps 100 \
    --output_dir output/Qwen4-35B-A3B-megatron
