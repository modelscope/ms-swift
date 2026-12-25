#!/usr/bin/env bash
# Load the model's compatible environment first: CANN + ASCEND_RT_VISIBLE_DEVICES on NPU, CUDA on GPU.
# Training defaults to ray: join all nodes to one cluster (`ray start --head`, `ray start --address=<ip>:6379`)
# and run this ONCE on the head. NPROC_TOTAL is the cluster-wide width, used as --parallel_spec fsdp$WORLD.
set -euo pipefail
export USE_SWIFT_V5=1
export RAY_ADDRESS=${RAY_ADDRESS:-auto}
WORLD=${NPROC_TOTAL:-8}
# TUNER=full selects full fine-tuning; MODEL_TYPE=hy_v4_flash_vl selects image/video training.
MODEL_TYPE=${MODEL_TYPE:-hy_v4_flash}
if [[ "$MODEL_TYPE" == hy_v4_flash_vl ]]; then
    MODEL=${MODEL:-Tencent-Hunyuan/Hy4-Flash-VL}
else
    MODEL=${MODEL:-Tencent-Hunyuan/Hy4-Flash}
fi
# Layout (--parallel_spec fsdp$WORLD, cluster-wide width from NPROC_TOTAL):
#   [0 .. WORLD-1] = one FSDP2 shard group, params/grads/optimizer split across every card of every node
swift sft \
    --model "$MODEL" --model_type "$MODEL_TYPE" \
    --dataset "${DATASET:?Set DATASET to the text or VL fine-tuning dataset}" \
    --tuner "${TUNER:-lora}" --lora_rank 64 --lora_alpha 128 --lora_dropout 0.05 \
    --target_modules q_a_proj q_b_proj kv_a_proj_with_mqa kv_b_proj o_proj \
    --torch_dtype bfloat16 --attn_impl eager \
    --fsdp fsdp2 --parallel_spec "fsdp${WORLD}" \
    --model_kwargs '{"memory_efficient_init":true}' \
    --max_length 1024 --lazy_tokenize true --dataset_num_proc 4 \
    --per_device_train_batch_size "${WORLD}" --gradient_accumulation_steps 1 \
    --learning_rate 2e-4 --max_steps 20 --num_train_epochs 3 --warmup_steps 0 \
    --lr_scheduler cosine --gradient_checkpointing true --max_grad_norm 1 \
    --packing false --padding_free false \
    --save_steps 20 --save_total_limit 3 --logging_steps 1 --report_to none \
    --output_dir "${OUTPUT_DIR:-output/hy4-flash-sft-fsdp2}" "$@"
