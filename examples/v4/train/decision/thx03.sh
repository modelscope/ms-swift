export USE_SWIFT_V5=0
# Typed-decision (System-1) fine-tuning of THX-03 Lite.
#
# THX-03 reads ALL of a record's questions jointly in ONE forward. The state is read on its own, then every
# question with its options sees the state and the other questions (block attention in the full-attention
# layers). A mixer head scores each option from four mean-pooled roles: state, instructions, option, readout.
# `--model_type thx03` builds the Qwen3.5 hybrid backbone (vision + gated-deltanet / full attention) from the
# release's own config.json and attaches the head as `scoring_head`.
#
# `--loss_type distill_rps` is KL(target || model) over each question's options (+ RPS on `score`), so
# `targets` may be one-hot gold answers or full soft distributions (e.g. a teacher's probabilities).
# The head is trained jointly and saved beside the adapter. For full fine-tuning use `--tuner_type full`, drop
# the `target_modules` and `lora_*` lines and lower the learning rate. Packing / padding_free is not supported.
#
# The Engram table, Proof, value search and the box head of the release are neither loaded nor trained.
#
# sh examples/v4/train/decision/thx03.sh
MODELSCOPE_ENDPOINT=https://www.modelscope.ai \
USE_HF=0 \
CUDA_VISIBLE_DEVICES=0 \
swift sft \
    --external_plugins examples/v4/train/decision/dataset.py \
    --model HAL-X/THX-03-Lite \
    --model_type thx03 \
    --task_type decision \
    --loss_type distill_rps \
    --dataset thx03_decision \
    --tuner_type lora \
    --target_modules all-linear \
    --freeze_vit true \
    --torch_dtype bfloat16 \
    --attn_impl sdpa \
    --num_train_epochs 1 \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --learning_rate 1e-4 \
    --lora_rank 16 \
    --lora_alpha 32 \
    --gradient_accumulation_steps 4 \
    --gradient_checkpointing true \
    --logging_steps 1 \
    --save_steps 50 \
    --save_total_limit 2 \
    --max_length 8192 \
    --split_dataset_ratio 0 \
    --output_dir output \
    --dataloader_num_workers 1
