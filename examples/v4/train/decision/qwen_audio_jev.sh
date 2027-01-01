#!/usr/bin/env bash
set -euo pipefail

# Run from the ms-swift checkout after following the Qwen-Audio-Jev setup in the v4 Decision guide.
: "${JEV_SOURCE:?Set JEV_SOURCE to the Qwen-Audio-Jev checkout}"
: "${JEV_CHECKPOINT:?Set JEV_CHECKPOINT to the local Tiny checkpoint}"
data="$JEV_SOURCE/finetune/ms_swift"
case $# in
    0) train="$data/examples/train.jsonl"; validation="$data/examples/validation.jsonl" ;;
    2)
        train=$1
        validation=$2
        python "$JEV_SOURCE/benchmark/check_splits.py" --train "$train" --validation "$validation"
        ;;
    *) echo "Usage: bash $0 [train.jsonl validation.jsonl]" >&2; exit 2 ;;
esac

work=$(mktemp -d "$PWD/jev-sft.XXXXXXXX")
echo "Output directory: $work"
python "$data/prepare.py" --data "$train" --split train --output "$work/train.jsonl"
python "$data/prepare.py" --data "$validation" --split validation --output "$work/validation.jsonl"

USE_SWIFT_V5=0 ACCELERATE_USE_CPU=true swift sft \
    --model "$JEV_CHECKPOINT" --model_type qwen_audio_jev --task_type decision --loss_type scoring \
    --dataset "$work/train.jsonl" --val_dataset "$work/validation.jsonl" \
    --tuner_type full --freeze_parameters_ratio 1 --trainable_parameters jev_decision_head. \
    --use_cpu true --device_map cpu --torch_dtype float32 --attn_impl sdpa \
    --bf16 false --fp16 false --gradient_checkpointing false \
    --strict true --max_length 2048 --lazy_tokenize true \
    --dataloader_num_workers 0 --dataset_num_proc 1 \
    --per_device_train_batch_size 3 --per_device_eval_batch_size 3 \
    --gradient_accumulation_steps 1 --num_train_epochs 2 \
    --lr_scheduler_type constant --learning_rate 0.001 --warmup_ratio 0 \
    --logging_steps 1 --eval_strategy epoch --save_strategy epoch \
    --report_to none --add_version false --output_dir "$work/run"

last=$(python -c 'import sys; from transformers.trainer_utils import get_last_checkpoint; print(get_last_checkpoint(sys.argv[1]))' "$work/run")
test -f "$last/trainer_state.json"
echo "Final checkpoint: $last"
if (( $# == 0 )); then
    python -m qwen_audio_jev --gpus 0 --checkpoint "$last" \
        --audio "$data/examples/down/28ef2a01_nohash_0.wav" \
        --task choice --question 'Which command word is spoken?' \
        --criteria '{"up":null,"down":null,"go":null}'
fi
