# v5 sequence-classification SFT: a --num_labels-wide head on the causal LM.
export USE_SWIFT_V5=1

# --task_type seq_cls + --problem_type single_label_classification selects cross-entropy; use regression with
# --num_labels 1 for a scalar MSE head, or multi_label_classification for BCE. The head is freshly
# initialized, so --tuner full (with LoRA it would have to be listed in modules_to_save).
#
# Rows need an int `label` beside `messages`. Use the registered view `hc3-zh:finance_cls`, not the raw hub id,
# so the label column is emitted; offline fallback: examples/v5/train/data/seq_cls.jsonl.
CUDA_VISIBLE_DEVICES=0 \
swift sft \
    --model Qwen/Qwen3.5-4B \
    --attn_impl flash_attention_2 \
    --task_type seq_cls \
    --num_labels 2 \
    --problem_type single_label_classification \
    --dataset 'hc3-zh:finance_cls#2000' \
    --tuner full \
    --num_train_epochs 3 \
    --per_device_train_batch_size 2 \
    --warmup_ratio 0.05 \
    --max_length 512 \
    --logging_steps 1 \
    --save_steps 100 \
    --save_total_limit 2 \
    --output_dir output
