# v5 REWARD MODEL inference: score a whole conversation with one scalar reward.
export USE_SWIFT_V5=1

# A reward model is --task_type seq_cls with --num_labels 1; each data row is a full conversation and the
# score covers the whole exchange. The head must be trained: point --model at a real reward checkpoint or
# --adapters at the LoRA from `swift rl --rlhf_type rm`, otherwise the score head is randomly initialized.
CUDA_VISIBLE_DEVICES=0 \
swift infer \
    --model Qwen/Qwen3.5-4B \
    --attn_impl flash_attention_2 \
    --task_type seq_cls \
    --num_labels 1 \
    --sampler transformers \
    --dataset examples/v5/infer/data/reward_model.jsonl \
    --max_batch_size 8 \
    --output_format all \
    --result_path ./output/reward_model_infer.jsonl
