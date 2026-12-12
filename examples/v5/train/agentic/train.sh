# v5 agentic SFT: fine-tune tool use on an agent dataset, weighted by --loss_scale.
export USE_SWIFT_V5=1

# The chat template comes from the model; --loss_scale picks how the agent transcript is weighted. `react`
# up-weights Action / Action Input (the spans to emit) and zeroes the Observation content; use `hermes` for
# function-calling data with a `tools` column. Strategies chain with '+', e.g. last_round+react.
#
# Transcripts are long, so --max_length 4096 and --truncation_strategy delete drops over-long rows instead of
# cutting an Action/Observation span in half.
CUDA_VISIBLE_DEVICES=0 \
swift sft \
    --model Qwen/Qwen3.5-4B \
    --attn_impl flash_attention_2 \
    --dataset 'iic/ms_agent#2000' \
    --loss_scale react \
    --truncation_strategy delete \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 8 \
    --warmup_ratio 0.05 \
    --max_length 4096 \
    --save_steps 100 \
    --save_total_limit 2 \
    --split_dataset_ratio 0.01 \
    --output_dir output
