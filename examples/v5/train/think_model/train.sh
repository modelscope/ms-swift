# v5 thinking-mode control (--enable_thinking): train a hybrid-reasoning model (Qwen3) in think or non-think mode.
export USE_SWIFT_V5=1

#
# Qwen3 is a hybrid thinking model: the same weights can answer directly, or first emit a <think>...</think>
# rationale. Which behaviour a training run teaches is controlled at the TEMPLATE layer, not by a different
# model. `--enable_thinking` (TemplateConfig.enable_thinking) is the switch:
#   true  -> the template runs in thinking mode; the reasoning span is part of the trained target.
#   false -> non-thinking mode; the model is trained to answer without a visible rationale.
#   unset -> follow the checkpoint's default (Qwen3-0.6B defaults to thinking on).
# Related knobs: `--preserve_thinking` keeps think blocks already present in the data verbatim instead of
# re-deriving them; `--add_non_thinking_prefix` (default true) prepends the empty-think prefix so a
# non-thinking turn is explicit; `--loss_scale ignore_empty_think` (see swift/loss_scale/mapping.py) drops an
# empty <think> from the loss.
#
# self-cognition is used only because it is small and cached so the smoke is quick; it demonstrates that the
# flag is accepted and the run converges. For a real reasoning run point --dataset at data whose responses
# actually contain rationales, and pair --enable_thinking true with --preserve_thinking.
# MEASURED: peak VRAM ~2 GiB/card (Qwen3.5-0.8B, 4-step smoke, 1 card(s), 2026-11-24)
CUDA_VISIBLE_DEVICES=0 \
swift sft \
    --model Qwen/Qwen3-0.6B \
    --enable_thinking true \
    --dataset 'swift/self-cognition#600' \
    --num_train_epochs 3 \
    --gradient_accumulation_steps 8 \
    --warmup_ratio 0.05 \
    --max_length 4096 \
    --save_steps 100 \
    --save_total_limit 2 \
    --split_dataset_ratio 0.01 \
    --output_dir output
