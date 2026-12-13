# v5 merge: fold a LoRA adapter into its base weights and save one plain model.
export USE_SWIFT_V5=1

# --adapters alone is enough: the checkpoint's args.json restores --model / --template, and the base is
# loaded full-precision because a quantized base cannot absorb LoRA deltas. Output defaults to
# {adapter}-merged; --output_dir overrides it and --replace_if_exists allows overwriting an existing one.
swift merge \
    --adapters output/vx-xxx/checkpoint-xxx \
    --replace_if_exists false
