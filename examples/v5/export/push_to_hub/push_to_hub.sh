# v5 export: push a model / adapter / export result to the hub.
export USE_SWIFT_V5=1

# --push_to_hub uploads what the preceding export step produced (merge_lora, quantize, ...); with no other
# step, as here, it uploads the adapter itself. Replace <model-id> and <sdk-token> before running.
swift export \
    --adapters output/vx-xxx/checkpoint-xxx \
    --push_to_hub true \
    --hub_model_id '<model-id>' \
    --hub_token '<sdk-token>'
