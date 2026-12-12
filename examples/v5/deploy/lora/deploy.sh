# v5 deploy: serve a swift-trained LoRA checkpoint as an OpenAI endpoint.
export USE_SWIFT_V5=1

# --adapters reads the checkpoint's args.json, so the base model, template and dtype come back on their own.
# --merge_lora true folds the adapter into the base and serves one model under --served_model_name.
# Clients call {--route_prefix}/chat/completions with that name as `model`.
CUDA_VISIBLE_DEVICES=0 \
swift deploy \
    --adapters swift/test_lora \
    --merge_lora true \
    --sampler vllm \
    --served_model_name merged \
    --host 0.0.0.0 \
    --route_prefix /api/v1 \
    --api_key EMPTY
