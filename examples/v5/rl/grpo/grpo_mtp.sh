# v5 GRPO + MTP: train the model's own multi-token-prediction head and use it as the rollout drafter.
export USE_SWIFT_V5=1

# --mtp_num_layers is the switch: it builds, trains and exports the MTP heads, whose loss lands on the same
# response tokens as the policy loss. --mtp_loss_scaling_factor weighs it, --mtp_decoder_input_detach true
# stops its gradient at the main hidden states, --mtp_freeze true carries the head without training it.
#
# --weight_sync_backend full (the default) also ships the MTP block to the sampler's drafter; delta_sharded
# has no draft lane and is rejected, and colocate needs --sleep_level <= 1. Without the sync the drafter keeps
# the weights the engine booted from and acceptance decays as the policy moves.
#
# --vllm_speculative_config '{"method":"mtp",...}' enables the model-native drafter (method is `mtp` for every
# family). Watch rollout/spec_accept_rate and rollout/spec_accept_length: acceptance can be high while
# generation throughput still drops, so treat the speculative path as opt-in.
#
# --mtp_num_layers 1 matches this checkpoint's single MTP layer. --tuner full is needed because MTP layers are
# base parameters that all-linear LoRA does not target; --beta 0 avoids a second frozen reference model.
#
# --offload_optimizer true frees the optimizer state during rollout so trainer and vLLM fit on one card;
# --gradient_accumulation_fusion false avoids the APEX kernel. Keep --max_completion_length long enough to
# finish the derivation, or every sibling gets reward 0 and the group has no advantage.
#
# Layout (colocate, one card): [0] = Megatron trainer (full params) + vLLM sampler with the MTP drafter
#   --offload_optimizer true moves optimizer state to CPU during rollout; --sleep_level 1 frees the engine
CUDA_VISIBLE_DEVICES=0 \
swift rl \
    --rlhf_type grpo \
    --model Qwen/Qwen3.5-4B \
    --backend megatron \
    --tuner full \
    --dataset 'AI-MO/NuminaMath-TIR#128' \
    --system "You are a helpful math assistant. Solve the problem step by step and put your final answer within \boxed{}." \
    --attn_impl flash_attention_2 \
    --mtp_num_layers 1 \
    --mtp_loss_scaling_factor 0.2 \
    --mtp_decoder_input_detach true \
    --orm accuracy \
    --sampler_mode colocate \
    --vllm_gpu_memory_utilization 0.30 \
    --offload_optimizer true \
    --vllm_speculative_config '{"method":"mtp","num_speculative_tokens":1}' \
    --sleep_level 1 \
    --num_generations 4 \
    --beta 0 \
    --max_completion_length 4096 \
    --max_length 1536 \
    --max_steps 3 \
    --logging_steps 1 \
    --save_steps 1000 \
    --gradient_accumulation_fusion false \
    --output_dir output/grpo_mtp
