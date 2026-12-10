# v5 GRPO + MTP: train the model's own multi-token-prediction head and use it as the rollout drafter.
export USE_SWIFT_V5=1

#
# MTP is three coupled pieces. Each one alone is a silent no-op, which is why they are set together:
#
#   1. THE TRAINER-SIDE HEAD (`--mtp_num_layers`)
#      Setting the depth IS the switch: the heads are built, loaded, trained and exported, exactly as
#      in SFT. The RL step hands Megatron a response-only `loss_mask`, so the MTP loss lands on the
#      same tokens as the policy loss. `--mtp_loss_scaling_factor` weighs it against the GRPO loss;
#      `--mtp_decoder_input_detach true` is verl's `detach_encoder` -- the MTP gradient stops at the
#      main hidden states, so the head learns and the policy does not see the extra loss. Want the
#      head carried but NOT trained? `--mtp_freeze true` (there is no second enable flag).
#
#   2. THE WEIGHT SYNC (`--weight_sync_backend full`, the default)
#      mcore-bridge exports the checkpoint's MTP block, and twinkle's vLLM worker extension feeds
#      that same stream to the engine's drafter after the main load -- vLLM's target loader drops
#      MTP keys on purpose. Without this the rollout keeps drafting with the head the engine booted
#      from, and acceptance decays as the policy moves. `delta_sharded` has no draft lane (rejected
#      at validation time), and colocate needs `--sleep_level <= 1` for the same reason.
#
#   3. THE ROLLOUT DRAFTER (`--vllm_speculative_config`)
#      vLLM spells the model-native drafter `mtp` for every family; older builds used the family
#      name (`qwen3_5_mtp` / `qwen3_next_mtp` / `deepseek_mtp`) and warn on it. The engine reports
#      draft/accept counters through its stat-logger channel, which twinkle drains into
#      `rollout/spec_accept_rate` + `rollout/spec_accept_length` in every step record. Watch those
#      two: throughput alone cannot tell "spec is helping" from "spec is idle".
#
# MODEL: Qwen3.5-4B ships one MTP layer (`text_config.mtp_num_hidden_layers: 1`), so `--mtp_num_layers 1`
# matches the checkpoint and nothing has to be randomly initialised. Dense 4B full-parameter fits
# trainer + sampler on four H20s; an 80B MoE would not (parameters plus Adam exceed the node).
#
# MEASURED on H20 with Qwen3.5-35B-A3B: acceptance 92.3%, mean accept length 1.92, but generation
# throughput fell 3633 -> 2321 tok/s (-36%). Verl reports the same shape for mimo-7B on H20, so treat
# MTP rollout as an opt-in: the head is still worth training (it is what keeps the draft current),
# but do not assume the spec path pays for itself on this hardware.
#
# COMPLETION LENGTH is not an MTP knob but it decides whether this example learns anything: the
# `accuracy` ORM reads the answer out of `\boxed{}`, so a budget too short to finish the derivation
# gives every sibling in a group the same zero reward -- and a GRPO group with no reward variance has
# no advantage and therefore no gradient.
#
# FULL PARAMETERS, not LoRA: the MTP layers are base parameters, so a LoRA run only trains them when
# the adapter targets them (`all-linear` does not). `--beta 0` keeps this example to one model; a
# KL-to-reference term needs a second frozen copy on other GPUs for a full-param run.
#
# `--offload_optimizer` + `--gradient_accumulation_fusion false` are not MTP knobs:
#   * colocate shares the GPUs between trainer and vLLM, and a 4B full-param optimizer state is what
#     squeezes the sampler out -- offloading it during rollout is what makes the two fit;
#   * the accumulation-fusion kernel comes from APEX (`fused_weight_gradient_mlp_cuda`); without an
#     APEX install Megatron raises at the first backward.
CUDA_VISIBLE_DEVICES=0,1,2,3 \
swift rl \
    --rlhf_type grpo \
    --model Qwen/Qwen3.5-4B \
    --backend megatron \
    --dataset 'AI-MO/NuminaMath-TIR#128' \
    --system "You are a helpful math assistant. Solve the problem step by step and put your final answer within \boxed{}." \
    --torch_dtype bfloat16 \
    --attn_impl flash_attention_2 \
    --mtp_num_layers 1 \
    --mtp_loss_scaling_factor 0.2 \
    --mtp_decoder_input_detach true \
    --orm accuracy \
    --parallel_spec dp4 \
    --vllm_mode colocate \
    --vllm_gpu_memory_utilization 0.30 \
    --offload_optimizer true \
    --vllm_speculative_config '{"method":"mtp","num_speculative_tokens":1}' \
    --sleep_level 1 \
    --num_generations 4 \
    --advantage_estimator grpo \
    --epsilon 0.2 \
    --beta 0 \
    --temperature 1.0 \
    --max_completion_length 4096 \
    --max_length 1536 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 1 \
    --learning_rate 1e-6 \
    --warmup_ratio 0.0 \
    --max_steps 3 \
    --logging_steps 1 \
    --save_steps 1000 \
    --gradient_checkpointing true \
    --gradient_accumulation_fusion false \
    --output_dir output/grpo_mtp \
    --report_to tensorboard
