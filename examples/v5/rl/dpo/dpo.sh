# v5 DPO with LoRA: learn from chosen / rejected pairs, no reward model and no rollout.
export USE_SWIFT_V5=1

# --rlhf_type dpo maximises the margin between the implicit rewards beta * (logp_policy - logp_reference) of the
# chosen and rejected completions. --beta weights the anchor to the reference (larger = tighter leash).
# --per_device_train_batch_size counts preference pairs; each row becomes two sequences internally.
#
# Under LoRA the reference is the base with the adapter disabled -- no second model and no extra card, and
# --ref_model is rejected. A full-parameter run loads a frozen reference (--ref_model to override its
# checkpoint, --ref_parallel_spec for its cards, --offload_ref_model true to keep it on CPU while training).
#
# Variants, all off by default: --rpo_alpha adds an SFT term on the chosen response, --loss_type selects
# ipo / hinge / a weighted mix via --loss_weights, --reference_free true drops the anchor, --f_divergence_type
# reshapes the margin. --padding_free true helps on length-varied pairs.
#
# Judge by rewards/margins rising and rewards/accuracies approaching 1, not the loss. There is no eval loop:
# --eval_steps / --split_dataset_ratio raise. --attn_impl flash_attention_2 avoids a cuDNN SDPA kernel whose
# bf16 backward returns NaN.
#
# Layout (no --parallel_spec -> trainer takes every visible card):
#   [0] trainer dp1 (LoRA) -- reference is the same base with the adapter disabled, no second card
#   full-parameter on one card: add --tuner full --sampler_mode colocate --offload_ref_model true
#   -> [0] trainer + reference, and DROP --learning_rate 1e-4 above: that is a LoRA-scale rate, and the
#   full-parameter default derived for you is 1e-6. Keeping 1e-4 drives rewards/margins past 80 by step 3
#   (accuracies 100%), where -log sigmoid(margin) underflows bf16 and loss AND grad_norm report a true 0
#   for every remaining step. At the derived 1e-6 the same 5 steps stay live (grad_norm 300->246,
#   margins 0->0.29), which is the shape to look for.
CUDA_VISIBLE_DEVICES=0 \
swift rl \
    --rlhf_type dpo \
    --model Qwen/Qwen3.5-4B \
    --dataset 'hjh0119/shareAI-Llama3-DPO-zh-en-emoji#10000' \
    --attn_impl flash_attention_2 \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 8 \
    --learning_rate 1e-4 \
    --warmup_ratio 0.05 \
    --max_length 2048 \
    --save_steps 100 \
    --save_total_limit 2 \
    --output_dir output
