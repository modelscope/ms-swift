# v5 SFT with the Muon optimizer (full-parameter, single GPU).
export USE_SWIFT_V5=1

# --optim muon orthogonalises the update for the 2D hidden weights and runs AdamW for the rest; it needs
# --tuner full and tolerates lr 1e-4. The muon_* fields keep their defaults here. On Megatron use
# --optimizer muon, or dist_muon if overlap_grad_reduce / overlap_param_gather are on.
#
# --qk_clip_enabled defaults false: QK-Clip rescales the Q/K weights whenever a step's peak attention logit
# exceeds --qk_clip_tau, which suits from-scratch pretraining, not SFT -- an instruct model's logits already
# sit near 1e3, so enabling it needs a tau above them (the default --qk_clip_tau 10000); a smaller tau
# rescales Q/K on nearly every step.
CUDA_VISIBLE_DEVICES=0 \
swift sft \
    --model Qwen/Qwen3.5-4B \
    --attn_impl flash_attention_2 \
    --dataset 'swift/self-cognition#600' \
    --tuner full \
    --optim muon \
    --num_train_epochs 3 \
    --gradient_accumulation_steps 8 \
    --learning_rate 1e-4 \
    --warmup_ratio 0.05 \
    --max_length 2048 \
    --save_steps 100 \
    --output_dir output
