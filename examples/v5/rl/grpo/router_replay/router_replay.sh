# v5 GRPO with MoE routing replay, for a Qwen3-MoE policy. Read ../grpo.sh first; only the forward changes.
export USE_SWIFT_V5=1

# An MoE router picks experts from the current weights, so a training forward after the policy has drifted can
# re-route a token to different experts than the ones that generated it, corrupting the importance ratio.
# --router_replay_mode replays the generating routing instead of recomputing it.
#
# R2 (below) records the training model's own routing under the just-synced weights, costing one extra forward
# per window; use it when the sampler exports no routing. R3 replays what the sampler exported, enabled with
# --vllm_engine_kwargs '{"enable_return_routed_experts": true}'; if none is exported the run raises.
#
# GRPO-only and MoE-only, rejected with --chord_sft_dataset (those rows carry no routing); works on --backend hf
# and megatron alike. --target_modules q_proj k_proj v_proj o_proj keeps LoRA off the packed expert tensors,
# which all-linear would wrap and break the routing read on the transformers backend.
#
# No new metrics: replay shows up as an honest train/clip_ratio and train/approx_kl. For a smoke run take a
# `#64` slice and --max_steps 4; the MoE policy itself cannot be shrunk, since the routing is the feature.
#
# Qwen3-30B-A3B is ~61 GB in bf16, so trainer and sampler cannot share one card. --sampler_mode standalone with
# --parallel_spec dp4 = trainer [0,1,2,3] (one LoRA replica per card) and --sampler_parallel_spec tp2dp2 = two
# sampler replicas on [4,5] and [6,7], each split over two cards to leave room for the KV cache.
#
# Layout (standalone):
#   [0][1][2][3]   trainer dp4     -- one LoRA replica per card, records routing under synced weights
#   [4][5] [6][7]  sampler tp2dp2  -- two vLLM replicas, each tensor-parallel over 2 cards
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
swift rl \
    --rlhf_type grpo \
    --model Qwen/Qwen3-30B-A3B \
    --dataset 'AI-MO/NuminaMath-TIR#5000' \
    --system "You are a helpful math assistant. Solve the problem step by step and put your final answer within \boxed{}." \
    --target_modules q_proj k_proj v_proj o_proj \
    --orm accuracy \
    --router_replay_mode R2 \
    --parallel_spec dp4 \
    --sampler_parallel_spec tp2dp2 \
    --sampler_mode standalone \
    --max_completion_length 2048 \
    --max_length 3072 \
    --num_train_epochs 1 \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 4 \
    --learning_rate 1e-4 \
    --warmup_ratio 0.05 \
    --logging_steps 1 \
    --save_steps 100 \
    --save_total_limit 2 \
    --log_completions true \
    --output_dir output

# R3 variant: --router_replay_mode R3 --vllm_engine_kwargs '{"enable_return_routed_experts": true}' replays the
# sampler's exported routing and drops R2's extra record forward. If the engine exports no routing the run
# raises; stay on R2 with a sampler or build that does not report it.
