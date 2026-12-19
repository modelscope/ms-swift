# v5 RSI: the self-improvement loop (propose / verify / train / evaluate / adopt) on one GPU.
export USE_SWIFT_V5=1

# The loop takes no --dataset: each round's training data is authored by the model itself and kept only
# after an execution-based verifier recomputes every claim in it, and authored problems that repeat a
# dev question are dropped before training. --rsi_dev_dataset is the frozen set the per-round adoption
# reads; a round replaces the active checkpoint only when dev accuracy does not regress. --rsi_test_dataset
# is scored once after the last round, so the final number carries no dev selection pressure. An absent
# --tuner means full-parameter training (the lr defaults to 1e-5), since an adopted checkpoint must be a
# complete weights directory the next round can load directly. --enable_thinking false keeps thinking-first
# models inside the loop's tight generation budgets (reasoning alone would exhaust them); the held-out sets
# are anchored to this script's location so the script works from any CWD.
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
CUDA_VISIBLE_DEVICES=0 \
swift rsi \
    --model Qwen/Qwen3.5-4B \
    --attn_impl flash_attention_2 \
    --rsi_dev_dataset "$SCRIPT_DIR/dev_math.jsonl" \
    --rsi_test_dataset "$SCRIPT_DIR/test_math.jsonl" \
    --rsi_rounds 3 \
    --rsi_proposals 32 \
    --rsi_problems_per_prompt 8 \
    --rsi_proposal_temperature 0.9 \
    --enable_thinking false \
    --num_train_epochs 2 \
    --gradient_accumulation_steps 2 \
    --max_length 2048 \
    --output_dir output
