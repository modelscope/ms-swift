# Cold-start SFT: rejection-sampled successful trajectories from a GRPO run, then LoRA SFT.
# Build the data first: python make_sft_from_completions.py output/coding_pro/completions.jsonl
# (keeps only rows whose check score == 1 (episode_end.check_report.score) and that were not
# truncated; multi-turn messages kept so the harness skill -- write file, open browser, read
# errors, fix -- is trained too).
# The resulting adapter initializes coding_pro.sh via COLDSTART_ADAPTER, so GRPO starts from a
# policy that already reaches the browser check instead of from a base that mostly truncates.
export USE_SWIFT_V5=1
: "${TWINKLE_SERVER_URL:?set the twinkle-server gateway root}"
: "${TWINKLE_API_KEY:?set the gateway bearer token}"

swift sft \
    --mode remote \
    --server_base_url "$TWINKLE_SERVER_URL" \
    --server_api_key "$TWINKLE_API_KEY" \
    --model Qwen/Qwen4-35B-A3B \
    --tuner lora \
    --lora_rank 32 \
    --lora_alpha 64 \
    --dataset sft_coldstart.jsonl \
    --max_length 16384 \
    --num_train_epochs 1 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --learning_rate 1e-4 \
    --warmup_ratio 0.05 \
    --logging_steps 1 \
    --save_steps 50 \
    --save_total_limit 2 \
    --output_dir output/coldstart_pro
