# Step 3: train the screenshot reward model on the Twinkle Server (--mode remote).
# A seq_cls regression head on the Qwen3.5-4B vision-language base learns human aesthetics
# preferences; coding.sh serves it to the sandbox (--sandbox_rewards) and folds the score its
# episode_end plugin returns into the GRPO reward.
#
# Data first: python make_rm_data.py  ->  rm_data/rm_data.jsonl (chosen=1.0 / rejected=0.0).
# The server must host a seq_cls slot for Qwen/Qwen3.5-4B; the required slot settings are listed
# in README.md ("Server requirements").
export USE_SWIFT_V5=1
TWINKLE_SERVER_URL=${TWINKLE_SERVER_URL:-https://www.modelscope.cn/twinkle}
TWINKLE_API_KEY=${TWINKLE_API_KEY:-${MODELSCOPE_TOKEN:-}}
: "${TWINKLE_API_KEY:?set TWINKLE_API_KEY (or MODELSCOPE_TOKEN) to your ModelScope access token}"

swift sft \
    --mode remote \
    --server_base_url "$TWINKLE_SERVER_URL" \
    --server_api_key "$TWINKLE_API_KEY" \
    --model Qwen/Qwen3.5-4B \
    --task_type seq_cls \
    --num_labels 1 \
    --problem_type regression \
    --tuner lora \
    --lora_rank 8 \
    --lora_alpha 32 \
    --dataset rm_data/rm_data.jsonl \
    --max_length 4096 \
    --num_train_epochs 3 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --learning_rate 1e-4 \
    --warmup_ratio 0.05 \
    --logging_steps 1 \
    --save_steps 50 \
    --save_total_limit 2 \
    --output_dir output/rm
