# Step 1: train the decision reward model that grpo.sh scores with.
#
# A decision (System-1) RM is a causal LM plus a verbalizer readout head: it answers ONE question
# with a fixed option set, and the head reads the option tokens' lm_head columns. --model_type
# generic_decision builds that head from the base tokenizer (JevVerbalizerHead.from_tokenizer), so
# any causal LM works; --task_type decision selects the decision readout and --loss scoring its
# loss. The score slots are reserved for exactly ['0'..'5'], which is the scale rm_template.py
# reads back -- keep them in agreement.
#
# The dataset must carry the decision columns (kinds / questions / options, plus target_probs for
# the training target); see examples/v5/train/decision for the registered decision datasets and
# their preprocessors. Point RM_DATASET at one of those, or at your own rating data.
#
# --padding_side left: the head reads the last prompt token, and the decision batch assembly
# resolves the padding side from the collated mask. --attn_impl sdpa keeps this smoke run off the
# fused kernels; JevTemplate opts into padding_free, but this run does not need it.
export USE_SWIFT_V5=1
RM_MODEL=${RM_MODEL:-Qwen/Qwen3.5-4B}
RM_DATASET=${RM_DATASET:-swe_decision:programming#2000}
OUTPUT_DIR=${OUTPUT_DIR:-output/decision_rm}

swift sft \
    --model "$RM_MODEL" \
    --model_type generic_decision \
    --task_type decision \
    --mode local \
    --backend hf \
    --dataset "$RM_DATASET" \
    --tuner lora \
    --lora_rank 8 \
    --lora_alpha 16 \
    --loss scoring \
    --padding_side left \
    --attn_impl sdpa \
    --torch_dtype bfloat16 \
    --max_length 8192 \
    --learning_rate 1e-4 \
    --gradient_checkpointing true \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --max_steps 200 \
    --save_steps 50 \
    --save_total_limit 2 \
    --logging_steps 1 \
    --report_to none \
    --output_dir "$OUTPUT_DIR"
