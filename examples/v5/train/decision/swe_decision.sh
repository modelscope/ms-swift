# v5 decision SFT on SWE-Decision (uchicagobooth/SWE-Decision): streaming `programming` rows, LoRA under the
# verbalizer head of any causal LM, one GPU, one question per sequence.
# The release is 15 GiB compressed and programming contexts run past 32K tokens: the `#N` budgets bound this
# smoke run and --max_length caps the state. A row longer than --max_length stops a `--strict true` run, so a
# full run either raises --max_length to cover the longest row or passes `--strict false` to skip such rows.
# Swap the subset to `routing`, or the dataset to `swe_decision_val`, to use another task or split.
# With modelscope<1.40 a second hub load in the same process (`--dataset` plus `--val_dataset`) fails; upgrade
# modelscope or drop --val_dataset.
export USE_SWIFT_V5=1
: "${SWE_MODEL_DIR:?set SWE_MODEL_DIR to a local causal LM checkpoint}"
: "${SWE_OUTPUT_DIR:?set SWE_OUTPUT_DIR to the run directory}"
swift sft \
    --model "$SWE_MODEL_DIR" --model_type generic_decision --task_type decision --mode local --backend hf \
    --dataset 'swe_decision:programming#2000' --val_dataset 'swe_decision_val:programming#200' \
    --split_dataset_ratio 0 --streaming true --strict true \
    --tuner lora \
    --loss scoring --padding_side left --attn_impl sdpa \
    --torch_dtype bfloat16 --max_length 32768 --learning_rate 1e-4 \
    --lora_rank 8 --lora_alpha 16 --lora_dropout 0 \
    --gradient_checkpointing true \
    --gradient_checkpointing_kwargs '{"use_reentrant": false}' \
    --dataloader_num_workers 0 --dataset_num_proc 1 \
    --per_device_train_batch_size 1 --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps 1 --max_steps "${SWE_MAX_STEPS:-4}" \
    --save_steps 2 --eval_steps 2 --save_strategy steps --eval_strategy steps \
    --save_only_model false --optim adamw_torch --logging_steps 1 \
    --report_to none --output_dir "$SWE_OUTPUT_DIR"
