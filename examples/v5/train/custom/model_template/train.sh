# v5 custom model + template: register a model family and a chat template from a plugin file.
export USE_SWIFT_V5=1

# --external_plugins imports model.py before anything is built: @register_model registers the loader that
# --model_type custom_im selects, register_model(ModelMeta) the metadata the template path validates, and
# register_template the chat format that --template custom_im selects. --model still names the checkpoint.
CUDA_VISIBLE_DEVICES=0 \
swift sft \
    --external_plugins examples/v5/train/custom/model_template/model.py \
    --model Qwen/Qwen2.5-0.5B-Instruct \
    --model_type custom_im \
    --template custom_im \
    --dataset 'swift/self-cognition#600' \
    --num_train_epochs 1 \
    --gradient_accumulation_steps 8 \
    --warmup_ratio 0.05 \
    --max_length 2048 \
    --save_steps 100 \
    --save_total_limit 2 \
    --split_dataset_ratio 0.01 \
    --output_dir output
