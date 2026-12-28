# Screenshot reward model, refined: a seq_cls regression head trained on rendered pages.
# Step 0 (once, on the machine that serves the RM): give the base a fixed 1-wide score head, so
# every server worker loads the same head (cookbook/client/twinkle/prepare_seq_cls_model.py):
#   python cookbook/client/twinkle/prepare_seq_cls_model.py --num-labels 1 --output-dir output/rm_base
# Step 1: build labelled screenshots from rollout logs (make_rm_data_pro.py). The label is the
# episode's check score (episode_end.check_report.score) -- a PROGRAMMATIC quality proxy, not human
# aesthetics. This RM therefore densifies the checklist signal into pixels; it is a starting point,
# iterate it with human or pairwise preference labels once the loop runs. Do not claim it measures
# beauty.
# Step 2: train. The head is freshly initialized, so LoRA must save it: --modules_to_save score
# (the head attribute name, see prepare_seq_cls_model.py). Without it the head stays random.
#
# VERIFY THE RM ACTUALLY SEES IMAGES before trusting it: score the same prompt with two different
# screenshots via examples/v5/infer/reward_model/infer.sh; identical scores mean the head is
# text-only and the whole screenshot channel is dead. Qwen3.5 seq_cls loads on the VL config, but
# image consumption is a verify-before-trust item of this recipe, not an assumption.
#
# Remote serving: upload output/rm_base and the trained adapter to the training server, then point
# coding_pro.sh's RM_ADAPTER at twinkle://<training id>/checkpoint-final.
export USE_SWIFT_V5=1
CUDA_VISIBLE_DEVICES=0 \
swift sft \
    --model output/rm_base \
    --task_type seq_cls \
    --num_labels 1 \
    --problem_type regression \
    --tuner lora \
    --lora_rank 8 \
    --modules_to_save score \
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
    --output_dir output/rm_pro
