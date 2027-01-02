export USE_SWIFT_V5=0
# WeMM-Video (Qwen3.5/3.6 backbone + Whisper/Q-Former audio tower): image, audio, video and
# video-with-soundtrack fine-tuning. Adjust CUDA_VISIBLE_DEVICES / max_length to your hardware.
#
# Media rows use the standard multimodal jsonl format:
#   {"messages": [...], "images": ["a.jpg"], "audios": ["a.wav"], "videos": ["clip.mp4"]}
# To feed a video's original soundtrack alongside its frames (the checkpoint's `video_audio`
# input), set `"chat_template_kwargs": {"use_audio_in_video": true}` on the row or export
# USE_AUDIO_IN_VIDEO=1 for the whole run.
# Defaults freeze the vision and audio towers; pass --freeze_vit false --freeze_aligner false to
# train (or LoRA) the Whisper encoder, Q-Former and audio projection as well.
CUDA_VISIBLE_DEVICES=0 swift sft \
    --model WeChat-Vision/WeMM-Video-4B \
    --dataset 'AI-ModelScope/alpaca-gpt4-data-zh#500' \
    --tuner_type lora \
    --target_modules all-linear \
    --lora_rank 8 \
    --lora_alpha 32 \
    --freeze_vit true \
    --freeze_aligner true \
    --torch_dtype bfloat16 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 4 \
    --gradient_checkpointing true \
    --max_length 4096 \
    --learning_rate 1e-4 \
    --num_train_epochs 1 \
    --save_steps 100 \
    --eval_steps 100 \
    --logging_steps 5 \
    --output_dir output/wemm_video
