# v5 custom dataset, declared as DATA (no Python): --custom_dataset_info + a dataset_info JSON.
export USE_SWIFT_V5=1

#
# Most custom datasets differ from a built-in one only in *what* they are -- a local file / a hub id,
# which subsets exist, and which raw column means query vs response -- not in *how* they are read. Those
# need no code: declare them in a JSON file (the same shape as dev's built-in dataset_info.json) and pass
# it to --custom_dataset_info. dev synthesises a DatasetLoader per entry (register_dataset_info), so a
# JSON-declared dataset and a hand-written one are identical downstream.
#
# This example registers `my_qa` from the sibling data.jsonl, whose columns are named prompt/completion;
# the entry's `columns` map renames them to swift's standard query/response, so the auto preprocessor
# reads the rows with no custom Python. `dataset_path` is resolved relative to the JSON file's directory.
# The dataset is then selected by its `dataset_type` key: --dataset my_qa.
#
# For a dataset that needs real code (a bespoke row -> messages transform), write a DatasetLoader
# subclass decorated with @register_dataset and load it with --external_plugins instead; see
# ../model_template for the analogous model/template plugin path.
# MEASURED: peak VRAM ~3 GiB/card (Qwen3.5-0.8B, 4-step smoke, 1 card(s), 2026-11-24)
CUDA_VISIBLE_DEVICES=0 \
swift sft \
    --model Qwen/Qwen3.5-4B \
    --attn_impl flash_attention_2 \
    --custom_dataset_info examples/v5/train/custom/dataset/dataset_info.json \
    --dataset my_qa \
    --num_train_epochs 5 \
    --gradient_accumulation_steps 2 \
    --warmup_ratio 0.05 \
    --max_length 1024 \
    --logging_steps 2 \
    --save_steps 100 \
    --save_total_limit 2 \
    --split_dataset_ratio 0.1 \
    --output_dir output
