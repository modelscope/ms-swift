# MiniCPM-o 5.5 multimodal LoRA

Fine-tune [MiniCPM-o 5.5](https://huggingface.co/openbmb/MiniCPM-o-5_5) with ms-swift v4 on one GPU. Train for eight steps on synthetic image, audio and video conversations, then compare text answers with and without the LoRA adapter.

> **Model compatibility** — `o55_toolkit==0.2.1` cannot prepare the public revision [`b2edea7`](https://huggingface.co/openbmb/MiniCPM-o-5_5/tree/b2edea784972888c43d42ce5c76d97ea5814d4b9). If step 2 reports `unrecognized model source`, stop and wait for a compatible release. Keep the original model files and the source check intact.

## Before you start

- Use Linux, a fresh Python 3.12 environment and one GPU with BF16 support. The reference setup uses an H100 80 GB.
- Install CUDA-compatible builds of PyTorch 2.10.0, torchvision 0.25.0 and torchaudio 2.10.0. Generating the examples requires FFmpeg with libx264 and AAC encoders, plus ffprobe.
- Download the complete model, including its weights, configuration, tokenizer and Python files. Review the Python files first because loading the model runs this code.

## 1. Install dependencies

Start at the repository root and use the same Bash session throughout. Set `MODEL_DIR` to the absolute path of the downloaded model. [o55_toolkit 0.2.1](https://pypi.org/project/o55-toolkit/0.2.1/) processes media, builds training labels and supplies the dependency list for this example.

```bash
REPO="$PWD"
MODEL_DIR="/absolute/path/to/MiniCPM-o-5_5"
mkdir -p work
RUN=$(mktemp -d "$REPO/work/minicpmo55.XXXXXXXX")
echo "Run directory: $RUN"
python -m pip install 'o55_toolkit==0.2.1'
python -c 'import sys, o55_toolkit as o; o.export_framework("swift", sys.argv[1])' "$RUN/requirements"
python -m pip install -r "$RUN/requirements/swift.txt" -e .
python -m pip check
```

This recipe uses Transformers 5.24.0 and datasets 4.8.4. For reproducibility, use a clean environment without flash-linear-attention. Each process loads the JSONL manifest into memory and decodes media on demand. Paths are relative to the manifest. Keep `--lazy_tokenize true` and disable packing and `--use_logits_to_keep`.

## 2. Prepare the model and data

`prepare_model_dir` returns the path to use for training. Keep the original directory in place because the function may create `$RUN/model-view` with links to the downloaded weights.

```bash
export USE_SWIFT_V5=0 CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO
export O55_SPARSE_LOGITS=1 O55_AUDIO=frozen O55_TTS=0 O55_REFERENCE_GDN=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
unset MODEL
MODEL=$(python -c 'import sys, o55_toolkit as o; print(o.prepare_model_dir(*sys.argv[1:]))' "$MODEL_DIR" "$RUN/model-view") &&
    export MODEL &&
    python -c 'import sys, o55_toolkit as o; o.make_examples(sys.argv[1], count=12, evaluation=True)' "$RUN/demo" &&
    cd "$RUN/demo"
```

Run this check from `$RUN/demo`. It should print **8**, the number of conversations in `mixed.jsonl`. The `count=12` argument controls a separate set of color examples in `colors.jsonl`.

```bash
python -c 'import os, o55_toolkit as o; print(o.validate_data(os.environ["MODEL"], "mixed.jsonl")["rows"])'
```

## 3. Train the LoRA adapter

Stay in `$RUN/demo`. The example trains for one epoch with one conversation per step and packing disabled. It saves checkpoints at steps 4 and 8. Only assistant replies and their end tokens contribute to the loss. LoRA updates the query and value projections in the language model’s attention layers.

```bash
bash "$REPO/examples/v4/train/multimodal/omni/minicpmo5_5.sh" "${MODEL:?Run step 2 first}" mixed.jsonl "$PWD/out" --save_steps 4
```

Keep the default PEFT backend and non-thinking prefix. The adapter loader expects PEFT weights, and the training labels depend on the fixed prefix. An ordinary conversation can begin with a `system` message. Add `--system "Answer briefly"` to supply a default for rows without one.

For optional validation loss, append **one** of these options to the training command.

- `--split_dataset_ratio 0.25 --per_device_eval_batch_size 1 --eval_strategy steps --eval_steps 2` reserves two of the eight conversations. One epoch takes six steps and ends at `out/checkpoint-6`.
- `--val_dataset /absolute/path/to/val.jsonl --per_device_eval_batch_size 1 --eval_strategy steps --eval_steps 2` uses separate ordinary conversations. Each JSONL file resolves relative media paths from its own directory. All eight training examples are retained.

## 4. Compare answers

Use the 24 separate conversations in `evaluation.jsonl` to compare the base model with the last checkpoint in `out/` (by default, `out/checkpoint-8`). With `heldout=True`, the last assistant reply in each conversation is kept as a reference and hidden from the model.

```bash
python - <<'PY'
import os
import o55_toolkit as o55
from transformers.trainer_utils import get_last_checkpoint

checkpoint = get_last_checkpoint("out")
if checkpoint is None:
    raise FileNotFoundError("No checkpoint in out/. Complete step 3 first.")
result = o55.predict(
    os.environ["MODEL"], "evaluation.jsonl", adapters=[checkpoint],
    heldout=True, output="predictions.json", max_new_tokens=16,
)
for name in ("base", "adapter_0"):
    print(name, result[name]["predictions"][0])
PY
```

The command prints the first result for `base` and `adapter_0` and saves all answers to `$RUN/demo/predictions.json`. These synthetic examples check training and adapter loading. Use independent data to assess performance on your task.

## Use your own data

Start again at step 1 from the repository root to create a fresh run directory. In step 2, replace `$RUN/demo/mixed.jsonl` before validation. Write one conversation per line, alternating `user` and `assistant` turns and ending with an answer. This example uses the sound in a video.

```json
{"messages":[{"role":"user","content":"<video_audio>Is the tone high or low?"},{"role":"assistant","content":"low"}],"images":[],"audios":[],"videos":["media/clip-0.mp4"]}
```

| Marker | Field | Input |
| --- | --- | --- |
| `<image>` | `images` | Image |
| `<audio>` | `audios` | Audio recording |
| `<video>` | `videos` | Video frames only |
| `<video_audio>` | `videos` | Video frames and audio |

- Put markers in user messages only. For each media type, list local files in marker order. Relative paths start at the JSONL directory. Do not mix `<video>` and `<video_audio>` in the same row.
- Use short video clips and 0.09–30 seconds per recording. All assistant turns are supervised. Omit per-message `loss` and `loss_scale`. Media settings are fixed, so omit `chat_template_kwargs` from the row.
- Keep each conversation within 8,192 tokens after media expansion. Keep the batch size at one per GPU and packing disabled.
- In step 4, use the checkpoint you actually saved and replace `evaluation.jsonl` with separate conversations that include reference answers.

## Optional offline duplex training

Omit `--system` and any per-row `system` override because the labels are already aligned. After step 2, you can train the model to decide when to listen or speak. Run the following from `$RUN/demo` to export 12 labeled conversations and train a separate adapter in `duplex-out/`. Tool results provide context only. Training does not call tools or synthesize speech.

```bash
python - <<'PY'
import os
import o55_toolkit as o55

data = o55.export_cases("duplex")
print(o55.validate_manifest(data["manifest"]))
o55.train("swift", model=os.environ["MODEL"], manifest=data["manifest"], output="duplex-out")
PY
```
