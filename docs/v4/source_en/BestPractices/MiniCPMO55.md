# MiniCPM-o 5.5 multimodal LoRA

Use the v4 training CLI with an audited local snapshot of `openbmb/MiniCPM-o-5_5`. This example runs remote model code. The optional `o55_toolkit` wheel handles media expansion, labels and adapter evaluation. Only this model needs the companion package.

Start at the repository root in a new Python 3.12 environment with the appropriate PyTorch 2.10.0, torchvision 0.25.0 and torchaudio 2.10.0 builds. Install FFmpeg and ffprobe with libx264 and AAC support. The reference GPU is an H100 80 GB. Set `MODEL` to your local model directory. The checked-out branch already contains the integration. Only the requirements from `export_framework` are used below.

```bash
set -e
REPO="$PWD"
MODEL=/absolute/path/to/MiniCPM-o-5_5
mkdir -p work/temp work/cache
export TMPDIR="$PWD/work/temp" TMP="$PWD/work/temp" TEMP="$PWD/work/temp" XDG_CACHE_HOME="$PWD/work/cache"
python -m pip install 'o55_toolkit==0.2.0'
python -c 'import o55_toolkit as o; o.export_framework("swift", "work/requirements")'
python -m pip install -r work/requirements/swift.txt -e .
python -m pip check
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO O55_SPARSE_LOGITS=1
export O55_AUDIO=frozen O55_TTS=0 O55_REFERENCE_GDN=1 PYTORCH_ALLOC_CONF=expandable_segments:True
MODEL=$(python -c 'import sys, o55_toolkit as o; print(o.prepare_model_dir(*sys.argv[1:]))' "$MODEL" "$PWD/work/model-view")
export MODEL
python -c 'import o55_toolkit as o; o.make_examples("work/demo", count=12, evaluation=True)'
cd work/demo
python -c 'import os, o55_toolkit as o; print(o.validate_data(os.environ["MODEL"], "mixed.jsonl"))'
bash "$REPO/examples/v4/train/multimodal/omni/minicpmo5_5.sh" "$MODEL" mixed.jsonl "$PWD/out" --save_steps 4
python - <<'PY'
import os
import o55_toolkit as o55

o55.predict(os.environ["MODEL"], "evaluation.jsonl", adapters=["out/checkpoint-8"],
            heldout=True, output="predictions.json", max_new_tokens=16)
PY
```

```json
{"messages":[{"role":"user","content":"<video_audio>Is the tone high or low?"},{"role":"assistant","content":"low"}],"images":[],"audios":[],"videos":["media/clip-0.mp4"]}
```

Each row uses ordered local media lists. Use `<image>` for images, `<audio>` for recordings, `<video>` for frames alone and `<video_audio>` for frames with sound. Use separate rows for the two video markers. Only assistant text and EOS receive labels. This example trains language attention Q/V adapters on eight synthetic rows. Use one example per device with packing disabled. Keep the original model directory in place because the compatibility view links to it.

For offline duplex training, run the following from the same environment. The exported manifest references local tensor records with their own labels. Tool responses are context. This test does not execute tools or synthesize speech.

```python
import os
import o55_toolkit as o55

data = o55.export_cases("duplex")
print(o55.validate_manifest(data["manifest"]))
o55.train("swift", model=os.environ["MODEL"], manifest=data["manifest"], output="duplex-out")
```
