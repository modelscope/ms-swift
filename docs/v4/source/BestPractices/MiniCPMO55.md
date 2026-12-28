# MiniCPM-o 5.5 多模态 LoRA

在 v4 训练分支根目录运行。仅为此模型安装 `o55_toolkit`，它负责展开媒体、构造标签和重载评测。加载 `openbmb/MiniCPM-o-5_5` 会执行快照中的 Python 代码，请先审核。准备独立的 Python 3.12 环境、对应 GPU 的 PyTorch 2.10.0、torchvision 0.25.0、torchaudio 2.10.0，以及带 libx264 和 AAC 的 FFmpeg 和 ffprobe。参考设备为 H100 80 GB。将 `MODEL` 改为本地模型目录。当前分支已经包含适配，下面只使用导出的依赖表。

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

## 中文使用说明

在已适配的仓库根目录执行，使用经过审核的本地完整模型。安装 o55_toolkit 后无需另装 O5 SDK。保留原始模型目录，兼容目录会链接其中的权重。每行按出现顺序提供本地文件，图片用 `<image>`，录音用 `<audio>`，纯画面用 `<video>`，音视频用 `<video_audio>`。两种视频标记分行使用。八条合成样本各占一步，每卡一条，关闭 packing，仅监督助手正文和结束符。默认更新语言模型全注意力 Q/V LoRA。

以下可选示例导出双工记录再训练。每个 `agent_item` 已包含准确的标签。工具返回仅用作上下文，不执行真实工具或播放语音。

```python
import os
import o55_toolkit as o55

data = o55.export_cases("duplex")
print(o55.validate_manifest(data["manifest"]))
o55.train("swift", model=os.environ["MODEL"], manifest=data["manifest"], output="duplex-out")
```
