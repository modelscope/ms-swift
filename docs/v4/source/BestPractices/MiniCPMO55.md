# MiniCPM-o 5.5 多模态 LoRA 微调

本例用 ms-swift v4 在单卡上微调 [MiniCPM-o 5.5](https://huggingface.co/openbmb/MiniCPM-o-5_5)。先生成 8 条包含图片、音频或视频的训练样本，训练 8 步，再对比加载 LoRA 前后的文本回答。

> **模型兼容性**　`o55_toolkit==0.2.1` 还不支持公开版本 [`b2edea7`](https://huggingface.co/openbmb/MiniCPM-o-5_5/tree/b2edea784972888c43d42ce5c76d97ea5814d4b9)。如果第 2 步提示 `unrecognized model source`，请暂停并等待兼容版本。请勿修改模型文件或跳过源码检查。

## 准备环境

- 准备 Linux、独立的 Python 3.12 环境和一张支持 BF16 的 GPU。参考配置使用 H100 80 GB。
- 安装与 CUDA 匹配的 PyTorch 2.10.0、torchvision 0.25.0 和 torchaudio 2.10.0。生成样本还需要带 libx264 和 AAC 编码器的 FFmpeg，以及 ffprobe。
- 下载完整模型，包括权重、配置、分词器和 Python 文件。加载模型会执行其中的 Python 代码，请先检查这些文件。

## 1. 安装依赖

从仓库根目录开始，在同一个 Bash 终端依次执行命令。把 `MODEL_DIR` 改为本地模型目录的绝对路径。下面安装的 [o55_toolkit 0.2.1](https://pypi.org/project/o55-toolkit/0.2.1/) 负责处理媒体文件、生成训练标签，并提供本例的依赖清单。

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

本例使用 Transformers 5.24.0 和 datasets 4.8.4。为复现实验，请使用未安装 flash-linear-attention 的独立环境。每个进程都会把 JSONL 清单读入内存，训练时再按需解码媒体。文件路径相对于清单所在目录。请保持 `--lazy_tokenize true`，关闭 packing 和 `--use_logits_to_keep`。

## 2. 准备模型和数据

`prepare_model_dir` 返回训练时使用的模型路径。请保留原始模型目录，因为这个函数可能会在 `$RUN/model-view` 中创建指向原始权重的链接。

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

在 `$RUN/demo` 下运行校验命令。预期输出为 **8**，即训练文件 `mixed.jsonl` 中的对话数。`count=12` 控制另一个文件 `colors.jsonl` 中的颜色识别样本数。

```bash
python -c 'import os, o55_toolkit as o; print(o.validate_data(os.environ["MODEL"], "mixed.jsonl")["rows"])'
```

## 3. 训练 LoRA

继续在 `$RUN/demo` 下训练。示例训练一轮，每步处理一条对话，关闭样本拼接（packing），在第 4 步和第 8 步保存检查点。只有助手回答及其结束符参与损失计算。本例只更新语言模型注意力层中查询（Q）和值（V）投影的 LoRA 参数。

```bash
bash "$REPO/examples/v4/train/multimodal/omni/minicpmo5_5.sh" "${MODEL:?Run step 2 first}" mixed.jsonl "$PWD/out" --save_steps 4
```

请保留默认的 PEFT 后端与非思考前缀。加载适配器需要 PEFT 格式的权重，训练标签也依赖固定前缀。普通对话可在开头加一条 `system` 消息，也可在命令末尾加 `--system "请简短回答"`，只对没有系统消息的样本生效。

如需在训练时评估损失，在训练命令末尾任选一组参数。

- `--split_dataset_ratio 0.25 --per_device_eval_batch_size 1 --eval_strategy steps --eval_steps 2` 从 8 条样本中留出 2 条验证。训练一轮共 6 步，最后的检查点为 `out/checkpoint-6`。
- `--val_dataset /absolute/path/to/val.jsonl --per_device_eval_batch_size 1 --eval_strategy steps --eval_steps 2` 使用独立的普通对话验证集。媒体路径分别相对于各自的 JSONL 所在目录，训练仍使用全部 8 条样本。

## 4. 对比微调前后的回答

用 `evaluation.jsonl` 中另外 24 条对话，对比原模型和加载 `out/` 内最后一个检查点（默认是 `out/checkpoint-8`）后的回答。`heldout=True` 会把每条对话的最后一轮助手回答单独保留为参考答案，生成时模型看不到它。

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

终端会显示第一条样本的原模型回答（`base`）和微调后回答（`adapter_0`）。全部结果保存在 `$RUN/demo/predictions.json`。合成样本用于检查训练和加载流程，实际效果需要用自己的独立数据评估。

## 换成自己的数据

回到仓库根目录，从第 1 步开始创建新的运行目录。第 2 步进入 `$RUN/demo` 后，先替换 `mixed.jsonl`，再运行校验命令。每行写一段对话，`user` 和 `assistant` 交替出现，以助手回答结束。下面的样本要求模型听视频中的声音，判断音调高低。

```json
{"messages":[{"role":"user","content":"<video_audio>Is the tone high or low?"},{"role":"assistant","content":"low"}],"images":[],"audios":[],"videos":["media/clip-0.mp4"]}
```

| 标记 | 字段 | 输入内容 |
| --- | --- | --- |
| `<image>` | `images` | 图片 |
| `<audio>` | `audios` | 录音 |
| `<video>` | `videos` | 仅视频画面 |
| `<video_audio>` | `videos` | 视频画面和声音 |

- 媒体标记只放在用户消息中。同类文件按标记出现的顺序填写，路径相对于 JSONL 所在目录。同一行不能混用 `<video>` 和 `<video_audio>`。
- 请先把长视频切成短片，每段录音为 0.09 至 30 秒。每轮助手回答都参与训练，消息中请省略 `loss` 和 `loss_scale`。媒体处理参数固定，请勿在样本中添加 `chat_template_kwargs`。
- 图片、音频和视频转换成模型输入后，每条对话的总长度不能超过 8192 个 token。保持每卡一条样本，关闭样本拼接。
- 第 4 步改用实际保存的检查点，并把 `evaluation.jsonl` 换成带参考答案的独立对话。

## 离线双工训练（可选）

双工记录的标签已经对齐，请勿设置 `--system` 或在记录中添加系统指令。如果希望模型学习何时听、何时说，完成第 2 步后可在 `$RUN/demo` 下单独运行以下命令。示例导出 12 条带标注的对话，训练结果保存在 `duplex-out/`。工具返回值仅用作上下文，训练时不会调用真实工具或合成语音。

```bash
python - <<'PY'
import os
import o55_toolkit as o55

data = o55.export_cases("duplex")
print(o55.validate_manifest(data["manifest"]))
o55.train("swift", model=os.environ["MODEL"], manifest=data["manifest"], output="duplex-out")
PY
```
