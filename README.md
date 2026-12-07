# SWIFT (Scalable lightWeight Infrastructure for Fine-Tuning)

<p align="center">
    <br>
    <img src="asset/banner.png"/>
    <br>
<p>

<p align="center">
<a href="https://modelscope.cn/home">ModelScope Community Website</a>
<br>
        <a href="README_CN.md">中文</a> &nbsp ｜ &nbsp English &nbsp
</p>

<p align="center">
<img src="https://img.shields.io/badge/python-3.12-5be.svg">
<img src="https://img.shields.io/badge/pytorch-%E2%89%A52.0-orange.svg">
<a href="https://github.com/modelscope/modelscope/"><img src="https://img.shields.io/badge/modelscope-%E2%89%A51.23-5D91D4.svg"></a>
<a href="https://pypi.org/project/ms-swift/"><img src="https://badge.fury.io/py/ms-swift.svg"></a>
<a href="https://github.com/modelscope/ms-swift/blob/main/LICENSE"><img src="https://img.shields.io/github/license/modelscope/ms-swift"></a>
<a href="https://pepy.tech/project/ms-swift"><img src="https://pepy.tech/badge/ms-swift"></a>
<a href="https://github.com/modelscope/ms-swift/pulls"><img src="https://img.shields.io/badge/PR-welcome-55EB99.svg"></a>
</p>

<p align="center">
<a href="https://trendshift.io/repositories/11937" target="_blank"><img src="https://trendshift.io/api/badge/repositories/11937" alt="modelscope/ms-swift | Trendshift" style="width: 250px; height: 55px;" width="250" height="55"/></a>
</p>

<p align="center">
        <a href="https://arxiv.org/abs/2408.05517">Paper</a> &nbsp ｜ &nbsp <a href="https://modelscope.github.io/twinkle-web/en/">Swift 5 Documentation</a> &nbsp ｜ &nbsp <a href="https://swift.readthedocs.io/en/latest/">Swift 4 Documentation</a> &nbsp
</p>

<p align="center">
        Features &nbsp • &nbsp <a href="#-quick-start">Quick Start</a> &nbsp • &nbsp <a href="#-swift-5-and-swift-4">Swift 5 / Swift 4 switch</a> &nbsp • &nbsp <a href="#-usage">Usage</a> &nbsp • &nbsp <a href="#-news">News</a>
</p>

## 📖 Table of Contents
- [Groups](#-groups)
- [Introduction](#-introduction)
- [Swift 5 and Swift 4](#-swift-5-and-swift-4)
- [News](#-news)
- [Installation](#%EF%B8%8F-installation)
- [Quick Start](#-quick-start)
- [Usage](#-usage)
- [License](#-license)
- [Citation](#-citation)


## ☎ Groups

You can contact us and communicate with us by adding our group:


[Discord Group](https://discord.gg/yeN59wxjwe)              |  WeChat Group
:-------------------------:|:-------------------------:
<img src="asset/discord_qr.jpg" width="200" height="200">  |  <img src="asset/wechat.png" width="200" height="200">


## 📝 Introduction

🍲 **ms-swift** is the ModelScope community's framework for training, inference and deployment of large models and multimodal large models. Swift 5 supports **600+ text-only large models** and **400+ multimodal large models** (Qwen3.5, Qwen3-VL, DeepSeek-V4, InternLM3, GLM4.5, Kimi-K3, Llama4, ...) from pre-training, fine-tuning and human alignment to inference, evaluation, quantization and deployment, on NVIDIA GPUs, AMD GPUs, Ascend NPUs, MetaX GPUs, Moore Threads GPUs, Apple MPS and CPU.

Swift 5 is rebuilt around one design principle: **write single-machine code, train at any scale**. The generic capabilities (model, data, sampling, distributed execution, server / client) live in the [twinkle](https://github.com/modelscope/twinkle) component library that is installed together with ms-swift; SWIFT itself provides model and data adaptation, configuration and the algorithm recipes. Ray manages parallel execution behind the same command, so the step from a single GPU to a cluster is one flag.

**What Swift 5 brings**

- 🍎 **Models and datasets**: 600+ text-only and 400+ multimodal models with Day-0 support for new releases, 150+ built-in datasets for pre-training, fine-tuning, alignment, multimodal and Agentic tasks, plus custom datasets in a few standard formats.
- 🚀 **One CLI for every backend**: `swift pt / sft / rl / infer / deploy / eval / export / merge` with `--backend hf|megatron|unsloth` and `--mode local|ray|remote`. Megatron (TP / PP / CP / EP / VPP) and unsloth are backends of the same command instead of separate entry points.
- 🧩 **Code API for vibe coding**: the Python API in `swift.dev` exposes the same configs and components as the CLI (`ModelConfig`, `TrainConfig`, `RolloutConfig`, ...). CLI and code compose freely.
- 🎯 **Online RL and distillation**: GRPO and its variants (DAPO / GSPO / CISPO / CHORD / DRO / ...), PPO, RFT, GKD, OPSD, MOPD, multi-turn tool calling, sandboxes (AgentENV / OpenEnv / local workspace) and external agent harnesses through plugins; asynchronous sampling, delta weight sync and adaptive sampler scaling for throughput.
- 🍊 **Alignment and task heads**: DPO / ORPO / SimPO / KTO / CPO / RM preference learning, Embedding, Reranker, generative Reranker, sequence classification and decision scoring.
- 📡 **Remote training with the same command**: `--mode remote` connects to a [twinkle-server](https://github.com/modelscope/twinkle) that holds the model, sampler and storage; the driver stays on your laptop. ModelScope and Tinker host it as a service, so 100B+ models can be fine-tuned from a notebook.
- 🖥️ **TrainBench**: the new WebUI for training tasks, AutoResearch (model-driven tuning experiments) and drag-and-drop workflow orchestration.
- ⚡ **Full pipeline**: vLLM / SGLang / transformers sampling, OpenAI-compatible deployment with auto-scaling, EvalScope / OpenCompass evaluation, GPTQ / AWQ / FP8 / BNB quantization export, and one-command push to ModelScope or Hugging Face.

## 🔄 Swift 5 and Swift 4

`ms-swift>=5.0.0` ships **both command lines** in one package. The `USE_SWIFT_V5` environment variable selects the one `swift <command>` runs:

| `USE_SWIFT_V5` | Command line | Documentation |
| --- | --- | --- |
| `1` (default) | **Swift 5**: `swift pt / sft / rl / infer / deploy / eval / export / merge`, `--backend hf\|megatron\|unsloth`, `--mode local\|ray\|remote` | [Swift 5 Documentation](https://modelscope.github.io/twinkle-web/en/) |
| `0` | **Swift 4**: the unchanged 4.x CLI, e.g. `swift rlhf --rlhf_type dpo`, `swift sample`, `swift app`, `megatron sft`, `--infer_backend vllm` | [Swift 4 Documentation](https://swift.readthedocs.io/en/latest/) |

```shell
# Swift 4 for a single command
USE_SWIFT_V5=0 swift rlhf --rlhf_type dpo --model Qwen/Qwen3-4B-Instruct-2507 --dataset <dataset> ...

# or for the whole shell session
export USE_SWIFT_V5=0
```

Any other value raises an error, so a misspelled switch never silently picks a CLI. Existing 4.x scripts keep running unchanged with `USE_SWIFT_V5=0`; new scripts should use the Swift 5 CLI. The [migration guide](https://modelscope.github.io/twinkle-web/en/docs/5.0.0.dev/get-started/migration/) lists every renamed or removed argument (for example `megatron sft` becomes `swift sft --backend megatron`, and `--infer_backend vllm` becomes `--sampler vllm`).

## 🎉 News
- 🔥 2026.12.01: **ms-swift 5.0** is released: one CLI for the transformers / Megatron / unsloth backends and the local / Ray / remote modes, the `swift.dev` code API, Agentic RL with sandboxes and external harnesses, remote training on twinkle-server (ModelScope and Tinker hosted), and the new TrainBench WebUI. For release notes, please refer to [here](https://github.com/modelscope/ms-swift/releases/tag/v5.0.0). Existing 4.x scripts keep running with `USE_SWIFT_V5=0`; see [Swift 5 and Swift 4](#-swift-5-and-swift-4).

- 🔥 2026.12.04: Day-0 Support for [Qwen4-35B-A3B](https://modelscope.cn/models/Qwen/Qwen4-35B-A3B).  Refer to the [SFT examples](examples/v4/models/qwen4_moe).

- 🔥 2026.11.18: Support training for [Hy4-flash](https://modelscope.cn/models/Tencent-Hunyuan/Hy4-flash) through the official ms-swift plugin released by the Tencent Hunyuan team. Thanks to the Hunyuan team for the Day-0 support. Refer to the [SFT examples](examples/models/hy4_flash).
- 🔥 2026.10.29: Day-0 Support for [NVIDIA-Nemotron-3.5-Transcribe](https://modelscope.cn/models/nv-community/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B), Refer to the [SFT examples](examples/models/nemotron_transcribe).
- 🔥 2026.10.22: Support [EntroPack](https://github.com/modelscope/entropack) flexible bitrate model quantization, enabling fine-grained control of the model's bitrate based on the VRAM budget, with support for Transformers inference and LoRA training. See the [best practices](docs/v4/source_en/BestPractices/Flexble-Quantization-With-Entropack.md) and the [QLoRA example](examples/train/qlora/entropack.sh).
- 🔥 2026.10.19: Support for [EmbeddingGemma-2](https://www.modelscope.cn/models/google/embeddinggemma-2) (740M, multimodal embedding model, unifying text/image/video/audio in a single 768d vector space). Inference and training verified with infonce loss fine-tuning.
- 🔥 2026.10.15: Day-0 Support for [NVIDIA-Nemotron-3.5-Super-VL-120B-A12B](https://www.modelscope.cn/models/nv-community/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16), Refer to the [SFT examples](examples/models/nemotron_super_vl).
- 🔥 2026.10.13: Support for training and inference of decision models (typed-decision System-1 scoring models) via `--task_type decision`, which performs a single forward pass and outputs calibrated probabilities over each question's option set.
- 🔥 2026.10.01: Support for [Xing4.0-29B-A4B](https://www.modelscope.cn/models/XingChen-AGI/Xing4.0-29B-A4B): transformers-backend training and inference, with LoRA & full-parameter SFT on single/multi-GPU (DDP & DeepSpeed ZeRO-3) and grouped_mm expert acceleration (~3.7x). Refer to the [examples](examples/models/xing4_0).
- 🔥 2026.09.21: Support for [DeepSeek-V4.1-Flash](https://www.modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash): Megatron-SWIFT full-parameter training (SFT and GRPO) plus vLLM inference. Refer to the [examples](examples/models/deepseek_v41).
- 🔥 2026.09.01: Support inference and training for the Tencent Hunyuan multimodal embedding model [WeMM-Embedding](https://www.modelscope.cn/models/Tencent-Hunyuan/WeMM-Embedding-2B) (2B/4B/9B), supporting image-text mixed input for vector representation. Refer to [embedding example](examples/train/embedding).
- 🔥 2026.08.26: Day-0 Support for [Qwen3.8-Flash-Next](https://www.modelscope.cn/models/Qwen/Qwen3.8-Flash-Next), refer to [sft example](examples/models/qwen4_exp/megatron_sft.sh) for training.
- 🎁 2026.08.21: Support inference and training for the OpenMOSS multimodal model [MOSS-VL-Instruct-0708](https://modelscope.cn/models/openmoss/MOSS-VL-Instruct-0708), with LoRA and full-parameter fine-tuning, covering single/multi-image, single/multi-video and mixed-media scenarios.
- 🎁 2026.08.11: Support inference and training for the multimodal model [Muse-Glimmer-30B](https://modelscope.cn/models/meta-models/Muse-Glimmer-30B), with Megatron-SWIFT support as well.
- 🎁 2026.07.22: Support inference for the moonshotai multimodal model [Kimi-K3](https://modelscope.cn/models/moonshotai/Kimi-K3), including the XTML chat template, thinking channel (`reasoning_effort`) and tool calling (`--agent_template kimi_k3`).
- 🎁 2026.06.10: Megatron-Ray now supports GRPO and GKD training. See [docs](./docs/v4/source_en/Instruction/Ray.md) and [examples](examples/ray).
- 🎁 2026.03.03: **ms-swift v4.0** major version is officially released. For release notes, please refer to [here](https://github.com/modelscope/ms-swift/releases/tag/v4.0.0). You can provide your suggestions to us in [this issue](https://github.com/modelscope/ms-swift/issues/7250). Thank you for your support.


<details><summary>More</summary>
- 🎁 2025.11.14: Megatron GRPO is now available!  Check out the [docs](./docs/v4/source_en/Megatron-SWIFT/GRPO.md) and [examples](examples/megatron/grpo).
- 🎁 2025.11.04: Support for [Mcore-Bridge](docs/v4/source_en/Megatron-SWIFT/Mcore-Bridge.md), making Megatron training as simple and easy to use as transformers.
- 🎁 2025.10.28: Ray [here](docs/v4/source_en/Instruction/Ray.md).
- 🎁 2025.09.07: Added support for CHORD training algorithm. See the [documentation](./docs/v4/source_en/Instruction/GRPO/AdvancedResearch/CHORD.md).
- 🎁 2025.09.06: Ulysses can now be used with ring-attention, allowing sequences to be sharded into any number of chunks (no longer limited by the number of heads). The argument remains `--sequence_parallel_size N`.
- 🎁 2025.09.02: Megatron-SWIFT now supports multimodal model training. Documentation can be found [here](./docs/v4/source_en/Megatron-SWIFT/Multimodal-Model.md).
- 🎁 2025.08.12: Support [Dynamic Fine-Tuning](https://arxiv.org/abs/2508.05629)(DFT) in SFT training, use parameter `--enable_dft_loss true`. Training scripts can be found [here](https://github.com/modelscope/ms-swift/blob/main/examples/train/full/dft.sh).
- 🎁 2025.07.09: Megatron-SWIFT supports LoRA training. Compared to ms-swift, it achieves significant speedup on MoE models. Training scripts can be found [here](https://github.com/modelscope/ms-swift/blob/main/examples/megatron/lora).
- 🎁 2025.06.23: Fine-tuning of reranker models is supported. Training scripts can be found here: [Reranker](https://github.com/modelscope/ms-swift/blob/main/examples/train/reranker/train_reranker.sh).
- 🎁 2025.06.15: Support for GKD training on both pure text large models and multimodal models. Training scripts can be found here: [Pure Text](https://github.com/modelscope/ms-swift/blob/main/examples/train/rlhf/gkd), [Multimodal](https://github.com/modelscope/ms-swift/blob/main/examples/train/multimodal/rlhf/gkd).
- 🎁 2025.06.11: Support for using Megatron parallelism techniques for RLHF training. The training script can be found [here](https://github.com/modelscope/ms-swift/tree/main/examples/megatron/rlhf).
- 🎁 2025.05.29: Support sequence parallel in pretrain, sft, dpo and grpo, check script [here](https://github.com/modelscope/ms-swift/tree/main/examples/train/sequence_parallel).
- 🎁 2025.05.11: GRPO now supports custom processing logic for reward models. See the GenRM example [here](./docs/v4/source_en/Instruction/GRPO/DeveloperGuide/reward_model.md).
- 🎁 2025.04.15: The ms-swift paper has been accepted by AAAI 2025. You can find the paper at [this link](https://ojs.aaai.org/index.php/AAAI/article/view/35383).
- 🎁 2025.03.23: Multi-round GRPO is now supported for training multi-turn dialogue scenarios (e.g., agent tool calling). Please refer to the [doc](./docs/v4/source_en/Instruction/GRPO/DeveloperGuide/multi_turn.md).
- 🎁 2025.03.16: Support for Megatron's parallel training techniques is now available. Please see the [Megatron-SWIFT training documentation](https://swift.readthedocs.io/en/latest/Megatron-SWIFT/Quick-start.html).
- 🎁 2025.03.15: Fine-tuning of embedding models for both pure text and multimodal models is supported. Please check the [training script](examples/train/embedding).
- 🎁 2025.03.05: The hybrid mode for GRPO is supported, with a script for training a 72B model on 4 GPUs (4*80G) available [here](examples/train/grpo/internal/vllm_72b_4gpu.sh). Tensor parallelism with vllm is also supported, with the training script available [here](examples/train/grpo/internal).
- 🎁 2025.02.21: The GRPO algorithm now supports LMDeploy, with the training script available [here](examples/train/grpo/internal/full_lmdeploy.sh). Additionally, the performance of the GRPO algorithm has been tested, achieving a training speed increase of up to 300% using various tricks. Please check the WanDB table [here](https://wandb.ai/tastelikefeet/grpo_perf_test?nw=nwuseryuzezyz).
- 🎁 2025.02.21: The `swift sample` command is now supported. The reinforcement fine-tuning script can be found [here](docs/v4/source_en/Instruction/Reinforced-Fine-tuning.md), and the large model API distillation sampling script is available [here](examples/sampler/distill/distill.sh).
- 🔥 2025.02.12: Support for the GRPO (Group Relative Policy Optimization) training algorithm has been added. Documentation is available [here](docs/v4/source_en/Instruction/GRPO/GetStarted/GRPO.md).
- 🎁 2024.12.04: Major update to **ms-swift 3.0**. Please refer to the [release notes and changes](https://github.com/modelscope/ms-swift/releases/tag/v3.0.0).
- 🎉 2024.08.12: The ms-swift paper has been published on arXiv and can be read [here](https://arxiv.org/abs/2408.05517).
- 🔥 2024.08.05: Support for using [evalscope](https://github.com/modelscope/evalscope/) as a backend for evaluating large models and multimodal models.
- 🔥 2024.07.29: Support for using [vllm](https://github.com/vllm-project/vllm) and [lmdeploy](https://github.com/InternLM/lmdeploy) to accelerate inference for large models and multimodal models. When performing infer/deploy/eval, you can specify `--infer_backend vllm/lmdeploy`.
- 🔥 2024.07.24: Support for human preference alignment training for multimodal large models, including DPO/ORPO/SimPO/CPO/KTO/RM/PPO.
- 🔥 2024.02.01: Support for Agent training! The training algorithm is derived from [this paper](https://arxiv.org/pdf/2309.00986.pdf).
</details>

## 🛠️ Installation

To install with pip (installs ms-swift together with the twinkle component library):
```shell
pip install 'ms-swift>=5.0.0'

# Optional extras
pip install 'ms-swift[megatron]'  # Megatron backend (mcore-bridge, megatron-core); needs a matching CUDA, so it is not in the base install
pip install 'ms-swift[eval]'      # Evaluation (evalscope, OpenCompass / VLMEval backends)

# Using uv
pip install uv
uv pip install 'ms-swift>=5.0.0' --torch-backend=auto

# Remote training: the server that holds the GPUs, and the client that drives it from anywhere
pip install twinkle-server ms-swift   # on the GPU machine
pip install twinkle-client            # on the laptop (add ms-swift to use `--mode remote` from the CLI)
```

Docker (the `swift5.0.0` image ships SWIFT, twinkle-server and twinkle-client; see the [image list](https://modelscope.cn/docs/intro/image) for other platforms):
```shell
IMAGE=modelscope-registry.cn-hangzhou.cr.aliyuncs.com/modelscope-repo/modelscope:ubuntu22.04-cuda13.0.3-py312-torch2.14.0-vllm0.33.0-modelscope1.40.3-swift5.0.0
docker run --gpus all --ipc=host -it --rm \
    -v $HOME/.cache:/root/.cache \
    $IMAGE
```

To install from source:
```shell
# pip install git+https://github.com/modelscope/ms-swift.git

git clone https://github.com/modelscope/ms-swift.git
cd ms-swift
# The main branch is for swift 5.x. To install swift 4.x, please run the following command:
# git checkout release/4.6
pip install -e .

# Using uv
uv pip install -e . --torch-backend=auto
```

Running Environment:

|              | Range        | Reference (swift5.0.0 image) | Notes                                     |
|--------------|--------------|---------------------|-------------------------------------------|
| python       | >=3.10        | 3.12                |                                           |
| cuda         |              | cuda13.0    | No need to install if using CPU, NPU, MPS |
| torch        | >=2.0        | 2.14.0         |                            |
| transformers | >=4.33       | 5.12.1              |                          |
| modelscope   | >=1.23       | 1.40.3                     |                                           |
| vllm         | >=0.5.1      | 0.33.0       | Sampling / Deployment                      |
| sglang       | >=0.4.6      |          | Sampling / Deployment                      |
| evalscope    | >=1.0       |                     | Evaluation (`[eval]` extra)                                |

For more optional dependencies, you can refer to [here](https://github.com/modelscope/ms-swift/blob/main/requirements/install_all.sh).

Supported hardware: NVIDIA GPU (CUDA), AMD GPU (ROCm), Huawei Ascend NPU, Kunlunxin XPU, MetaX GPU (MACA), Moore Threads GPU (MUSA), Apple MPS and CPU. Platform-specific installation notes are in the [hardware platforms](https://modelscope.github.io/twinkle-web/en/docs/5.0.0.dev/platforms/) chapter.


## 🚀 Quick Start

Swift 5 offers four ways to use it, all sharing the same configs, models, datasets and templates; only the entry point and where the work runs differ:

| Way | Entry point | Use when |
| --- | --- | --- |
| CLI | `swift pt / sft / rl / infer / deploy / eval / export / merge` | Training, inference and deployment with a fixed flow; flags are config fields |
| Python API | config classes and builders in `swift.dev` | Custom training loops, losses and rewards; experiments and vibe coding |
| [TrainBench](#trainbench-webui) | the `trainbench` web workbench | Form-driven tasks, log and curve monitoring, drag-and-drop workflows |
| [Remote training](#remote-training) | `--mode remote` or `twinkle-client` | No local GPU; connect to a twinkle-server or a hosted service |

The minimal runnable examples below follow the CLI, TrainBench, Python order.

### Command Line Interface (Recommended)

Self-cognition fine-tuning of Qwen3.5-4B on a single GPU in a few minutes:

```shell
CUDA_VISIBLE_DEVICES=0 \
swift sft \
    --model Qwen/Qwen3.5-4B \
    --dataset 'swift/self-cognition#600' \
    --model_name swift-robot \
    --model_author swift \
    --gradient_accumulation_steps 8 \
    --learning_rate 1e-4 \
    --max_length 2048 \
    --save_steps 100 \
    --save_total_limit 2 \
    --output_dir output/sft
```

Tips:

- If you want to train with a custom dataset, you can refer to [this guide](https://modelscope.github.io/twinkle-web/en/docs/5.0.0.dev/interfaces/custom-dataset/) to organize your dataset format and specify `--dataset <dataset_path>`.
- The `--model_author` and `--model_name` parameters are only effective when the dataset includes `swift/self-cognition`.
- To train with a different model, simply modify `--model <model_id/model_path>`; `--model_type` and `--template` are inferred from the model ID. The full list is in [Supported models and datasets](https://modelscope.github.io/twinkle-web/en/docs/5.0.0.dev/get-started/models-and-datasets/).
- By default, **ModelScope** is used for downloading models and datasets. If you want to use HuggingFace, simply specify `--use_hf true`.
- More GPUs or more machines: add `--mode ray --nproc_per_node 8`; Megatron: add `--backend megatron --parallel_spec tp2pp2`. The rest of the command is unchanged.
- If GPU memory runs out, lower `--max_length` or turn on `--gradient_checkpointing true`.

Training output is written to an experiment directory under `--output_dir`; the experiment name is printed in the startup log:

```
output/sft/<run_name>/
├── args.json             # every flag of this run; infer and export read the model and template back from it
├── checkpoint-100/       # intermediate checkpoints written by --save_steps
├── checkpoint-final/     # final checkpoint written at the end of training
└── runs/                 # TensorBoard logs (--report_to tensorboard)
```

After training is complete, use the following command to infer with the trained weights. `--adapters` points to the checkpoint folder; its `args.json` records the model, template and quantization settings, so `--model` is not needed again. `--eval_human true` enters the interactive chat:

```shell
CUDA_VISIBLE_DEVICES=0 \
swift infer \
    --adapters output/sft/<run_name>/checkpoint-final \
    --eval_human true \
    --temperature 0 \
    --max_new_tokens 2048

# vLLM acceleration, with the LoRA merged into the base model
CUDA_VISIBLE_DEVICES=0 \
swift infer \
    --adapters output/sft/<run_name>/checkpoint-final \
    --sampler vllm \
    --vllm_max_model_len 8192 \
    --merge_lora true \
    --eval_human true \
    --temperature 0 \
    --max_new_tokens 2048
```

For batch inference over a dataset, replace `--eval_human true` with `--dataset` and write the results to `--result_path`; `--output_format dpo / grpo` produces preference data or RL training data directly.

Finally, use the following command to push the model to ModelScope:

```shell
CUDA_VISIBLE_DEVICES=0 \
swift export \
    --adapters output/sft/<run_name>/checkpoint-final \
    --merge_lora true \
    --push_to_hub true \
    --hub_model_id '<your-model-id>' \
    --hub_token '<your-sdk-token>'
```

### TrainBench (WebUI)

TrainBench is the new WebUI: training tasks, AutoResearch (model-driven tuning experiments) and drag-and-drop workflow orchestration in one workbench. See the [TrainBench quick start](https://modelscope.github.io/twinkle-web/en/docs/5.0.0.dev/webui/quick-start/).

```shell
npm install -g @modelscope/trainbench
trainbench
```

[![AutoResearch flow demo](docs/v5/assets/trainbench-autoresearch-poster.png)](docs/v5/assets/trainbench-autoresearch.mp4)

Supports LLM AutoResearch; training takes about one third of the time of typical vibe-coding tools.

### Using Python

Swift 5 exposes the same configs and components as the CLI through the Python API in `swift.dev`, so a training loop is a short script that reads like a single-machine program and runs on Ray when `mode='ray'`. Below is a multi-teacher online distillation (MOPD) example: GPU 0 trains the student, GPU 1 runs the vLLM sampler, two frozen teachers score the student's rollouts.

```python
# pip install vllm
# CUDA_VISIBLE_DEVICES=0,1 python mopd.py
import math

from swift.dev.builder import build_prompt_dataloader, resolve_rl_dp_size
from swift.dev.config import (
    CheckpointConfig, DatasetConfig, DistributedConfig, ModelConfig, RLConfig, RewardConfig,
    RolloutConfig, TemplateConfig, TrainConfig, TunerConfig)
from swift.dev.recipe.distill.assembly import (
    DISTILL_SIGNALS, build_distill_driver, distill_group_requests, initialize_distill_cluster)
from swift.dev.recipe.distill.signal import teacher_signal
from swift.dev.recipe.batching import optimizer_batch_slices
from swift.dev.recipe.utils import (
    initialize_rl_devices, optimizer_batch_slices, prompt_rows_from_dataset, stream_batch_size)
from swift.dev.utils.scoring import copy_inputs


def main():
    model_config = ModelConfig(model='Qwen/Qwen3.5-4B', attn_impl='flash_attention_2')
    template_config = TemplateConfig(max_length=8192)
    dataset_config = DatasetConfig(dataset=['AI-MO/NuminaMath-TIR#2000'])
    train_config = TrainConfig(
        max_steps=20, per_device_train_batch_size=4, learning_rate=2e-5, gradient_checkpointing=True)
    # nproc_per_node = trainer GPUs; the sampler takes the GPU right after them.
    distributed_config = DistributedConfig(mode='ray', nproc_per_node=1)
    checkpoint_config = CheckpointConfig(output_dir='output/mopd')
    generation_batch_size = 16  # prompts rolled out per batch
    rollout_config = RolloutConfig(
        sampler_mode='disaggregated', vllm_gpu_memory_utilization=0.8,
        generation_batch_size=generation_batch_size)
    # Two frozen teachers score the student's own rollouts; the weights are normalized to sum 1.
    rl_config = RLConfig(
        rl_type='mopd', teacher_model=['Qwen/Qwen3.5-4B', 'Qwen/Qwen3.5-9B'],
        teacher_weights=[0.7, 0.3], lmbda=1.0, num_generations=1, sampling_temperature=1.0,
        max_completion_length=2048)

    # 1. Prompts: the rows the student rolls out on.
    prompt_rows, prompts, prompt_extras = prompt_rows_from_dataset(dataset_config)

    # 2. Devices: the template, the device-group plan and twinkle (Ray) itself.
    template, resource_plan, teacher_meshes = initialize_rl_devices(
        model_config=model_config, template_config=template_config, dataset_config=dataset_config,
        train_config=train_config, distributed_config=distributed_config,
        checkpoint_config=checkpoint_config, rollout_config=rollout_config, rl_config=rl_config,
        reward_config=RewardConfig(), tuner_config=TunerConfig(),
        output_dir=checkpoint_config.output_dir, prompt_rows=prompt_rows,
        group_requests=lambda: distill_group_requests(rl_config))

    # 3. Cluster: the student (LoRA), the vLLM sampler, the frozen teachers, and the worker that
    #    turns each teacher forward into the training signal.
    train_batch_size = train_config.per_device_train_batch_size * resolve_rl_dp_size(distributed_config)
    batch_size = stream_batch_size(
        colocate=False, generation_batch_size=generation_batch_size, num_generations=rl_config.num_generations,
        train_batch_size=train_batch_size,
        gradient_accumulation_steps=train_config.gradient_accumulation_steps)
    cluster = initialize_distill_cluster(
        model_config=model_config, template_config=template_config, template=template,
        train_config=train_config, distributed_config=distributed_config,
        checkpoint_config=checkpoint_config, rollout_config=rollout_config, rl_config=rl_config,
        tuner_config=TunerConfig(), max_steps=train_config.max_steps,
        signal=DISTILL_SIGNALS['mopd'], train_batch_size=train_batch_size, batch_size=batch_size,
        resource_plan=resource_plan, auxiliary_meshes=teacher_meshes)

    # 4. Driver: streams the student's rollouts, `batch_size` rows per batch.
    dataloader = build_prompt_dataloader(
        prompts, prompt_extras, seed=dataset_config.data_seed,
        shuffle=dataset_config.train_dataloader_shuffle, batch_size=generation_batch_size)
    driver = build_distill_driver(
        cluster=cluster, rl_config=rl_config, rollout_config=rollout_config,
        prompt_dataloader=dataloader, batch_size=batch_size,
        num_train_epochs=math.ceil(train_config.num_train_epochs),
        max_steps=train_config.max_steps * train_batch_size // batch_size)

    # 5. Loop: roll out, score with the teachers, update, publish the weights to the sampler.
    cluster.engine.sync_weights()
    for trajs, _ in driver:
        for lo, hi in optimizer_batch_slices(len(trajs), train_batch_size, 1):
            update = trajs[lo:hi]
            signal = teacher_signal(cluster, update, True)
            cluster.model.forward_backward(
                inputs=copy_inputs(update), gradient_accumulation_steps=1,
                micro_batch_size=train_config.per_device_train_batch_size, **signal)
            cluster.model.clip_grad_and_step(
                max_grad_norm=train_config.max_grad_norm, gradient_accumulation_steps=1)
            print(cluster.model.calculate_metric(is_training=True))
        cluster.engine.sync_weights()


if __name__ == '__main__':
    main()
```

The script assembles in five steps: `prompt_rows_from_dataset` reads the dataset and encodes it with the template; `initialize_rl_devices` sets up the template, the device-group plan and Ray; `initialize_distill_cluster` creates the student, the sampler, the frozen teachers; `build_distill_driver` creates the streaming driver; inside the loop `sync_weights` publishes the current weights to the sampler and `forward_backward` / `clip_grad_and_step` update the student. CLI flags map one-to-one onto the config fields of `swift.dev`, and `DistributedConfig(mode='remote', server_base_url=...)` makes the same script run on a twinkle-server. The component list and custom losses / rewards are in [Components and MP separation](https://modelscope.github.io/twinkle-web/en/docs/5.0.0.dev/interfaces/mp-separation/).

## 🧩 Components and Data Flow

![Agentic training components and data flow: Ray and remote training service](docs/v5/assets/agentic-rollout-flow.en.gif)

The StreamingDriver component drives multi-turn sampling and sandbox interaction per sample, and supports dynamic resizing of the sampling cluster to maximize efficiency. See [Agentic training](https://modelscope.github.io/twinkle-web/en/docs/5.0.0.dev/algorithms/agentic/).

## ✨ Usage

Here is a minimal example of training to deployment using ms-swift. For more details, you can check the [examples](https://github.com/modelscope/ms-swift/tree/main/examples/v5) and the [Swift 5 documentation](https://modelscope.github.io/twinkle-web/en/).

- If you want to use other models or datasets (including multimodal models and datasets), you only need to modify `--model` to specify the corresponding model's ID or path, and modify `--dataset` to specify the corresponding dataset's ID or path.
- By default, ModelScope is used for downloading models and datasets. If you want to use HuggingFace, simply specify `--use_hf true`.

|   Useful Links |
| ------ |
|   [🔥Command Line Parameters](https://modelscope.github.io/twinkle-web/en/docs/5.0.0.dev/interfaces/cli/)   |
|   [Supported Models and Datasets](https://modelscope.github.io/twinkle-web/en/docs/5.0.0.dev/get-started/models-and-datasets/)   |
|   [🔥Custom Datasets](https://modelscope.github.io/twinkle-web/en/docs/5.0.0.dev/interfaces/custom-dataset/), [Plugins (loss / reward / sampler / template)](https://modelscope.github.io/twinkle-web/en/docs/5.0.0.dev/interfaces/plugins/)   |
|   [Remote Training and twinkle-server](https://modelscope.github.io/twinkle-web/en/docs/5.0.0.dev/interfaces/server-client/), [ModelScope Service](https://modelscope.github.io/twinkle-web/en/docs/5.0.0.dev/services/modelscope/), [Tinker Service](https://modelscope.github.io/twinkle-web/en/docs/5.0.0.dev/services/tinker/)   |
|   [Components and MP Separation](https://modelscope.github.io/twinkle-web/en/docs/5.0.0.dev/interfaces/mp-separation/), [TrainBench](https://modelscope.github.io/twinkle-web/en/docs/5.0.0.dev/webui/quick-start/)   |
|   [Performance and Regression](https://modelscope.github.io/twinkle-web/en/docs/5.0.0.dev/get-started/performance/)   |

### Training

Swift 5 uses one command per training family; the backend (`--backend`), the execution mode (`--mode`) and the parallel layout (`--parallel_spec`) are flags shared by all of them, and switching algorithm only changes `--rl_type` and the algorithm's own flags:

| Flag | Values | Description |
| --- | --- | --- |
| `--model` | model ID or local path | `--model_type` and `--template` are inferred from the model |
| `--dataset` | dataset ID, local file or directory | `#600` samples 600 rows from the dataset |
| `--use_hf` | `true` / `false` | Download source; `false` by default, i.e. ModelScope |
| `--tuner` | `lora` / `full` / `trainable_tokens` | `lora` by default; `full` is full-parameter training |
| `--backend` | `hf` / `megatron` / `unsloth` | Training backend; `hf` (transformers) by default |
| `--mode` | `local` / `ray` / `remote` | Where the work runs; `local` by default, `swift rl` requires `ray` |
| `--parallel_spec` | e.g. `dp8`, `tp2pp2` | DeviceMesh parallel layout shared by transformers and Megatron |
| `--nproc_per_node` | process count | Training processes under `--mode ray`; given by `NPROC_PER_NODE` when launched with torchrun |
| `--max_length` | token count | Truncation length after template encoding |
| `--output_dir` | directory | Root directory for checkpoints, logs and `args.json` |

| Method | Command | Paper | Example |
| --- | --- | --- | --- |
| [Pre-training](https://github.com/modelscope/ms-swift/tree/main/examples/v5/train/pretrain) | `swift pt` | — | ✅ |
| [Supervised Fine-Tuning](https://github.com/modelscope/ms-swift/tree/main/examples/v5/train) (`--task_type causal_lm / seq_cls / embedding / reranker / generative_reranker / decision`) | `swift sft` | — | ✅ |
| [DPO](https://github.com/modelscope/ms-swift/tree/main/examples/v5/rl/dpo) | `swift rl --rl_type dpo` | [Direct Preference Optimization](https://arxiv.org/abs/2305.18290) | ✅ |
| [ORPO](https://github.com/modelscope/ms-swift/tree/main/examples/v5/rl/orpo) | `swift rl --rl_type orpo` | [ORPO](https://arxiv.org/abs/2403.07691) | ✅ |
| [SimPO](https://github.com/modelscope/ms-swift/tree/main/examples/v5/rl/simpo) | `swift rl --rl_type simpo` | [SimPO](https://arxiv.org/abs/2405.14734) | ✅ |
| [KTO](https://github.com/modelscope/ms-swift/tree/main/examples/v5/rl/kto) | `swift rl --rl_type kto` | [KTO](https://arxiv.org/abs/2402.01306) | ✅ |
| [CPO](https://github.com/modelscope/ms-swift/tree/main/examples/v5/rl/cpo) | `swift rl --rl_type cpo` | [CPO](https://arxiv.org/abs/2401.08417) | ✅ |
| [Reward Model](https://github.com/modelscope/ms-swift/tree/main/examples/v5/rl/rm) | `swift rl --rl_type rm` | [InstructGPT](https://arxiv.org/abs/2203.02155) | ✅ |
| [PPO](https://github.com/modelscope/ms-swift/tree/main/examples/v5/rl/ppo) | `swift rl --rl_type ppo` | [PPO](https://arxiv.org/abs/1707.06347) | ✅ |
| [GRPO](https://github.com/modelscope/ms-swift/tree/main/examples/v5/rl/grpo) (DAPO / GSPO / CISPO / CHORD / DRO variants through flags) | `swift rl --rl_type grpo` | [DeepSeekMath](https://arxiv.org/abs/2402.03300) | ✅ |
| [RFT](https://github.com/modelscope/ms-swift/tree/main/examples/v5/rl/rft) | `swift rl --rl_type rft` | [RFT](https://arxiv.org/abs/2308.01825) | ✅ |
| [GKD](https://github.com/modelscope/ms-swift/tree/main/examples/v5/rl/gkd) | `swift rl --rl_type gkd` | [GKD](https://arxiv.org/abs/2306.13649) | ✅ |
| [OPSD](https://github.com/modelscope/ms-swift/tree/main/examples/v5/rl/opsd) | `swift rl --rl_type opsd` | [OPSD](https://arxiv.org/abs/2601.18734) | ✅ |
| [MOPD](https://github.com/modelscope/ms-swift/tree/main/examples/v5/rl/mopd) | `swift rl --rl_type mopd` | [MOPD](https://arxiv.org/abs/2606.30406) | ✅ |
| [Agentic RL](https://github.com/modelscope/ms-swift/tree/main/examples/v5/rl/agentic) (multi-turn tools, sandboxes, external harnesses) | `swift rl --rl_type grpo --tools ... --max_turns N` | — | ✅ |

Non-training features:

| Feature | Command | Example |
| --- | --- | --- |
| Inference (interactive / batch, including the embedding, reranker and reward-model task heads) | `swift infer` | [infer](https://github.com/modelscope/ms-swift/tree/main/examples/v5/infer) |
| Merge LoRA | `swift merge` | [merge](https://github.com/modelscope/ms-swift/tree/main/examples/v5/export/merge) |
| Deploy an OpenAI-compatible endpoint (vLLM / SGLang etc.) | `swift deploy` | [deploy](https://github.com/modelscope/ms-swift/tree/main/examples/v5/deploy) |
| Export and quantization (GPTQ / AWQ / FP8 etc.) | `swift export` | [export](https://github.com/modelscope/ms-swift/tree/main/examples/v5/export) |
| Evaluation | `swift eval` | [eval](https://github.com/modelscope/ms-swift/tree/main/examples/v5/eval) |

Pre-training (8 GPUs through Ray; under `--mode ray` the training process count is `--nproc_per_node`, and `NPROC_PER_NODE` is not set):
```shell
# 8*A100
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
swift pt \
    --mode ray \
    --nproc_per_node 8 \
    --model Qwen/Qwen3.5-4B-Base \
    --dataset swift/chinese-c4 \
    --streaming true \
    --tuner full \
    --output_dir output \
    --max_steps 10000 \
    ...
```

Fine-tuning:
```shell
CUDA_VISIBLE_DEVICES=0 swift sft \
    --model Qwen/Qwen3.5-4B \
    --dataset AI-ModelScope/alpaca-gpt4-data-en \
    --tuner lora \
    --output_dir output \
    ...
```

torchrun data parallelism (an explicit `--mode local` opts out of the ray default; setting `NPROC_PER_NODE` then relaunches the command under torchrun):
```shell
NPROC_PER_NODE=8 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
swift sft \
    --mode local \
    --parallel_spec dp8 \
    --model Qwen/Qwen3.5-4B \
    --dataset AI-ModelScope/alpaca-gpt4-data-en \
    --output_dir output \
    ...
```

For multi-node training, first form a Ray cluster with `ray start --head` / `ray start --address=<head_ip>:6379` on every node, then run the same `--mode ray` command on any node with `--nproc_per_node` set to the total process count across all nodes; the torchrun form is launched with `NNODES`, `NODE_RANK` and `MASTER_ADDR`. The unsloth backend reduces memory and speeds up single-GPU LoRA fine-tuning: `swift sft --backend unsloth ...`.

Megatron backend (Megatron is a backend of the same command; TP / PP / CP / EP / VPP through `--parallel_spec`):
```shell
NPROC_PER_NODE=2 CUDA_VISIBLE_DEVICES=0,1 \
swift sft \
    --backend megatron \
    --parallel_spec tp2 \
    --model Qwen/Qwen3.5-4B \
    --dataset AI-ModelScope/alpaca-gpt4-data-zh \
    --tuner lora \
    --output_dir output \
    ...
```

### Reinforcement Learning

GRPO with a disaggregated vLLM sampler (GPU 0 trains, GPU 1 samples):
```shell
# pip install vllm math-verify
CUDA_VISIBLE_DEVICES=0,1 \
swift rl \
    --rl_type grpo \
    --model Qwen/Qwen3.5-4B \
    --dataset 'AI-MO/NuminaMath-TIR#5000' \
    --sampler_mode disaggregated \
    --vllm_gpu_memory_utilization 0.8 \
    --vllm_max_model_len 4096 \
    --generation_batch_size 8 \
    --num_generations 8 \
    --max_length 2048 \
    --temperature 1.0 \
    --orm accuracy \
    --beta 0.04 \
    --gradient_accumulation_steps 8 \
    --max_steps 100 \
    --logging_steps 1 \
    --save_steps 50 \
    --output_dir output/grpo
```

GPU 0 runs the trainer and GPU 1 runs the vLLM sampler (`--sampler_mode colocate` shares one GPU with phase scheduling); `--generation_batch_size 8` reads 8 prompts per rollout round, `--num_generations 8` samples 8 completions per prompt and normalizes them inside the group to get the advantage; `--orm accuracy` rewards answer matches and `--beta 0.04` is the KL penalty coefficient. Multi-turn tool calling, sandboxes and external agent harnesses are in the [Agentic RL examples](https://github.com/modelscope/ms-swift/tree/main/examples/v5/rl/agentic).

Preference alignment:
```shell
CUDA_VISIBLE_DEVICES=0 swift rl \
    --rl_type dpo \
    --model Qwen/Qwen3.5-4B \
    --dataset hjh0119/shareAI-Llama3-DPO-zh-en-emoji \
    --tuner lora \
    --output_dir output \
    ...
```

### Remote Training

With a [twinkle-server](https://github.com/modelscope/ms-swift/tree/main/examples/v5/server) holding the model, sampler and storage (self-hosted, or hosted by [ModelScope](https://modelscope.github.io/twinkle-web/en/docs/5.0.0.dev/services/modelscope/) and [Tinker](https://modelscope.github.io/twinkle-web/en/docs/5.0.0.dev/services/tinker/)), the same command runs remotely: the driver stays local, no GPU is needed on the client.

```shell
swift sft \
    --mode remote \
    --server_base_url http://127.0.0.1:8000 \
    --model Qwen/Qwen3.5-4B \
    --dataset 'swift/self-cognition#600' \
    --tuner lora \
    --output_dir output/remote-sft
```

To self-host the service, install and launch twinkle-server on the GPU machine; the model and the sampler are described by a YAML config:
```shell
pip install twinkle-server ms-swift
# Terminal 1: two GPUs (one for the model, one for the sampler)
CUDA_VISIBLE_DEVICES=0,1 ray start --head --num-gpus=2
# TWINKLE_WORKER_SETUP_HOOK registers the swift templates in twinkle-server; full config in examples/v5/server/server_config.yaml
TWINKLE_WORKER_SETUP_HOOK=swift.dev.builder.server_plugin:register twinkle-server launch --config server_config.yaml
# Terminal 2: the CLI with --mode remote when no code is written, twinkle-client when it is
pip install twinkle-client ms-swift
```
The client process only reads data, encodes with the template and orchestrates the training loop; `forward_backward`, `clip_grad_and_step`, `save` and `sample` are HTTP calls. Server configuration, the client API and the Tinker-compatible syntax are in [Server and client](https://modelscope.github.io/twinkle-web/en/docs/5.0.0.dev/interfaces/server-client/).

### Inference
```shell
# --eval_human true enters the interactive chat; use --dataset for batch inference
CUDA_VISIBLE_DEVICES=0 swift infer \
    --model Qwen/Qwen3.5-4B \
    --eval_human true \
    --sampler transformers \
    --max_new_tokens 2048
```

### Deployment
```shell
CUDA_VISIBLE_DEVICES=0 swift deploy \
    --model Qwen/Qwen3.5-4B \
    --sampler vllm
```

### Evaluation
```shell
CUDA_VISIBLE_DEVICES=0 swift eval \
    --model Qwen/Qwen3.5-4B \
    --sampler sglang \
    --eval_dataset ARC_c
```

### Quantization
```shell
CUDA_VISIBLE_DEVICES=0 swift export \
    --model Qwen/Qwen3.5-4B \
    --quant_method fp8 \
    --dataset AI-ModelScope/alpaca-gpt4-data-zh \
    --output_dir Qwen3.5-4B-FP8
```

### Push Model
```shell
swift export \
    --model <model-path> \
    --push_to_hub true \
    --hub_model_id '<model-id>' \
    --hub_token '<sdk-token>'
```

## 🏛 License

This framework is licensed under the [Apache License (Version 2.0)](https://github.com/modelscope/ms-swift/blob/master/LICENSE). For models and datasets, please refer to the original resource page and follow the corresponding License.

## 📎 Citation

```bibtex
@misc{zhao2024swiftascalablelightweightinfrastructure,
      title={SWIFT:A Scalable lightWeight Infrastructure for Fine-Tuning},
      author={Yuze Zhao and Jintao Huang and Jinghan Hu and Xingjun Wang and Yunlin Mao and Daoze Zhang and Zeyinzi Jiang and Zhikai Wu and Baole Ai and Ang Wang and Wenmeng Zhou and Yingda Chen},
      year={2024},
      eprint={2408.05517},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2408.05517},
}
```

## Star History

[![Star History Chart](https://api.star-history.com/svg?repos=modelscope/ms-swift&type=Date)](https://star-history.com/#modelscope/ms-swift&Date)
