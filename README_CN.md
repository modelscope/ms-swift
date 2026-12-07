# SWIFT (Scalable lightWeight Infrastructure for Fine-Tuning)

<p align="center">
    <br>
    <img src="asset/banner.png"/>
    <br>
<p>

<p align="center">
<a href="https://modelscope.cn/home">魔搭社区官网</a>
<br>
        中文&nbsp ｜ &nbsp<a href="README.md">English</a>&nbsp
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
        <a href="https://arxiv.org/abs/2408.05517">论文</a> &nbsp ｜ &nbsp <a href="https://modelscope.github.io/twinkle-web/zh/">Swift 5 文档</a> &nbsp ｜ &nbsp <a href="https://swift.readthedocs.io/zh-cn/latest/">Swift 4 文档</a> &nbsp
</p>

<p align="center">
        特性 &nbsp • &nbsp <a href="#-快速开始">快速开始</a> &nbsp • &nbsp <a href="#-swift-5-与-swift-4">Swift 5 / Swift 4 切换</a> &nbsp • &nbsp <a href="#-如何使用">如何使用</a> &nbsp • &nbsp <a href="#-新闻">新闻</a>
</p>

## 📖 目录
- [用户群](#-用户群)
- [简介](#-简介)
- [Swift 5 与 Swift 4](#-swift-5-与-swift-4)
- [新闻](#-新闻)
- [安装](#%EF%B8%8F-安装)
- [快速开始](#-快速开始)
- [如何使用](#-如何使用)
- [License](#-license)
- [引用](#-引用)


## ☎ 用户群

你可以添加下面的群来联系我们和沟通交流:


[Discord Group](https://discord.gg/yeN59wxjwe)              |  微信群
:-------------------------:|:-------------------------:
<img src="asset/discord_qr.jpg" width="200" height="200">  |  <img src="asset/wechat.png" width="200" height="200">


## 📝 简介

🍲 **ms-swift** 是魔搭社区（ModelScope）提供的大模型与多模态大模型训练，推理和部署框架。Swift 5 支持 **600+ 纯文本大模型** 与 **400+ 多模态大模型**（Qwen3.5，Qwen3-VL，DeepSeek-V4，InternLM3，GLM4.5，Kimi-K3，Llama4 等），覆盖预训练，微调，人类对齐，推理，评测，量化与部署全流程，可在 NVIDIA GPU，AMD GPU，昇腾 NPU，沐曦 GPU，摩尔线程 GPU，Apple MPS 与 CPU 上运行。

Swift 5 围绕一条设计原则重建：**写单机代码，训任意规模**。模型，数据，采样，分布式执行，服务端 / 客户端等通用能力下沉到随 ms-swift 一同安装的 [twinkle](https://github.com/modelscope/twinkle) 组件库，SWIFT 自身负责模型与数据适配，配置和算法 recipe。Ray 在同一条命令背后管理并行执行，从单卡到集群只差一个参数。

**Swift 5 带来了什么**

- 🍎 **模型与数据集**：600+ 纯文本与 400+ 多模态模型，新模型 Day-0 支持；150+ 内置数据集覆盖预训练，微调，对齐，多模态与 Agentic 任务，自定义数据集只需几种标准格式。
- 🚀 **一套命令打通所有后端**：`swift pt / sft / rl / infer / deploy / eval / export / merge`，配 `--backend hf|megatron|unsloth` 与 `--mode local|ray|remote`。Megatron（TP / PP / CP / EP / VPP）与 unsloth 是同一命令的后端，不再是独立入口。
- 🧩 **面向 vibe coding 的代码 API**：`swift.dev` 中的 Python API 暴露与命令行相同的配置与组件（`ModelConfig`，`TrainConfig`，`RolloutConfig` 等），命令行与代码可以自由组合。
- 🎯 **在线 RL 与蒸馏**：GRPO 及其变体（DAPO / GSPO / CISPO / CHORD / DRO 等），PPO，RFT，GKD，OPSD，MOPD；多轮工具调用，沙箱（AgentENV / OpenEnv / 本地工作区）与外部 agent harness 通过插件接入；异步采样，delta 权重同步与采样器自适应扩缩容提升吞吐。
- 🍊 **对齐与任务头**：DPO / ORPO / SimPO / KTO / CPO / RM 偏好学习，Embedding，Reranker，生成式 Reranker，序列分类与决策打分。
- 📡 **同一命令远程训练**：`--mode remote` 连接持有模型，采样器与存储的 [twinkle-server](https://github.com/modelscope/twinkle)，driver 留在本地；ModelScope 与 Tinker 提供托管形态，在笔记本上即可微调 100B+ 模型。
- 🖥️ **TrainBench**：全新 WebUI，包含训练任务，AutoResearch（模型驱动的调优实验）与拖拽式工作流编排。
- ⚡ **全流程能力**：vLLM / SGLang / transformers 采样，OpenAI 兼容部署与自动扩缩容，EvalScope / OpenCompass 评测，GPTQ / AWQ / FP8 / BNB 量化导出，一条命令推送 ModelScope 或 Hugging Face。

Swift 5 提供五种使用方式，共用同一组配置、模型、数据集与模板，差别只在入口与运行位置：

| 方式 | 入口 | 适用场景 |
| --- | --- | --- |
| 命令行 | `swift pt / sft / rl / infer / deploy / eval / export / merge` | 固定流程的训练、推理与部署；参数即配置字段 |
| Python API | `swift.dev` 中的配置类与 builder | 自定义训练循环、loss 与 reward；实验与 vibe coding |
| [TrainBench AutoResearch](https://github.com/modelscope/ms-webui) | `trainbench` | 从一句实验需求开始，由模型完成数据与训练方案设计、训练评测与迭代 |
| [TrainBench 拖拽式训练](https://github.com/modelscope/ms-webui) | `trainbench` | 画布连接组件并运行，节点输出逐步可查 |
| [远程训练](#远程训练) | `--mode remote` 或 `twinkle-client` | 本地无 GPU，连接 twinkle-server 或托管服务 |


## 🔄 Swift 5 与 Swift 4

`ms-swift>=5.0.0` 在一个包内**同时携带两套命令行**，由环境变量 `USE_SWIFT_V5` 决定 `swift <命令>` 运行哪一套：

| `USE_SWIFT_V5` | 命令行 | 文档 |
| --- | --- | --- |
| `1`（默认） | **Swift 5**：`swift pt / sft / rl / infer / deploy / eval / export / merge`，`--backend hf\|megatron\|unsloth`，`--mode local\|ray\|remote` | [Swift 5 文档](https://modelscope.github.io/twinkle-web/zh/) |
| `0` | **Swift 4**：与 4.x 完全一致的命令行，例如 `swift rlhf --rlhf_type dpo`，`swift sample`，`swift app`，`megatron sft`，`--infer_backend vllm` | [Swift 4 文档](https://swift.readthedocs.io/zh-cn/latest/) |

```shell
# 单条命令使用 Swift 4
USE_SWIFT_V5=0 swift rlhf --rlhf_type dpo --model Qwen/Qwen3-4B-Instruct-2507 --dataset <dataset> ...

# 或对整个 shell 会话生效
export USE_SWIFT_V5=0
```

其它取值会直接报错，写错的开关不会静默选中某一套命令行。既有 4.x 脚本设置 `USE_SWIFT_V5=0` 后可原样运行；新脚本请使用 Swift 5 命令行。[迁移指南](https://modelscope.github.io/twinkle-web/zh/docs/5.0.0.dev/get-started/migration/)列出了全部改名与移除的参数（例如 `megatron sft` 变为 `swift sft --backend megatron`，`--infer_backend vllm` 变为 `--sampler vllm`）。

## 🎉 新闻
- 🔥 2026.12.01: **ms-swift 5.0** 正式发布：transformers / Megatron / unsloth 后端与 local / Ray / remote 三种运行方式共用一套命令行，新增 `swift.dev` 代码 API，支持沙箱与外部 harness 的 Agentic RL，基于 twinkle-server 的远程训练（ModelScope 与 Tinker 提供托管服务），以及全新 TrainBench WebUI。发布说明请参考[这里](https://github.com/modelscope/ms-swift/releases/tag/v5.0.0)。既有 4.x 脚本设置 `USE_SWIFT_V5=0` 即可继续运行，见 [Swift 5 与 Swift 4](#-swift-5-与-swift-4)。

- 🔥 2026.12.04: Day-0 支持 [Qwen4-35B-A3B](https://modelscope.cn/models/Qwen/Qwen4-35B-A3B)，训练示例参考 [SFT 示例](examples/v4/models/qwen4_moe).

- 🔥 2026.11.18: 支持 [Hy4-flash](https://modelscope.cn/models/Tencent-Hunyuan/Hy4-flash) 训练，基于腾讯混元团队提供的官方 ms-swift 插件，感谢混元团队的 Day-0 支持。训练示例参考 [SFT示例](examples/models/hy4_flash)。
- 🔥 2026.10.29: Day-0 支持 [NVIDIA-Nemotron-3.5-Transcribe](https://modelscope.cn/models/nv-community/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B)，训练示例参考 [SFT示例](examples/models/nemotron_transcribe)。
- 🔥 2026.10.22: 支持 [EntroPack](https://github.com/modelscope/entropack) 灵活码率模型量化，可根据显存预算精细控制模型码率，支持 Transformers 推理和 LoRA 训练。参考[最佳实践](docs/v4/source/BestPractices/Flexble-Quantization-With-Entropack.md)和 [QLoRA 示例](examples/train/qlora/entropack.sh)。
- 🔥 2026.10.19: 支持 [EmbeddingGemma-2](https://www.modelscope.cn/models/google/embeddinggemma-2)（740M，多模态嵌入模型，支持文本/图像/视频/音频统一向量空间），支持 infonce loss 微调。
- 🔥 2026.10.15: Day-0 支持 [NVIDIA-Nemotron-3.5-Super-VL-120B-A12B](https://www.modelscope.cn/models/nv-community/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16)，训练示例参考 [SFT示例](examples/models/nemotron_super_vl)。
- 🔥 2026.10.13: 支持Decision模型（类型化决策System-1打分模型）的训练与推理，使用 `--task_type decision`，通过单次前向传播输出每个问题选项集上的校准概率。
- 🔥 2026.10.01: 支持 [Xing4.0-29B-A4B](https://www.modelscope.cn/models/XingChen-AGI/Xing4.0-29B-A4B)：transformers 后端的训练与推理，支持单/多卡（DDP 与 DeepSpeed ZeRO-3）的 LoRA 与全参数 SFT，以及 grouped_mm 专家加速（~3.7x），示例参考 [这里](examples/models/xing4_0)。
- 🔥 2026.09.21: 支持 [DeepSeek-V4.1-Flash](https://www.modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash)：Megatron-SWIFT 全参数训练（SFT 与 GRPO）以及 vLLM 推理，示例参考 [这里](examples/models/deepseek_v41)。
- 🔥 2026.09.01: 支持腾讯混元多模态嵌入模型 [WeMM-Embedding](https://www.modelscope.cn/models/Tencent-Hunyuan/WeMM-Embedding-2B)（2B/4B/9B）的推理与训练，支持图文混合输入的向量表征，训练示例参考 [embedding 示例](examples/train/embedding)。
- 🔥 2026-08-26：Day-0 支持 [Qwen3.8-Flash-Next](https://www.modelscope.cn/models/Qwen/Qwen3.8-Flash-Next)，训练示例请参考 [SFT 示例](examples/models/qwen4_exp/megatron_sft.sh)。
- 🎁 2026.08.21: 支持OpenMOSS多模态模型 [MOSS-VL-Instruct-0708](https://modelscope.cn/models/openmoss/MOSS-VL-Instruct-0708)的推理与训练，支持LoRA与全参数微调，覆盖单图/多图、单视频/多视频及混合模态场景。
- 🎁 2026.08.11: 支持多模态模型[Muse-Glimmer-30B](https://modelscope.cn/models/meta-models/Muse-Glimmer-30B)的推理与训练，Megatron-SWIFT同步支持。
- 🎁 2026.07.22: 支持moonshotai多模态模型[Kimi-K3](https://modelscope.cn/models/moonshotai/Kimi-K3)的推理，包含XTML对话模板、思考通道（`reasoning_effort`）与工具调用（`--agent_template kimi_k3`）。
- 🎁 2026.06.10: Megatron-Ray支持GRPO和GKD训练，查看[文档](docs/v4/source/Instruction/Ray.md)和[示例](examples/ray)。
- 🎁 2026.03.03: **ms-swift v4.0**大版本正式发布，release note参考[这里](https://github.com/modelscope/ms-swift/releases/tag/v4.0.0)，您的建议可以在[这个issue](https://github.com/modelscope/ms-swift/issues/7250)中反馈给我们，感谢您的支持。


<details><summary>更多</summary>
- 🎁 2025.11.14: Megatron GRPO现已支持！查看[文档](./docs/v4/source/Megatron-SWIFT/GRPO.md)和[示例](examples/megatron/grpo)。
- 🎁 2025.11.04: 支持[Mcore-Bridge](docs/v4/source/Megatron-SWIFT/Mcore-Bridge.md)，使Megatron训练像transformers一样简单易用。
- 🎁 2025.10.28: Ray [已支持](docs/v4/source/Instruction/Ray.md)。
- 🎁 2025.09.07: 支持CHORD训练算法，请查看[文档](docs/v4/source/Instruction/GRPO/AdvancedResearch/CHORD.md)。
- 🎁 2025.09.06: Ulysses现已支持与ring-attention结合使用，使得输入序列可以被切分成任意数量的块（不再受限于num_heads），命令参数仍然是`--sequence_parallel_size N`。
- 🎁 2025.09.02: Megatron-SWIFT支持多模态模型训练。文档参考[这里](./docs/v4/source/Megatron-SWIFT/Multimodal-Model.md)。
- 🎁 2025.08.12: 支持在SFT训练中使用[Dynamic Fine-Tuning](https://arxiv.org/abs/2508.05629)(DFT)，使用参数 `--enable_dft_loss true`。训练脚本参考[这里](https://github.com/modelscope/ms-swift/blob/main/examples/train/full/dft.sh)
- 🎁 2025.07.09: Megatron-SWIFT支持LoRA训练。相比ms-swift，在MoE模型提速显著。训练脚本参考[这里](https://github.com/modelscope/ms-swift/blob/main/examples/megatron/lora)。
- 🎁 2025.06.23: 支持Reranker模型训练，训练脚本参考[这里](https://github.com/modelscope/ms-swift/blob/main/examples/train/reranker/train_reranker.sh)。
- 🎁 2025.06.15: 支持对纯文本大模型和多模态模型进行GKD训练。训练脚本参考这里：[纯文本](https://github.com/modelscope/ms-swift/blob/main/examples/train/rlhf/gkd), [多模态](https://github.com/modelscope/ms-swift/blob/main/examples/train/multimodal/rlhf/gkd)。
- 🎁 2025.06.11: 支持使用Megatron并行技术进行RLHF训练，训练脚本参考[这里](https://github.com/modelscope/ms-swift/tree/main/examples/megatron/rlhf)。
- 🎁 2025.05.29: 支持pt、sft、dpo、grpo的序列并行，具体请查看[脚本](https://github.com/modelscope/ms-swift/tree/main/examples/train/sequence_parallel)。
- 🎁 2025.05.11: GRPO中的奖励模型支持自定义处理逻辑，GenRM的例子参考[这里](./docs/v4/source/Instruction/GRPO/DeveloperGuide/reward_model.md)。
- 🎁 2025.04.15: ms-swift论文已经被AAAI 2025接收，论文地址在[这里](https://ojs.aaai.org/index.php/AAAI/article/view/35383)。
- 🎁 2025.03.23: 支持了多轮GRPO，用于构建多轮对话场景的训练(例如agent tool calling)，请查看[文档](docs/v4/source/Instruction/GRPO/DeveloperGuide/multi_turn.md)。
- 🎁 2025.03.16: 支持了Megatron的并行技术进行训练，请查看[Megatron-SWIFT训练文档](https://swift.readthedocs.io/zh-cn/latest/Megatron-SWIFT/Quick-start.html)。
- 🎁 2025.03.15: 支持纯文本和多模态模型的embedding模型的微调，请查看[训练脚本](examples/train/embedding)。
- 🎁 2025.03.05: 支持GRPO的hybrid模式，4GPU(4*80G)训练72B模型的脚本参考[这里](examples/train/grpo/internal/vllm_72b_4gpu.sh)。同时支持vllm的tensor并行，训练脚本参考[这里](examples/train/grpo/internal)。
- 🎁 2025.02.21: GRPO算法支持使用LMDeploy，训练脚本参考[这里](examples/train/grpo/internal/full_lmdeploy.sh)。此外测试了GRPO算法的性能，使用一些tricks使训练速度提高到300%。WanDB表格请查看[这里](https://wandb.ai/tastelikefeet/grpo_perf_test?nw=nwuseryuzezyz)。
- 🎁 2025.02.21: 支持`swift sample`命令。强化微调脚本参考[这里](docs/v4/source/Instruction/Reinforced-Fine-tuning.md)，大模型API蒸馏采样脚本参考[这里](examples/sampler/distill/distill.sh)。
- 🔥 2025.02.12: 支持GRPO (Group Relative Policy Optimization) 训练算法，文档参考[这里](docs/v4/source/Instruction/GRPO/GetStarted/GRPO.md)。
- 🎁 2024.12.04: **ms-swift3.0**大版本更新。请查看[发布说明和更改](https://github.com/modelscope/ms-swift/releases/tag/v3.0.0)。
- 🎉 2024.08.12: ms-swift论文已经发布到arXiv上，可以点击[这里](https://arxiv.org/abs/2408.05517)阅读。
- 🔥 2024.08.05: 支持使用[evalscope](https://github.com/modelscope/evalscope/)作为后端进行大模型和多模态模型的评测。
- 🔥 2024.07.29: 支持使用[vllm](https://github.com/vllm-project/vllm), [lmdeploy](https://github.com/InternLM/lmdeploy)对大模型和多模态大模型进行推理加速，在infer/deploy/eval时额外指定`--infer_backend vllm/lmdeploy`即可。
- 🔥 2024.07.24: 支持对多模态大模型进行人类偏好对齐训练，包括DPO/ORPO/SimPO/CPO/KTO/RM/PPO。
- 🔥 2024.02.01: 支持Agent训练！训练算法源自这篇[论文](https://arxiv.org/pdf/2309.00986.pdf)。
</details>

## 🛠️ 安装

使用 pip 安装（会连同 twinkle 组件库一起安装）：
```shell
pip install 'ms-swift>=5.0.0'

# 可选依赖
pip install 'ms-swift[megatron]'  # Megatron 后端：mcore-bridge 与 megatron-core，需匹配本机 CUDA，所以不包含在默认安装中
pip install 'ms-swift[eval]'      # 评测：evalscope 及 OpenCompass / VLMEval 后端

# 使用 uv 安装，并自动选择匹配当前设备的 PyTorch
pip install uv
uv pip install 'ms-swift>=5.0.0' --torch-backend=auto

# 远程训练：服务端装在有 GPU 的机器上，客户端装在任意机器上
pip install twinkle-server ms-swift   # GPU 机器
pip install twinkle-client            # 笔记本（如需用命令行 `--mode remote`，再加上 ms-swift）
```

Docker（`swift5.0.0` 镜像已含 SWIFT，twinkle-server 与 twinkle-client；其它平台的镜像见[镜像列表](https://modelscope.cn/docs/intro/image)）：
```shell
IMAGE=modelscope-registry.cn-hangzhou.cr.aliyuncs.com/modelscope-repo/modelscope:ubuntu22.04-cuda13.0.3-py312-torch2.14.0-vllm0.33.0-modelscope1.40.3-swift5.0.0
docker run --gpus all --ipc=host -it --rm \
    -v $HOME/.cache:/root/.cache \
    $IMAGE
```

源码安装：
```shell
# pip install git+https://github.com/modelscope/ms-swift.git

git clone https://github.com/modelscope/ms-swift.git
cd ms-swift
# main 分支对应 swift 5.x。如需安装 swift 4.x，请执行以下命令：
# git checkout release/4.6
pip install -e .

# 使用 uv
uv pip install -e . --torch-backend=auto
```

运行环境：

|              | 范围        | 参考版本（swift5.0.0 镜像） | 说明                                     |
|--------------|--------------|---------------------|-------------------------------------------|
| python       | >=3.10        | 3.12                |                                           |
| cuda         |              | cuda13.0    | 使用 CPU，NPU，MPS 时无需安装 |
| torch        | >=2.0        | 2.14.0         |                            |
| transformers | >=4.33       | 5.12.1              |                          |
| modelscope   | >=1.23       | 1.40.3                     |                                           |
| vllm         | >=0.5.1      | 0.33.0       | 采样 / 部署                      |
| sglang       | >=0.4.6      |          | 采样 / 部署                      |
| evalscope    | >=1.0       |                     | 评测（`[eval]` 可选依赖）                                |

更多可选依赖请参考[这里](https://github.com/modelscope/ms-swift/blob/main/requirements/install_all.sh)。

支持的硬件：NVIDIA GPU（CUDA），AMD GPU（ROCm），昇腾 NPU，昆仑芯 XPU，沐曦 GPU（MACA），摩尔线程 GPU（MUSA），Apple MPS 与 CPU。各平台的安装说明见文档站的[硬件平台](https://modelscope.github.io/twinkle-web/zh/docs/5.0.0.dev/platforms/)章节。


## 🚀 快速开始

下面按命令行、TrainBench、Python 的顺序给出可直接运行的最小示例。

### 命令行（推荐）

单卡几分钟完成 Qwen3.5-4B 的自我认知微调：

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

提示：

- 使用自定义数据集训练时，参考[这个指南](https://modelscope.github.io/twinkle-web/zh/docs/5.0.0.dev/interfaces/custom-dataset/)组织数据集格式，并指定 `--dataset <dataset_path>`。
- `--model_author` 与 `--model_name` 参数只在数据集包含 `swift/self-cognition` 时生效。
- 更换模型只需修改 `--model <model_id/model_path>`，`--model_type` 与 `--template` 按模型 ID 自动识别；完整列表见[支持的模型和数据集](https://modelscope.github.io/twinkle-web/zh/docs/5.0.0.dev/get-started/models-and-datasets/)。
- 默认使用 **ModelScope** 下载模型和数据集，使用 Hugging Face 时指定 `--use_hf true`。
- 更多卡或更多机器：加 `--mode ray --nproc_per_node 8`；Megatron：加 `--backend megatron --parallel_spec tp2pp2`。其余参数不变。
- 显存不足时降低 `--max_length`，或开启 `--gradient_checkpointing true`。

训练输出写入 `--output_dir` 下的实验目录，实验名在启动日志中打印：

```
output/sft/<run_name>/
├── args.json             # 本次训练的全部参数，推理与导出命令据此恢复模型与模板
├── checkpoint-100/       # --save_steps 触发的中间 checkpoint
├── checkpoint-final/     # 训练结束时的最终 checkpoint
└── runs/                 # TensorBoard 日志（--report_to tensorboard）
```

训练完成后，使用以下命令用训练得到的权重推理。`--adapters` 替换为 checkpoint 文件夹，其中的 `args.json` 记录了模型、模板与量化设置，无需再次指定 `--model`；`--eval_human true` 进入交互式对话：

```shell
CUDA_VISIBLE_DEVICES=0 \
swift infer \
    --adapters output/sft/<run_name>/checkpoint-final \
    --eval_human true \
    --temperature 0 \
    --max_new_tokens 2048

# 使用 vLLM 加速，并把 LoRA 合并进基座模型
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

对数据集做批量推理时用 `--dataset` 替代 `--eval_human true`，结果写入 `--result_path`；`--output_format dpo / grpo` 直接产出偏好数据或 RL 训练数据。

最后，使用以下命令将模型推送到 ModelScope：

```shell
CUDA_VISIBLE_DEVICES=0 \
swift export \
    --adapters output/sft/<run_name>/checkpoint-final \
    --merge_lora true \
    --push_to_hub true \
    --hub_model_id '<your-model-id>' \
    --hub_token '<your-sdk-token>'
```

### TrainBench（WebUI）

TrainBench 是全新的 WebUI：训练任务，AutoResearch（模型驱动的调优实验）与拖拽式工作流编排放在同一个工作台中。详见 [TrainBench 快速启动](https://modelscope.github.io/twinkle-web/zh/docs/5.0.0.dev/webui/quick-start/)。

```shell
npm install -g @modelscope/trainbench
trainbench
```

[![AutoResearch 流程演示](docs/v5/assets/trainbench-autoresearch-poster.png)](docs/v5/assets/trainbench-autoresearch.mp4)

支持大模型 AutoResearch 能力，训练耗时仅为一般 vibe-coding 工具的三分之一左右。

### 使用 Python

Swift 5 通过 `swift.dev` 中的 Python API 暴露与命令行相同的配置与组件，训练循环是一段读起来与单机程序一致的短脚本，设置 `mode='ray'` 后在 Ray 上运行。下面是多教师在线蒸馏（MOPD）的例子：GPU 0 训练学生模型，GPU 1 运行 vLLM 采样器，两个冻结的教师模型为学生自己的 rollout 打分。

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
    # nproc_per_node = 训练器 GPU 数；采样器紧随其后占用下一张 GPU。
    distributed_config = DistributedConfig(mode='ray', nproc_per_node=1)
    checkpoint_config = CheckpointConfig(output_dir='output/mopd')
    generation_batch_size = 16  # 每个批次 rollout 的 prompt 数
    rollout_config = RolloutConfig(
        sampler_mode='disaggregated', vllm_gpu_memory_utilization=0.8,
        generation_batch_size=generation_batch_size)
    # 两个冻结的教师为学生自己的 rollout 打分；权重归一化后求和为 1。
    rl_config = RLConfig(
        rl_type='mopd', teacher_model=['Qwen/Qwen3.5-4B', 'Qwen/Qwen3.5-9B'],
        teacher_weights=[0.7, 0.3], lmbda=1.0, num_generations=1, sampling_temperature=1.0,
        max_completion_length=2048)

    # 1. prompt：学生模型要 rollout 的数据行。
    prompt_rows, prompts, prompt_extras = prompt_rows_from_dataset(dataset_config)

    # 2. 设备：模板，设备组规划与 twinkle（Ray）本身。
    template, resource_plan, teacher_meshes = initialize_rl_devices(
        model_config=model_config, template_config=template_config, dataset_config=dataset_config,
        train_config=train_config, distributed_config=distributed_config,
        checkpoint_config=checkpoint_config, rollout_config=rollout_config, rl_config=rl_config,
        reward_config=RewardConfig(), tuner_config=TunerConfig(),
        output_dir=checkpoint_config.output_dir, prompt_rows=prompt_rows,
        group_requests=lambda: distill_group_requests(rl_config))

    # 3. 集群：学生（LoRA），vLLM 采样器，冻结的教师（由循环里的 `teacher_signal` 发起教师 forward）。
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

    # 4. driver：流式产出学生的 rollout，每批 `batch_size` 行。
    dataloader = build_prompt_dataloader(
        prompts, prompt_extras, seed=dataset_config.data_seed,
        shuffle=dataset_config.train_dataloader_shuffle, batch_size=generation_batch_size)
    driver = build_distill_driver(
        cluster=cluster, rl_config=rl_config, rollout_config=rollout_config,
        prompt_dataloader=dataloader, batch_size=batch_size,
        num_train_epochs=math.ceil(train_config.num_train_epochs),
        max_steps=train_config.max_steps * train_batch_size // batch_size)

    # 5. 循环：rollout，教师打分，更新，把权重发布给采样器。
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

脚本按五步组装：`prompt_rows_from_dataset` 读取数据集并完成模板编码；`initialize_rl_devices` 初始化模板、设备组规划与 Ray；`initialize_distill_cluster` 创建学生模型、采样器、冻结的教师；`build_distill_driver` 创建流式 driver；训练循环中 `sync_weights` 把当前权重发布给采样器，`forward_backward` 与 `clip_grad_and_step` 更新学生模型。命令行参数与 `swift.dev` 的配置字段一一对应，`DistributedConfig(mode='remote', server_base_url=...)` 使同一段代码在 twinkle-server 上运行。组件清单与自定义 loss / reward 见[组件与 MP 分离](https://modelscope.github.io/twinkle-web/zh/docs/5.0.0.dev/interfaces/mp-separation/)。

## 🧩 组件与数据流

![Agentic 训练的组件与数据流：Ray 与训练服务](docs/v5/assets/agentic-rollout-flow.zh.gif)

StreamingDriver 组件以 per-sample 形式快速驱动多轮采样和沙箱交互，并支持动态调节采样集群尺寸，最大化提高效率。详见 [Agentic 训练](https://modelscope.github.io/twinkle-web/zh/docs/5.0.0.dev/algorithms/agentic/)。

## ✨ 如何使用

以下是使用 ms-swift 完成从训练到部署的最小示例。更多细节请查看[examples](https://github.com/modelscope/ms-swift/tree/main/examples/v5)与 [Swift 5 文档](https://modelscope.github.io/twinkle-web/zh/)。

- 使用其它模型或数据集（包括多模态模型和数据集）时，只需修改 `--model` 为对应的模型 ID 或路径，修改 `--dataset` 为对应的数据集 ID 或路径。
- 默认使用 ModelScope 下载模型和数据集，使用 Hugging Face 时指定 `--use_hf true`。

|   常用链接 |
| ------ |
|   [🔥命令行参数](https://modelscope.github.io/twinkle-web/zh/docs/5.0.0.dev/interfaces/cli/)   |
|   [支持的模型和数据集](https://modelscope.github.io/twinkle-web/zh/docs/5.0.0.dev/get-started/models-and-datasets/)   |
|   [🔥自定义数据集](https://modelscope.github.io/twinkle-web/zh/docs/5.0.0.dev/interfaces/custom-dataset/)，[插件（loss / reward / sampler / template）](https://modelscope.github.io/twinkle-web/zh/docs/5.0.0.dev/interfaces/plugins/)   |
|   [远程训练与 twinkle-server](https://modelscope.github.io/twinkle-web/zh/docs/5.0.0.dev/interfaces/server-client/)，[ModelScope 服务](https://modelscope.github.io/twinkle-web/zh/docs/5.0.0.dev/services/modelscope/)，[Tinker 服务](https://modelscope.github.io/twinkle-web/zh/docs/5.0.0.dev/services/tinker/)   |
|   [组件与 MP 分离](https://modelscope.github.io/twinkle-web/zh/docs/5.0.0.dev/interfaces/mp-separation/)，[TrainBench](https://modelscope.github.io/twinkle-web/zh/docs/5.0.0.dev/webui/quick-start/)   |
|   [性能与训练回归](https://modelscope.github.io/twinkle-web/zh/docs/5.0.0.dev/get-started/performance/)   |

### 训练

Swift 5 每类训练对应一条命令；后端（`--backend`），运行方式（`--mode`）与并行布局（`--parallel_spec`）是所有命令共享的参数，更换算法只修改 `--rl_type` 与算法自身的参数：

| 参数 | 取值 | 说明 |
| --- | --- | --- |
| `--model` | 模型 ID 或本地路径 | `--model_type` 与 `--template` 按模型自动识别 |
| `--dataset` | 数据集 ID，本地文件或目录 | `#600` 表示从数据集采样 600 条 |
| `--use_hf` | `true` / `false` | 下载来源，默认 `false`，使用 ModelScope |
| `--tuner` | `lora` / `full` / `trainable_tokens` | 默认 `lora`；`full` 为全参数训练 |
| `--backend` | `hf` / `megatron` / `unsloth` | 训练后端，默认 `hf`（transformers） |
| `--mode` | `local` / `ray` / `remote` | 运行位置，默认 `local`；`swift rl` 要求 `ray` |
| `--parallel_spec` | 例如 `dp8`，`tp2pp2` | DeviceMesh 并行布局，transformers 与 Megatron 共用 |
| `--nproc_per_node` | 进程数 | `--mode ray` 下的训练进程数；torchrun 启动时由 `NPROC_PER_NODE` 给出 |
| `--max_length` | token 数 | 模板编码后的截断长度 |
| `--output_dir` | 目录 | checkpoint、日志与 `args.json` 的输出根目录 |

| 方法 | 命令 | 论文 | 示例 |
| --- | --- | --- | --- |
| [预训练](https://github.com/modelscope/ms-swift/tree/main/examples/v5/train/pretrain) | `swift pt` | — | ✅ |
| [监督微调](https://github.com/modelscope/ms-swift/tree/main/examples/v5/train)（`--task_type causal_lm / seq_cls / embedding / reranker / generative_reranker / decision`） | `swift sft` | — | ✅ |
| [DPO](https://github.com/modelscope/ms-swift/tree/main/examples/v5/rl/dpo) | `swift rl --rl_type dpo` | [Direct Preference Optimization](https://arxiv.org/abs/2305.18290) | ✅ |
| [ORPO](https://github.com/modelscope/ms-swift/tree/main/examples/v5/rl/orpo) | `swift rl --rl_type orpo` | [ORPO](https://arxiv.org/abs/2403.07691) | ✅ |
| [SimPO](https://github.com/modelscope/ms-swift/tree/main/examples/v5/rl/simpo) | `swift rl --rl_type simpo` | [SimPO](https://arxiv.org/abs/2405.14734) | ✅ |
| [KTO](https://github.com/modelscope/ms-swift/tree/main/examples/v5/rl/kto) | `swift rl --rl_type kto` | [KTO](https://arxiv.org/abs/2402.01306) | ✅ |
| [CPO](https://github.com/modelscope/ms-swift/tree/main/examples/v5/rl/cpo) | `swift rl --rl_type cpo` | [CPO](https://arxiv.org/abs/2401.08417) | ✅ |
| [奖励模型](https://github.com/modelscope/ms-swift/tree/main/examples/v5/rl/rm) | `swift rl --rl_type rm` | [InstructGPT](https://arxiv.org/abs/2203.02155) | ✅ |
| [PPO](https://github.com/modelscope/ms-swift/tree/main/examples/v5/rl/ppo) | `swift rl --rl_type ppo` | [PPO](https://arxiv.org/abs/1707.06347) | ✅ |
| [GRPO](https://github.com/modelscope/ms-swift/tree/main/examples/v5/rl/grpo)（DAPO / GSPO / CISPO / CHORD / DRO 等变体通过参数开启） | `swift rl --rl_type grpo` | [DeepSeekMath](https://arxiv.org/abs/2402.03300) | ✅ |
| [RFT](https://github.com/modelscope/ms-swift/tree/main/examples/v5/rl/rft) | `swift rl --rl_type rft` | [RFT](https://arxiv.org/abs/2308.01825) | ✅ |
| [GKD](https://github.com/modelscope/ms-swift/tree/main/examples/v5/rl/gkd) | `swift rl --rl_type gkd` | [GKD](https://arxiv.org/abs/2306.13649) | ✅ |
| [OPSD](https://github.com/modelscope/ms-swift/tree/main/examples/v5/rl/opsd) | `swift rl --rl_type opsd` | [OPSD](https://arxiv.org/abs/2601.18734) | ✅ |
| [MOPD](https://github.com/modelscope/ms-swift/tree/main/examples/v5/rl/mopd) | `swift rl --rl_type mopd` | [MOPD](https://arxiv.org/abs/2606.30406) | ✅ |
| [Agentic RL](https://github.com/modelscope/ms-swift/tree/main/examples/v5/rl/agentic)（多轮工具，沙箱，外部 harness） | `swift rl --rl_type grpo --tools ... --max_turns N` | — | ✅ |

非训练功能：

| 功能 | 命令 | 示例 |
| --- | --- | --- |
| 推理（交互 / 批量，含 embedding、reranker、奖励模型等任务头） | `swift infer` | [infer](https://github.com/modelscope/ms-swift/tree/main/examples/v5/infer) |
| 合并 LoRA | `swift merge` | [merge](https://github.com/modelscope/ms-swift/tree/main/examples/v5/export/merge) |
| 部署 OpenAI 兼容接口（vLLM / SGLang 等） | `swift deploy` | [deploy](https://github.com/modelscope/ms-swift/tree/main/examples/v5/deploy) |
| 导出与量化（GPTQ / AWQ / FP8 等） | `swift export` | [export](https://github.com/modelscope/ms-swift/tree/main/examples/v5/export) |
| 评测 | `swift eval` | [eval](https://github.com/modelscope/ms-swift/tree/main/examples/v5/eval) |

预训练（Ray 管理 8 卡；`--mode ray` 下 `--nproc_per_node` 是训练进程数，不设置 `NPROC_PER_NODE`）：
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

微调：
```shell
CUDA_VISIBLE_DEVICES=0 swift sft \
    --model Qwen/Qwen3.5-4B \
    --dataset AI-ModelScope/alpaca-gpt4-data-en \
    --tuner lora \
    --output_dir output \
    ...
```

torchrun 数据并行（显式 `--mode local` 退出 ray 默认；设置 `NPROC_PER_NODE` 后命令以 torchrun 重新启动）：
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

多机训练先在每个节点 `ray start --head` / `ray start --address=<head_ip>:6379` 组成集群，再在任意节点执行同一条 `--mode ray` 命令，`--nproc_per_node` 填所有节点的进程总数；torchrun 形式通过 `NNODES`、`NODE_RANK` 与 `MASTER_ADDR` 启动。unsloth 后端用于单卡 LoRA 微调的显存与速度优化：`swift sft --backend unsloth ...`。

Megatron 后端（Megatron 是同一命令的后端，TP / PP / CP / EP / VPP 通过 `--parallel_spec` 指定）：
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

### 强化学习

GRPO，分离式 vLLM 采样（GPU 0 训练，GPU 1 采样）：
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

GPU 0 运行训练器，GPU 1 运行 vLLM 采样器（`--sampler_mode colocate` 时两者共享 GPU 并按阶段调度）；`--generation_batch_size 8` 每轮读取 8 条 prompt，`--num_generations 8` 每条 prompt 采样 8 条回复并在组内归一化得到 advantage；`--orm accuracy` 以答案匹配结果作为奖励，`--beta 0.04` 为 KL 惩罚系数。多轮工具调用、沙箱与外部 agent harness 见 [Agentic RL 示例](https://github.com/modelscope/ms-swift/tree/main/examples/v5/rl/agentic)。

偏好对齐：
```shell
CUDA_VISIBLE_DEVICES=0 swift rl \
    --rl_type dpo \
    --model Qwen/Qwen3.5-4B \
    --dataset hjh0119/shareAI-Llama3-DPO-zh-en-emoji \
    --tuner lora \
    --output_dir output \
    ...
```

### 远程训练

由 [twinkle-server](https://github.com/modelscope/ms-swift/tree/main/examples/v5/server) 持有模型，采样器与存储（自建，或使用 [ModelScope](https://modelscope.github.io/twinkle-web/zh/docs/5.0.0.dev/services/modelscope/) 与 [Tinker](https://modelscope.github.io/twinkle-web/zh/docs/5.0.0.dev/services/tinker/) 的托管服务），同一条命令即可远程运行：driver 留在本地，客户端无需 GPU。

```shell
swift sft \
    --mode remote \
    --server_base_url http://127.0.0.1:8000 \
    --model Qwen/Qwen3.5-4B \
    --dataset 'swift/self-cognition#600' \
    --tuner lora \
    --output_dir output/remote-sft
```

自建服务时，在有 GPU 的机器上安装并启动 twinkle-server，模型与采样引擎由 YAML 配置描述：
```shell
pip install twinkle-server ms-swift
# 终端 1：两张 GPU（模型与采样器各一张）
CUDA_VISIBLE_DEVICES=0,1 ray start --head --num-gpus=2
# TWINKLE_WORKER_SETUP_HOOK 把 swift 的模板注册进 twinkle-server；完整配置见 examples/v5/server/server_config.yaml
TWINKLE_WORKER_SETUP_HOOK=swift.dev.builder.server_plugin:register twinkle-server launch --config server_config.yaml
# 终端 2：不写代码时用命令行 --mode remote，写代码时用 twinkle-client
pip install twinkle-client ms-swift
```
客户端进程只执行数据读取、模板编码与训练循环编排，`forward_backward`、`clip_grad_and_step`、`save` 与 `sample` 都是 HTTP 调用。服务端配置、客户端 API 与 Tinker 兼容语法见[服务端与客户端](https://modelscope.github.io/twinkle-web/zh/docs/5.0.0.dev/interfaces/server-client/)。

### 推理
```shell
# --eval_human true 进入交互式对话；批量推理时改用 --dataset
CUDA_VISIBLE_DEVICES=0 swift infer \
    --model Qwen/Qwen3.5-4B \
    --eval_human true \
    --sampler transformers \
    --max_new_tokens 2048
```

### 部署
```shell
CUDA_VISIBLE_DEVICES=0 swift deploy \
    --model Qwen/Qwen3.5-4B \
    --sampler vllm
```

### 评测
```shell
CUDA_VISIBLE_DEVICES=0 swift eval \
    --model Qwen/Qwen3.5-4B \
    --sampler sglang \
    --eval_dataset ARC_c
```

### 量化
```shell
CUDA_VISIBLE_DEVICES=0 swift export \
    --model Qwen/Qwen3.5-4B \
    --quant_method fp8 \
    --dataset AI-ModelScope/alpaca-gpt4-data-zh \
    --output_dir Qwen3.5-4B-FP8
```

### 推送模型
```shell
swift export \
    --model <model-path> \
    --push_to_hub true \
    --hub_model_id '<model-id>' \
    --hub_token '<sdk-token>'
```

## 🏛 License

本框架遵循 [Apache License (Version 2.0)](https://github.com/modelscope/ms-swift/blob/master/LICENSE) 许可证。模型与数据集请参考其原始资源页面并遵循对应许可证。

## 📎 引用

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
