<p align="center">
    <img src="asset/banner.png" alt="SWIFT 项目横幅"/>
</p>

<p align="center">
<b>纯文本与多模态模型的微调、对齐与部署框架</b>
<br>
<sub>Scalable lightWeight Infrastructure for Fine-Tuning</sub>
</p>

<p align="center">
<a href="https://modelscope.cn/home">魔搭社区官网</a>
<br>
        中文&nbsp ｜ &nbsp<a href="README.md">English</a>&nbsp
</p>

<p align="center">
<a href="https://github.com/modelscope/ms-swift/stargazers"><img src="https://img.shields.io/github/stars/modelscope/ms-swift?style=flat&color=55EB99"></a>
<a href="pyproject.toml"><img src="https://img.shields.io/badge/language-Python-3776AB.svg"></a>
<img src="https://img.shields.io/badge/backend-PyTorch-orange.svg">
<a href="https://github.com/modelscope/modelscope/"><img src="https://img.shields.io/badge/modelscope-%E2%89%A51.34-5D91D4.svg"></a>
<a href="https://pypi.org/project/ms-swift/"><img src="https://badge.fury.io/py/ms-swift.svg"></a>
<a href="https://github.com/modelscope/ms-swift/blob/main/LICENSE"><img src="https://img.shields.io/github/license/modelscope/ms-swift"></a>
<a href="https://pepy.tech/project/ms-swift"><img src="https://pepy.tech/badge/ms-swift"></a>
<a href="https://github.com/modelscope/ms-swift/pulls"><img src="https://img.shields.io/badge/PR-welcome-55EB99.svg"></a>
</p>

<p align="center">
<a href="https://trendshift.io/repositories/11937" target="_blank"><img src="https://trendshift.io/api/badge/repositories/11937" alt="modelscope/ms-swift | Trendshift" style="width: 250px; height: 55px;" width="250" height="55"/></a>
</p>

<p align="center">
        <a href="https://arxiv.org/abs/2408.05517">论文</a> &nbsp ｜ &nbsp <a href="https://modelscope.github.io/ms-swift-space/zh/">Swift 5 文档</a> &nbsp ｜ &nbsp <a href="https://swift.readthedocs.io/zh-cn/latest/">Swift 4 文档</a> &nbsp
</p>

<p align="center">
        <a href="#-简介">特性</a> &nbsp • &nbsp <a href="#-快速开始">快速开始</a> &nbsp • &nbsp <a href="#-文档索引">文档索引</a> &nbsp • &nbsp <a href="#-如何使用">如何使用</a> &nbsp • &nbsp <a href="#-新闻">新闻</a>
</p>

## 📝 简介

**ms-swift** 是魔搭社区（ModelScope）提供的纯文本与多模态模型训练框架。支持 **600+ 纯文本模型** 与 **400+ 多模态模型**，包括 Qwen3.5、Qwen3-VL、DeepSeek-V4、InternLM3、GLM4.5、Kimi-K3 和 Llama4。各模型的支持情况见[模型与数据集列表](https://modelscope.github.io/ms-swift-space/zh/docs/latest/get-started/models-and-datasets/)。

- **使用内置或自定义数据。** 150+ 数据集覆盖预训练、微调、对齐、多模态与 Agentic 任务。自定义数据按[文档格式](https://modelscope.github.io/ms-swift-space/zh/docs/latest/interfaces/custom-dataset/)组织。
- **通过命令行配置分布式训练。** 用 `--backend` 选择 transformers 或 Megatron 后端，`--mode` 选择运行方式。Megatron 的 TP / PP / CP / EP / VPP 并行也通过同一套训练命令配置。
- **编写自定义训练循环。** `swift.dev` 提供 `ModelConfig`、`TrainConfig`、`RolloutConfig` 等配置类，以及用于组装模型、loss、reward 和采样器的 builder。
- **本地没有 GPU 也能训练。** `--mode remote` 连接 twinkle-server，模型和采样器在服务端运行，driver 留在本地。可自建服务，或使用 ModelScope、Tinker 服务；可用模型和资源取决于服务配置。
- **运行在线 RL 与蒸馏。** 支持 GRPO 及其变体（DAPO / GSPO / CISPO / CHORD / DRO）、PPO、RFT 和 GKD，并提供异步采样、delta 权重同步与采样器自适应扩缩容。GKD 通过同一 recipe 覆盖全词表/model teacher、top-k/sampler teacher、privileged view 与多教师路由。Agentic RL 可通过插件接入多轮工具调用、沙箱（AgentENV / OpenEnv / 本地工作区）和外部 agent harness。
- **训练偏好与打分模型。** DPO / ORPO / SimPO / KTO / CPO / RM 用于偏好学习；SFT 还支持 Embedding、Reranker、生成式 Reranker、序列分类与决策打分。
- **评测和部署 checkpoint。** 支持 vLLM / SGLang / transformers 采样、OpenAI 兼容接口部署、EvalScope / OpenCompass 评测、GPTQ / AWQ / FP8 / BNB 量化导出，以及向 ModelScope 或 Hugging Face 推送权重。[TrainBench](#trainbenchwebui) 提供训练管理、AutoResearch 与拖拽式工作流编排。

硬件支持包括 NVIDIA GPU、AMD GPU、昇腾 NPU、昆仑芯 XPU、沐曦 GPU、摩尔线程 GPU、Apple MPS 与 CPU。兼容性与配置见[硬件平台指南](https://modelscope.github.io/ms-swift-space/zh/docs/latest/platforms/)。

## 🚀 快速开始

先安装与硬件匹配的 PyTorch，环境配置见[安装文档](https://modelscope.github.io/ms-swift-space/zh/docs/latest/get-started/installation/)。下面的命令行示例使用一张 NVIDIA GPU。

```shell
pip install 'ms-swift>5.0.0-dev'
```

### 我该用哪套 CLI？

ms-swift 5 在同一个安装包中提供两套 CLI。v4 仍是已有训练脚本的稳定选择，v5 是新特性的主要开发线。未设置 `USE_SWIFT_V5=1` 时，`swift` 仍运行 v4，因此既有 4.x 脚本和 CI 无需修改即可继续使用。

| 如果你的情况是 … | CLI | 操作 |
| --- | --- | --- |
| 已有可正常运行的 4.x 脚本或 CI，不想改动参数 | v4 | 无需操作（默认） |
| 依赖 `swift rollout`、v4 的 server 模式 RL（v5 已移除），或独立的 `megatron pt/sft/rl` 入口 | v4 | 无需操作（默认） |
| 需要一套 CLI 覆盖 transformers / Megatron 与 local / Ray / remote，或需要 Agentic RL、`swift.dev`、TrainBench | v5 | `USE_SWIFT_V5=1` |
| 正在编写没有 4.x 约束的新脚本 | v5 | `USE_SWIFT_V5=1` |

没有 4.x 包袱就用 v5；已有可正常运行的 4.x 脚本就留在 v4（示例见 [examples/v4](examples/v4/README.md)），需要新特性时再按迁移指南切换。

命令与参数对应关系：[迁移指南](https://modelscope.github.io/ms-swift-space/zh/docs/latest/get-started/migration/) ｜ v5 文档：[Swift 5](https://modelscope.github.io/ms-swift-space/zh/) ｜ v4 文档：[Swift 4](https://swift.readthedocs.io/zh-cn/latest/)

### 命令行（推荐）

使用内置自我认知数据集，对 Qwen3.5-4B 做 LoRA 微调：

```shell
USE_SWIFT_V5=1 \
CUDA_VISIBLE_DEVICES=0 \
swift sft \
    --model Qwen/Qwen3.5-4B \
    --dataset 'swift/self-cognition#600' \
    --tuner lora \
    --gradient_accumulation_steps 8 \
    --learning_rate 1e-4 \
    --max_length 2048 \
    --output_dir output/sft
```

默认从 ModelScope 下载模型和数据集，使用 Hugging Face 时设置 `--use_hf true`。自定义数据使用 `--dataset <path>`，格式见[数据集指南](https://modelscope.github.io/ms-swift-space/zh/docs/latest/interfaces/custom-dataset/)。

训练完成后，将 `<run_name>` 替换为日志中的实验名，使用保存的 adapter 对话：

```shell
USE_SWIFT_V5=1 \
CUDA_VISIBLE_DEVICES=0 \
swift infer \
    --adapters 'output/sft/<run_name>/checkpoint-final' \
    --eval_human true
```

<details>
<summary>仍在使用 4.x？</summary>

既有脚本请使用 [v4 示例](examples/v4/README.md)，命令与参数迁移请参考[迁移指南](https://modelscope.github.io/ms-swift-space/zh/docs/latest/get-started/migration/)。这条命令需要显式选择 v4：

```shell
USE_SWIFT_V5=0 \
swift sft \
    --model Qwen/Qwen3.5-4B \
    --tuner_type lora \
    --output_dir output/sft
```

[Deletion Tuning](docs/v4/source/Instruction/Use-tuners.md#deletion-tuning) 演示如何在 v4 中通过外部插件进行 SFT 和 GRPO 训练。

</details>

按任务选择入口：

| 方式 | 入口 | 适用场景 |
| --- | --- | --- |
| 命令行 | `swift pt / sft / rl / infer / deploy / eval / export / merge` | 固定流程的训练、推理与部署；参数对应配置字段 |
| Python API（v5） | `swift.dev` 中的配置类与 builder | 自定义训练循环、loss 与 reward |
| [TrainBench](#trainbenchwebui)（v5） | `trainbench` | 查看训练日志与曲线、运行 AutoResearch 实验，或在画布上连接工作流任务 |
| [远程训练](#远程训练)（v5） | `--mode remote` 或 `twinkle-client` | 本地无 GPU，连接 twinkle-server 或托管服务 |

本地没有 GPU 时，可通过[远程训练](#远程训练)连接已配置的服务端或服务账号。

### TrainBench（WebUI）

TrainBench 是 ms-swift 与 twinkle 的 Web 工作台，可管理训练任务、查看日志与曲线、运行 AutoResearch 实验，并在画布上连接工作流任务。详见 [TrainBench 快速启动](https://modelscope.github.io/ms-swift-space/zh/webui/quick-start/)。

```shell
npm install -g @modelscope/trainbench
trainbench
```

[![AutoResearch 流程演示](docs/v5/assets/trainbench-autoresearch-poster.png)](docs/v5/assets/trainbench-autoresearch.mp4)

支持大模型 AutoResearch 能力，我们提供了适配 ms-swift 和大模型 research 的工具，训练耗时更短。

使用 AutoResearch 时，你设定目标和指标，agent 迭代数据与训练方案，并记录每次实验。演示视频省略了等待训练的时间，评测条件见[基准测试协议](https://modelscope.github.io/ms-swift-space/zh/webui/benchmarks/)。

### 使用 Python

使用 `swift.dev` 的 Config 对象和 recipe 入口在 Python 中组织训练。直接 import `swift.dev` 始终使用 v5，无需设置 `USE_SWIFT_V5` 环境变量。GKD、GRPO 等变体见[功能脚手架](docs/v5/source_zh/get-started/scaffolds.mdx)。

```python
from swift.dev.config import (
    CheckpointConfig,
    DatasetConfig,
    DistributedConfig,
    ModelConfig,
    TemplateConfig,
    TrainConfig,
    TunerConfig,
)
from swift.dev.recipe.sft import run_sft

run_sft(
    model_config=ModelConfig(model='Qwen/Qwen3.5-4B', torch_dtype='bfloat16'),
    template_config=TemplateConfig(max_length=2048),
    dataset_config=DatasetConfig(dataset=['swift/self-cognition#600'], split_dataset_ratio=0),
    train_config=TrainConfig(
        num_train_epochs=3,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=1e-4,
    ),
    distributed_config=DistributedConfig(mode='ray', parallel_spec='dp1'),
    checkpoint_config=CheckpointConfig(output_dir='output/sft', save_steps=100, save_total_limit=2),
    tuner_config=TunerConfig(tuner='lora', lora_rank=8, lora_alpha=32, target_modules=['all-linear']),
)
```

更多 recipe（GKD / GRPO teacher / RFT）见 `examples/v5/rl/`。

---

如果 ms-swift 对你有帮助，欢迎[点个 Star](https://github.com/modelscope/ms-swift)，让更多人找到这个项目。

## 📚 文档索引

| 主题 | 文档 |
| --- | --- |
| 环境、可选依赖与容器 | [安装](https://modelscope.github.io/ms-swift-space/zh/docs/latest/get-started/installation/)、[Docker](https://modelscope.github.io/ms-swift-space/zh/docs/latest/get-started/docker/)、[硬件平台](https://modelscope.github.io/ms-swift-space/zh/docs/latest/platforms/) |
| 模型与数据集 | [支持的模型与数据集](https://modelscope.github.io/ms-swift-space/zh/docs/latest/get-started/models-and-datasets/) |
| 命令行与分布式训练 | [命令与参数](https://modelscope.github.io/ms-swift-space/zh/docs/latest/interfaces/cli/) |
| Swift 4 → Swift 5 | [迁移指南](https://modelscope.github.io/ms-swift-space/zh/docs/latest/get-started/migration/) |
| 自定义数据与扩展 | [数据集格式](https://modelscope.github.io/ms-swift-space/zh/docs/latest/interfaces/custom-dataset/)、[插件](https://modelscope.github.io/ms-swift-space/zh/docs/latest/interfaces/plugins/) |
| Python API 与架构 | [组件与 MP 分离](https://modelscope.github.io/ms-swift-space/zh/docs/latest/interfaces/mp-separation/) |
| 远程训练 | [服务端与客户端](https://modelscope.github.io/ms-swift-space/zh/docs/latest/interfaces/server-client/)、[ModelScope](https://modelscope.github.io/ms-swift-space/zh/services/modelscope/)、[Tinker](https://modelscope.github.io/ms-swift-space/zh/services/tinker/) |
| TrainBench | [快速启动](https://modelscope.github.io/ms-swift-space/zh/webui/quick-start/)、[AutoResearch 基准测试](https://modelscope.github.io/ms-swift-space/zh/webui/benchmarks/) |
| 性能 | [基准测试与训练回归](https://modelscope.github.io/ms-swift-space/zh/docs/latest/get-started/performance/) |

## 🎉 新闻
- 🔥 2026.12.09: **ms-swift 5.0** 正式发布：transformers 与 Megatron 后端、local / Ray / remote 三种运行方式共用一套命令行，新增 `swift.dev` 代码 API，支持沙箱与外部 harness 的 Agentic RL，基于 twinkle-server 的远程训练（ModelScope 与 Tinker 提供托管服务），以及全新 TrainBench WebUI。发布说明请参考[这里](https://github.com/modelscope/ms-swift/releases/tag/v5.0.0)。见[迁移指南](https://modelscope.github.io/ms-swift-space/zh/docs/latest/get-started/migration/)。
- 🔥 2026.12.04: Day-0 支持 [Qwen4-35B-A3B](https://modelscope.cn/models/Qwen/Qwen4-35B-A3B)，训练示例参考 [SFT 示例（v4）](examples/v4/models/qwen4_moe)；[v5 示例](examples/v5/models/qwen4_moe) 仅供参考，尚未完成端到端验证。
- 🔥 2026.11.18: 支持 [Hy4-flash](https://modelscope.cn/models/Tencent-Hunyuan/Hy4-flash) 训练，基于腾讯混元团队提供的官方 ms-swift 插件，感谢混元团队的 Day-0 支持。训练示例参考 [SFT 示例（v4）](examples/v4/models/hy4_flash)；[v5 示例](examples/v5/models/hy4_flash) 从 v4 迁移，尚未在 v5 完成端到端验证。

<details><summary>更多版本</summary>

- 🔥 2026.10.29: Day-0 支持 [NVIDIA-Nemotron-3.5-Transcribe](https://modelscope.cn/models/nv-community/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B)，训练示例参考 [SFT示例](examples/v4/models/nemotron_transcribe)。
- 🔥 2026.10.22: 支持 [EntroPack](https://github.com/modelscope/entropack) 灵活码率模型量化，可根据显存预算精细控制模型码率，支持 Transformers 推理和 LoRA 训练。参考[最佳实践](docs/v4/source/BestPractices/Flexble-Quantization-With-Entropack.md)和 [QLoRA 示例](examples/v4/train/qlora/entropack.sh)。
- 🔥 2026.10.19: 支持 [EmbeddingGemma-2](https://www.modelscope.cn/models/google/embeddinggemma-2)（740M，多模态嵌入模型，支持文本/图像/视频/音频统一向量空间），支持 infonce loss 微调。
- 🔥 2026.10.15: Day-0 支持 [NVIDIA-Nemotron-3.5-Super-VL-120B-A12B](https://www.modelscope.cn/models/nv-community/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16)，训练示例参考 [SFT示例](examples/v4/models/nemotron_super_vl)。
- 🔥 2026.10.13: 支持Decision模型（类型化决策System-1打分模型）的训练与推理，使用 `--task_type decision`，通过单次前向传播输出每个问题选项集上的校准概率。
- 🔥 2026.10.01: 支持 [Xing4.0-29B-A4B](https://www.modelscope.cn/models/XingChen-AGI/Xing4.0-29B-A4B)：transformers 后端的训练与推理，支持单/多卡（DDP 与 DeepSpeed ZeRO-3）的 LoRA 与全参数 SFT，以及 grouped_mm 专家加速（~3.7x），示例参考 [这里](examples/v4/models/xing4_0)。
- 🔥 2026.09.21: 支持 [DeepSeek-V4.1-Flash](https://www.modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash)：Megatron-SWIFT 全参数训练（SFT 与 GRPO）以及 vLLM 推理，示例参考 [这里](examples/v4/models/deepseek_v41)。
- 🔥 2026.09.01: 支持腾讯混元多模态嵌入模型 [WeMM-Embedding](https://www.modelscope.cn/models/Tencent-Hunyuan/WeMM-Embedding-2B)（2B/4B/9B）的推理与训练，支持图文混合输入的向量表征，训练示例参考 [embedding 示例](examples/v4/train/embedding)。
- 🔥 2026-08-26：Day-0 支持 [Qwen3.8-Flash-Next](https://www.modelscope.cn/models/Qwen/Qwen3.8-Flash-Next)，训练示例请参考 [SFT 示例](examples/v4/models/qwen4_exp)。
- 🎁 2026.08.21: 支持OpenMOSS多模态模型 [MOSS-VL-Instruct-0708](https://modelscope.cn/models/openmoss/MOSS-VL-Instruct-0708)的推理与训练，支持LoRA与全参数微调，覆盖单图/多图、单视频/多视频及混合模态场景。
- 🎁 2026.08.11: 支持多模态模型[Muse-Glimmer-30B](https://modelscope.cn/models/meta-models/Muse-Glimmer-30B)的推理与训练，Megatron-SWIFT同步支持。
- 🎁 2026.07.22: 支持moonshotai多模态模型[Kimi-K3](https://modelscope.cn/models/moonshotai/Kimi-K3)的推理，包含XTML对话模板、思考通道（`reasoning_effort`）与工具调用（`--agent_template kimi_k3`）。
- 🎁 2026.06.10: Megatron-Ray支持GRPO和GKD训练，查看[文档](docs/v4/source/Instruction/Ray.md)和[示例](examples/v4/ray)。
- 🎁 2026.03.03: **ms-swift v4.0**大版本正式发布，release note参考[这里](https://github.com/modelscope/ms-swift/releases/tag/v4.0.0)，您的建议可以在[这个issue](https://github.com/modelscope/ms-swift/issues/7250)中反馈给我们，感谢您的支持。

</details>

<details><summary>历史版本</summary>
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
- 🎁 2025.03.15: 支持纯文本和多模态模型的embedding模型的微调，请查看[训练脚本](examples/v4/train/embedding)。
- 🎁 2025.03.05: 支持GRPO的hybrid模式，4GPU(4*80G)训练72B模型的脚本参考[这里](examples/v4/train/grpo/internal/vllm_72b_4gpu.sh)。同时支持vllm的tensor并行，训练脚本参考[这里](examples/v4/train/grpo/internal)。
- 🎁 2025.02.21: GRPO算法支持使用LMDeploy，训练脚本参考[这里](examples/v4/train/grpo/internal/full_lmdeploy.sh)。此外测试了GRPO算法的性能，使用一些tricks使训练速度提高到300%。WanDB表格请查看[这里](https://wandb.ai/tastelikefeet/grpo_perf_test?nw=nwuseryuzezyz)。
- 🎁 2025.02.21: 支持`swift sample`命令。强化微调脚本参考[这里](docs/v4/source/Instruction/Reinforced-Fine-tuning.md)，大模型API蒸馏采样脚本参考[这里](examples/v4/sampler/distill/distill.sh)。
- 🔥 2025.02.12: 支持GRPO (Group Relative Policy Optimization) 训练算法，文档参考[这里](docs/v4/source/Instruction/GRPO/GetStarted/GRPO.md)。
- 🎁 2024.12.04: **ms-swift3.0**大版本更新。请查看[发布说明和更改](https://github.com/modelscope/ms-swift/releases/tag/v3.0.0)。
- 🎉 2024.08.12: ms-swift论文已经发布到arXiv上，可以点击[这里](https://arxiv.org/abs/2408.05517)阅读。
- 🔥 2024.08.05: 支持使用[evalscope](https://github.com/modelscope/evalscope/)作为后端进行大模型和多模态模型的评测。
- 🔥 2024.07.29: 支持使用[vllm](https://github.com/vllm-project/vllm), [lmdeploy](https://github.com/InternLM/lmdeploy)对大模型和多模态大模型进行推理加速，在infer/deploy/eval时额外指定`--infer_backend vllm/lmdeploy`即可。
- 🔥 2024.07.24: 支持对多模态大模型进行人类偏好对齐训练，包括DPO/ORPO/SimPO/CPO/KTO/RM/PPO。
- 🔥 2024.02.01: 支持Agent训练！训练算法源自这篇[论文](https://arxiv.org/pdf/2309.00986.pdf)。
</details>

## 🧩 组件与数据流

![Agentic 训练的组件与数据流：Ray 与训练服务](docs/v5/assets/agentic-rollout-flow.zh.gif)

StreamingDriver 逐样本调度多轮采样与沙箱交互。采样集群可在训练过程中动态扩缩容，调整 rollout 并发容量。详见 [Agentic 训练](https://modelscope.github.io/ms-swift-space/zh/docs/latest/algorithms/agentic/)。

## ✨ 如何使用

下面的表格与命令模板涵盖训练、推理、部署和导出。每条命令都以 `USE_SWIFT_V5=1` 开头，无需执行 `export`。将模型与数据集 ID 替换为受支持的资源，并在 `...` 处补充任务参数。完整脚本见 [examples/v5](https://github.com/modelscope/ms-swift/tree/main/examples/v5) 与 [Swift 5 文档](https://modelscope.github.io/ms-swift-space/zh/)。

v5 和 v4 的 GPU/NPU 采集配置见[训练性能采集](docs/v5/source_zh/interfaces/profiling.mdx)。

### 训练

按下表选择训练方法。后端、并行与启动选项见[命令行指南](https://modelscope.github.io/ms-swift-space/zh/docs/latest/interfaces/cli/)。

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
| [Agentic RL](https://github.com/modelscope/ms-swift/tree/main/examples/v5/rl/agentic)（多轮工具，沙箱，外部 harness） | `swift rl --rl_type grpo --tools ... --max_turns N` | — | ✅ |

非训练功能：

| 功能 | 命令 | 示例 |
| --- | --- | --- |
| 推理（交互 / 批量，含 embedding、reranker、奖励模型等任务头） | `swift infer` | [infer](https://github.com/modelscope/ms-swift/tree/main/examples/v5/infer) |
| 合并 LoRA | `swift merge` | [merge](https://github.com/modelscope/ms-swift/tree/main/examples/v5/export/merge) |
| 部署 OpenAI 兼容接口（vLLM / SGLang 等） | `swift deploy` | [deploy](https://github.com/modelscope/ms-swift/tree/main/examples/v5/deploy) |
| 导出与量化（GPTQ / AWQ / FP8 等） | `swift export` | [export](https://github.com/modelscope/ms-swift/tree/main/examples/v5/export) |
| 评测 | `swift eval` | [eval](https://github.com/modelscope/ms-swift/tree/main/examples/v5/eval) |

使用 Ray 在 8 张 GPU 上预训练：
```shell
# 8*A100
USE_SWIFT_V5=1 \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
swift pt \
    --mode ray \
    --parallel_spec dp8 \
    --model Qwen/Qwen3.5-4B-Base \
    --dataset swift/chinese-c4 \
    --streaming true \
    --tuner full \
    --output_dir output \
    --max_steps 10000 \
    ...
```

使用 torchrun 做数据并行 SFT：
```shell
USE_SWIFT_V5=1 \
NPROC_PER_NODE=8 \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
swift sft \
    --mode local \
    --parallel_spec dp8 \
    --model Qwen/Qwen3.5-4B \
    --dataset AI-ModelScope/alpaca-gpt4-data-en \
    --output_dir output \
    ...
```

多机配置见[分布式训练参数](https://modelscope.github.io/ms-swift-space/zh/docs/latest/interfaces/cli/)。

使用 Megatron 在 2 张 GPU 上做张量并行 SFT：
```shell
USE_SWIFT_V5=1 \
CUDA_VISIBLE_DEVICES=0,1 \
swift sft \
    --mode ray \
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
USE_SWIFT_V5=1 \
CUDA_VISIBLE_DEVICES=0,1 \
swift rl \
    --rl_type grpo \
    --model Qwen/Qwen3.5-4B \
    --dataset 'AI-MO/NuminaMath-TIR#5000' \
    --parallel_spec dp1 \
    --sampler_parallel_spec dp1 \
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
USE_SWIFT_V5=1 \
CUDA_VISIBLE_DEVICES=0 \
swift rl \
    --rl_type dpo \
    --model Qwen/Qwen3.5-4B \
    --dataset hjh0119/shareAI-Llama3-DPO-zh-en-emoji \
    --tuner lora \
    --output_dir output \
    ...
```

### 远程训练

连接已配置的 twinkle-server，并将 `--server_base_url` 替换为服务地址。客户端无需 GPU。

```shell
USE_SWIFT_V5=1 \
swift sft \
    --mode remote \
    --server_base_url http://127.0.0.1:8000 \
    --model Qwen/Qwen3.5-4B \
    --dataset 'swift/self-cognition#600' \
    --tuner lora \
    --output_dir output/remote-sft
```

自建服务和托管服务接入见[服务端与客户端](https://modelscope.github.io/ms-swift-space/zh/docs/latest/interfaces/server-client/)。

ModelScope 托管服务当前部署的基座模型如下：训练后端为 **Megatron** 或 **Transformers**（逐行标注），采样后端为 **vLLM**，长度单位为 token；列表以能力查询返回的为准。

| 模型 | 训练 | 训练最大长度 | 采样 | 采样最大长度 | 支持的任务类型 |
| --- | --- | --- | --- | --- | --- |
| `Qwen/Qwen3.8-27B` | Megatron · 常驻 | 32,768 | vLLM · 常驻 | 32,768 | `causal_lm`（生成式）、`decision`、`seq_cls`、`reranker`、`embedding` |
| `Qwen/Qwen4-35B-A3B` | Megatron · 常驻 | 16,384 | vLLM · 常驻 | 16,384 | `causal_lm`（生成式）、`decision`、`seq_cls`、`reranker`、`embedding` |
| `Qwen/Qwen3.5-4B` | Megatron · 按需 | 4,096 | vLLM · 常驻 | 8,192 | `causal_lm`（生成式）、`decision`、`seq_cls`、`reranker`、`embedding` |
| `Qwen/Qwen3.5-9B` | Megatron · 按需 | 4,096 | — | — | `causal_lm`（生成式）、`decision`、`seq_cls`、`reranker`、`embedding` |
| `Qwen/Qwen3-Embedding-0.6B` | Transformers · 按需 | 2,048 | — | — | `embedding` |
| `Qwen/Qwen3-Reranker-0.6B` | Megatron · 按需 | 2,048 | — | — | `causal_lm` |
| `google/gemma-4-E2B-it` | Transformers · 按需 | 4,096 | — | — | `causal_lm`（生成式）、`decision`、`seq_cls`、`reranker`、`embedding` |
| `google/gemma-4-E4B-it` | Transformers · 按需 | 4,096 | — | — | `causal_lm`（生成式）、`decision`、`seq_cls`、`reranker`、`embedding` |
| `google/gemma-4-12B-it` | Transformers · 按需 | 4,096 | — | — | `causal_lm`（生成式）、`decision`、`seq_cls`、`reranker`、`embedding` |

常驻副本一直在线，按需副本在收到请求后加载；采样列为 `—` 的模型不提供采样服务，不能用于需要服务端采样的训练。`Qwen/Qwen3-Reranker-0.6B` 按 `causal_lm` 部署，该模型是带 yes/no 打分的 causal LM。完整说明见 [ModelScope 服务](https://modelscope.github.io/ms-swift-space/zh/services/modelscope/)。

### 推理
```shell
# --eval_human true 进入交互式对话；批量推理时改用 --dataset
USE_SWIFT_V5=1 \
CUDA_VISIBLE_DEVICES=0 \
swift infer \
    --model Qwen/Qwen3.5-4B \
    --eval_human true \
    --sampler transformers \
    --max_new_tokens 2048
```

### 部署
```shell
USE_SWIFT_V5=1 \
CUDA_VISIBLE_DEVICES=0 \
swift deploy \
    --model Qwen/Qwen3.5-4B \
    --sampler vllm
```

### 评测
```shell
USE_SWIFT_V5=1 \
CUDA_VISIBLE_DEVICES=0 \
swift eval \
    --model Qwen/Qwen3.5-4B \
    --sampler sglang \
    --eval_dataset ARC_c
```

### 量化
```shell
USE_SWIFT_V5=1 \
CUDA_VISIBLE_DEVICES=0 \
swift export \
    --model Qwen/Qwen3.5-4B \
    --quant_method fp8 \
    --dataset AI-ModelScope/alpaca-gpt4-data-zh \
    --output_dir Qwen3.5-4B-FP8
```

### 推送模型
```shell
USE_SWIFT_V5=1 \
swift export \
    --model <model-path> \
    --push_to_hub true \
    --hub_model_id '<model-id>' \
    --hub_token '<sdk-token>'
```

## 🤝 参与贡献

ms-swift 5.0 的开发与维护得益于不同开源技术团队成员组成的**开源协作小组（Open Workshop）**与社区开发者的共同支持，核心参与方包括：
- [ModelScope](https://modelscope.cn/home) 开源社区项目组
- [招商银行](https://www.cmbchina.com/) 开源技术团队
- 各算力硬件团队技术人员

欢迎参与贡献。开发环境、issue 要求与测试流程见 [CONTRIBUTING_CN.md](CONTRIBUTING_CN.md)。AI 辅助贡献还须遵守 [`AGENTS.md`](AGENTS.md)，由贡献者本人审阅改动并提交 PR。

## 💬 社区与支持

使用问题与经验交流可加入 Discord 或微信群；bug 请通过 [GitHub Issues](https://github.com/modelscope/ms-swift/issues)反馈。


[Discord Group](https://discord.gg/yeN59wxjwe)              |  微信群
:-------------------------:|:-------------------------:
<img src="asset/discord_qr.jpg" width="200" height="200">  |  <img src="asset/wechat.png" width="200" height="200">

## 🏛 License

SWIFT 使用 [Apache 2.0](LICENSE) 许可证。模型与数据集各有自己的许可证，使用前请查看原始资源页面。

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
