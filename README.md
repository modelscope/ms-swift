<p align="center">
    <img src="asset/banner.png" alt="SWIFT banner"/>
</p>

<p align="center">
<b>Fine-tune, align and deploy text-only and multimodal models</b>
<br>
<sub>Scalable lightWeight Infrastructure for Fine-Tuning</sub>
</p>

<p align="center">
<a href="https://modelscope.cn/home">ModelScope Community Website</a>
<br>
        <a href="README_CN.md">中文</a> &nbsp ｜ &nbsp English &nbsp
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
        <a href="https://arxiv.org/abs/2408.05517">Paper</a> &nbsp ｜ &nbsp <a href="https://modelscope.github.io/ms-swift-space/en/">Swift 5 Documentation</a> &nbsp ｜ &nbsp <a href="https://swift.readthedocs.io/en/latest/">Swift 4 Documentation</a> &nbsp
</p>

<p align="center">
        <a href="#-introduction">Features</a> &nbsp • &nbsp <a href="#-quick-start">Quick Start</a> &nbsp • &nbsp <a href="#-documentation">Documentation</a> &nbsp • &nbsp <a href="#-usage">Usage</a> &nbsp • &nbsp <a href="#-news">News</a>
</p>

## 📝 Introduction

**ms-swift** is ModelScope's training framework for text-only and multimodal models. It supports **600+ text-only models** and **400+ multimodal models**, including Qwen3.5, Qwen3-VL, DeepSeek-V4, InternLM3, GLM4.5, Kimi-K3 and Llama4. See the [supported models and datasets](https://modelscope.github.io/ms-swift-space/en/docs/latest/get-started/models-and-datasets/) for model-specific support.

- **Use built-in or custom data.** 150+ datasets cover pre-training, fine-tuning, alignment, multimodal and agentic tasks. Custom data uses the [documented formats](https://modelscope.github.io/ms-swift-space/en/docs/latest/interfaces/custom-dataset/).
- **Configure distributed training from the CLI.** Select the transformers or Megatron backend with `--backend` and the execution mode with `--mode`. Megatron parallelism (TP / PP / CP / EP / VPP) is configured through the same training commands.
- **Write custom training loops.** The Python API in `swift.dev` exposes configuration classes such as `ModelConfig`, `TrainConfig` and `RolloutConfig`, plus builders for composing models, losses, rewards and samplers.
- **Train without a local GPU.** `--mode remote` connects to a twinkle-server that runs the model and sampler while the driver stays local. Use a self-hosted server or the ModelScope and Tinker services; available models and resources depend on the service.
- **Run online RL and distillation.** GRPO and its variants (DAPO / GSPO / CISPO / CHORD / DRO), PPO, RFT and GKD support workflows with asynchronous sampling, delta weight sync and adaptive sampler scaling. GKD covers full-vocabulary/model-teacher, top-k/sampler-teacher, privileged-view and multi-teacher routing through one recipe. Agentic RL adds multi-turn tool calls, sandboxes (AgentENV / OpenEnv / local workspace) and external agent harnesses through plugins.
- **Train preference and scoring models.** DPO / ORPO / SimPO / KTO / CPO / RM cover preference learning. SFT also supports embedding, reranker, generative reranker, sequence classification and decision-scoring tasks.
- **Evaluate and serve checkpoints.** Use vLLM / SGLang / transformers for sampling, deploy OpenAI-compatible endpoints, evaluate with EvalScope / OpenCompass, export GPTQ / AWQ / FP8 / BNB quantized models, or push weights to ModelScope or Hugging Face. [TrainBench](#trainbench-webui) provides training management, AutoResearch and drag-and-drop workflow orchestration.

Hardware support includes NVIDIA GPU, AMD GPU, Ascend NPU, Kunlunxin XPU, MetaX GPU, Moore Threads GPU, Apple MPS and CPU. See the [platform guides](https://modelscope.github.io/ms-swift-space/en/docs/latest/platforms/) for compatibility and setup.

## 🚀 Quick Start

First install PyTorch for your hardware; see [Installation](https://modelscope.github.io/ms-swift-space/en/docs/latest/get-started/installation/) for environment setup. The CLI example below uses one NVIDIA GPU.

```shell
pip install 'ms-swift>=5.0.0'
```

Choose an entry point:

| Way | Entry point | Use when |
| --- | --- | --- |
| CLI | `swift pt / sft / rl / infer / deploy / eval / export / merge` | Training, inference and deployment with a fixed flow; flags are config fields |
| Python API | config classes and builders in `swift.dev` | Custom training loops, losses and rewards |
| [TrainBench](#trainbench-webui) | `trainbench` | Monitor training logs and curves, run AutoResearch experiments, or connect tasks on a workflow canvas |
| [Remote training](#remote-training) | `--mode remote` or `twinkle-client` | No local GPU; connect to a twinkle-server or a hosted service |

Without a local GPU, use [Remote Training](#remote-training) with a configured server or service account.

### Command Line Interface (Recommended)

Fine-tune Qwen3.5-4B with LoRA on the built-in self-cognition dataset:

```shell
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

Models and datasets download from ModelScope by default; set `--use_hf true` to use Hugging Face. For custom data, set `--dataset <path>` and follow the [dataset format guide](https://modelscope.github.io/ms-swift-space/en/docs/latest/interfaces/custom-dataset/).

After training, replace `<run_name>` with the experiment name printed in the log and chat with the saved adapter:

```shell
CUDA_VISIBLE_DEVICES=0 \
swift infer \
    --adapters 'output/sft/<run_name>/checkpoint-final' \
    --eval_human true
```

### TrainBench (WebUI)

TrainBench is the web workbench for ms-swift and twinkle. It manages training tasks, displays logs and curves, runs AutoResearch experiments and connects tasks on a workflow canvas. See the [TrainBench quick start](https://modelscope.github.io/ms-swift-space/en/webui/quick-start/).

```shell
npm install -g @modelscope/trainbench
trainbench
```

[![AutoResearch flow demo](docs/v5/assets/trainbench-autoresearch-poster.png)](docs/v5/assets/trainbench-autoresearch.mp4)

Supports LLM AutoResearch. We provide tools adapted to ms-swift and LLM research, with shorter training time.

In AutoResearch, you set the goal and target metric; the agent iterates on data and training plans and records each experiment. The demo omits the wait for training. See the [benchmark protocol](https://modelscope.github.io/ms-swift-space/en/webui/benchmarks/) for evaluation conditions.

### Using Python

Use `swift.dev` Config objects and recipe components to write the training loop directly. The example below assembles a complete on-policy GKD run: load prompts, build the model/sampler/teacher cluster, roll out, score with the teacher, update the policy, publish weights, and save checkpoints.

```python
from swift.dev.builder import build_prompt_dataloader
from swift.dev.builder.optimizer import resolve_max_grad_norm
from swift.dev.config import (
    CheckpointConfig,
    DatasetConfig,
    DistributedConfig,
    LoggingConfig,
    ModelConfig,
    RewardConfig,
    RLConfig,
    RolloutConfig,
    TemplateConfig,
    TrainConfig,
    TunerConfig,
)
from swift.dev.recipe.configs import RecipeConfigs
from swift.dev.recipe.distill.assembly import (
    build_distill_driver,
    distill_group_requests,
    initialize_distill_cluster,
)
from swift.dev.recipe.distill.run_distill import train_distill_rows
from swift.dev.recipe.online import fit_rollout
from swift.dev.recipe.utils import (
    Checkpointer,
    RolloutStepState,
    finalize_rl_resources,
    initialize_rl_devices,
    load_prompt_rows,
    resolve_driver_batch_budget,
    rollout_batch_geometry,
    rollout_component_states,
    write_ckpt_args_json,
)

OUTPUT_DIR = 'output/gkd'


def build_configs() -> RecipeConfigs:
    return RecipeConfigs(
        model=ModelConfig(model='Qwen/Qwen3.5-4B', torch_dtype='bfloat16'),
        template=TemplateConfig(max_length=8192),
        dataset=DatasetConfig(dataset=['AI-ModelScope/alpaca-gpt4-data-zh#256']),
        train=TrainConfig(
            max_steps=2,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=1,
            learning_rate=2e-5,
        ),
        distributed=DistributedConfig(mode='ray', nproc_per_node=2),
        checkpoint=CheckpointConfig(output_dir=OUTPUT_DIR, save_steps=1, save_only_model=True),
        tuner=TunerConfig(tuner='lora', lora_rank=8, lora_alpha=32, target_modules=['all-linear']),
        logging=LoggingConfig(report_to=['tensorboard'], logging_steps=1),
        rl=RLConfig(
            rl_type='gkd',
            teacher_model=['Qwen/Qwen3.5-9B'],
            teacher_backend='model',
            lmbda=1.0,
            beta=0.5,
            num_generations=1,
            max_completion_length=1024,
        ),
        rollout=RolloutConfig(sampler_mode='colocate', vllm_gpu_memory_utilization=0.5),
        reward=RewardConfig(),
    )


def main() -> None:
    configs = build_configs()
    output_dir = configs.checkpoint.output_dir
    prompt_rows = load_prompt_rows(configs.dataset)
    template, resource_plan, auxiliary_meshes = initialize_rl_devices(
        configs,
        output_dir=output_dir,
        prompt_rows=prompt_rows,
        group_requests=lambda: distill_group_requests(configs),
    )
    geometry = rollout_batch_geometry(
        configs,
        resource_plan=resource_plan,
        num_prompts=len(prompt_rows),
        num_generations=configs.rl.num_generations,
        num_iterations=1,
        recipe='gkd',
    )
    cluster = initialize_distill_cluster(
        configs,
        template=template,
        max_steps=geometry.max_steps,
        batch_size=geometry.batch_size,
        resource_plan=resource_plan,
        auxiliary_meshes=auxiliary_meshes,
    )
    dataloader = build_prompt_dataloader(
        prompt_rows,
        system=configs.template.system,
        seed=configs.dataset.data_seed,
        shuffle=configs.dataset.train_dataloader_shuffle,
        batch_size=geometry.generation_batch_size,
    )
    state = RolloutStepState(
        cluster.model,
        configs.train,
        padding_free=configs.template.padding_free,
        dp_balance=configs.train.dp_balance,
        gradient_accumulation_steps=configs.train.gradient_accumulation_steps,
        max_steps=geometry.max_steps,
        max_grad_norm=resolve_max_grad_norm(configs.train),
        logging_config=configs.logging,
        output_dir=output_dir,
        save_steps=configs.checkpoint.save_steps,
    )
    driver = build_distill_driver(
        configs,
        cluster=cluster,
        prompt_dataloader=dataloader,
        batch_size=geometry.batch_size,
        num_train_epochs=geometry.epochs,
        max_steps=resolve_driver_batch_budget(
            geometry.max_steps,
            geometry.steps_per_batch,
            resume_driver_state=None,
            global_step=0,
            batch_size=geometry.batch_size,
        ),
    )
    checkpointer = Checkpointer(
        cluster.model,
        state,
        configs.checkpoint,
        configs.dataset,
        configs.distributed,
        configs.tuner,
        output_dir=output_dir,
        component_states=lambda: rollout_component_states(
            driver,
            cluster.engine,
            trained_rows=geometry.trained_rows(state.global_step),
            final_driver_state=state.final_driver_state,
        ),
        args_writer=lambda path: write_ckpt_args_json(
            path,
            None,
            configs.model,
            configs.template,
            configs.tuner,
            dataset_config=configs.dataset,
            task_type=configs.model.task_type,
            rl_config=configs.rl,
        ),
    )
    checkpointer.snapshot_initial_adapter()

    def train_batch(rows, facts):
        lengths = [
            prompt + response
            for prompt, response in zip(
                facts.get('prompt_lengths') or (), facts.get('response_lengths') or ()
            )
        ]
        train_distill_rows(
            cluster,
            state,
            rows,
            lengths,
            True,
            train_batch_size=geometry.train_batch_size,
            topk=configs.rl.gkd_logits_topk,
            sft_alpha=configs.rl.sft_alpha,
            save=checkpointer.save,
        )

    state.handler.on_train_begin()
    try:
        fit_rollout(
            state,
            driver,
            cluster.sampler,
            cluster.engine,
            configs.rollout,
            colocate=cluster.colocate,
            train_batch=train_batch,
        )
        state.handler.on_train_end()
        checkpointer.final()
    finally:
        finalize_rl_resources(
            state,
            resources=cluster,
            remote_run=False,
            driver=driver,
            recipe='GKD',
        )
    print(f'GKD finished: {state.global_step} optimizer steps')


if __name__ == '__main__':
    main()
```

For top-k sampler teachers, privileged views, multi-teacher routing, and GRPO teacher variants, see `examples/v5/rl/gkd/` and `examples/v5/rl/grpo/teacher/`.

---

If you find ms-swift useful, [star the repository](https://github.com/modelscope/ms-swift) to help others discover it.

## 📚 Documentation

| Topic | Guide |
| --- | --- |
| Environment, optional dependencies and containers | [Installation](https://modelscope.github.io/ms-swift-space/en/docs/latest/get-started/installation/), [Docker](https://modelscope.github.io/ms-swift-space/en/docs/latest/get-started/docker/), [Hardware platforms](https://modelscope.github.io/ms-swift-space/en/docs/latest/platforms/) |
| Models and datasets | [Supported models and datasets](https://modelscope.github.io/ms-swift-space/en/docs/latest/get-started/models-and-datasets/) |
| CLI and distributed training | [Commands and parameters](https://modelscope.github.io/ms-swift-space/en/docs/latest/interfaces/cli/) |
| Swift 4 → Swift 5 | [Migration guide](https://modelscope.github.io/ms-swift-space/en/docs/latest/get-started/migration/) |
| Custom data and extensions | [Dataset formats](https://modelscope.github.io/ms-swift-space/en/docs/latest/interfaces/custom-dataset/), [Plugins](https://modelscope.github.io/ms-swift-space/en/docs/latest/interfaces/plugins/) |
| Python API and architecture | [Components and MP separation](https://modelscope.github.io/ms-swift-space/en/docs/latest/interfaces/mp-separation/) |
| Remote training | [Server and client](https://modelscope.github.io/ms-swift-space/en/docs/latest/interfaces/server-client/), [ModelScope](https://modelscope.github.io/ms-swift-space/en/services/modelscope/), [Tinker](https://modelscope.github.io/ms-swift-space/en/services/tinker/) |
| TrainBench | [Quick start](https://modelscope.github.io/ms-swift-space/en/webui/quick-start/), [AutoResearch benchmarks](https://modelscope.github.io/ms-swift-space/en/webui/benchmarks/) |
| Performance | [Benchmarks and regression](https://modelscope.github.io/ms-swift-space/en/docs/latest/get-started/performance/) |

## 🎉 News
- 🔥 2026.12.09: **ms-swift 5.0** is released: one CLI for the transformers and Megatron backends and the local / Ray / remote modes, the `swift.dev` code API, Agentic RL with sandboxes and external harnesses, remote training on twinkle-server (ModelScope and Tinker hosted), and the new TrainBench WebUI. For release notes, please refer to [here](https://github.com/modelscope/ms-swift/releases/tag/v5.0.0). Existing 4.x scripts keep running with `USE_SWIFT_V5=0`; see the [migration guide](https://modelscope.github.io/ms-swift-space/en/docs/latest/get-started/migration/).
- 🔥 2026.12.04: Day-0 Support for [Qwen4-35B-A3B](https://modelscope.cn/models/Qwen/Qwen4-35B-A3B). Refer to the [SFT examples](examples/v4/models/qwen4_moe).
- 🔥 2026.11.18: Support training for [Hy4-flash](https://modelscope.cn/models/Tencent-Hunyuan/Hy4-flash) through the official ms-swift plugin released by the Tencent Hunyuan team. Thanks to the Hunyuan team for the Day-0 support. Refer to the [SFT examples](examples/v4/models/hy4_flash).

<details><summary>More releases</summary>

- 🔥 2026.10.29: Day-0 Support for [NVIDIA-Nemotron-3.5-Transcribe](https://modelscope.cn/models/nv-community/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B), Refer to the [SFT examples](examples/v4/models/nemotron_transcribe).
- 🔥 2026.10.22: Support [EntroPack](https://github.com/modelscope/entropack) flexible bitrate model quantization, enabling fine-grained control of the model's bitrate based on the VRAM budget, with support for Transformers inference and LoRA training. See the [best practices](docs/v4/source_en/BestPractices/Flexble-Quantization-With-Entropack.md) and the [QLoRA example](examples/v4/train/qlora/entropack.sh).
- 🔥 2026.10.19: Support for [EmbeddingGemma-2](https://www.modelscope.cn/models/google/embeddinggemma-2) (740M, multimodal embedding model, unifying text/image/video/audio in a single 768d vector space). Inference and training verified with infonce loss fine-tuning.
- 🔥 2026.10.15: Day-0 Support for [NVIDIA-Nemotron-3.5-Super-VL-120B-A12B](https://www.modelscope.cn/models/nv-community/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16), Refer to the [SFT examples](examples/v4/models/nemotron_super_vl).
- 🔥 2026.10.13: Support for training and inference of decision models (typed-decision System-1 scoring models) via `--task_type decision`, which performs a single forward pass and outputs calibrated probabilities over each question's option set.
- 🔥 2026.10.01: Support for [Xing4.0-29B-A4B](https://www.modelscope.cn/models/XingChen-AGI/Xing4.0-29B-A4B): transformers-backend training and inference, with LoRA & full-parameter SFT on single/multi-GPU (DDP & DeepSpeed ZeRO-3) and grouped_mm expert acceleration (~3.7x). Refer to the [examples](examples/v4/models/xing4_0).
- 🔥 2026.09.21: Support for [DeepSeek-V4.1-Flash](https://www.modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash): Megatron-SWIFT full-parameter training (SFT and GRPO) plus vLLM inference. Refer to the [examples](examples/v4/models/deepseek_v41).
- 🔥 2026.09.01: Support inference and training for the Tencent Hunyuan multimodal embedding model [WeMM-Embedding](https://www.modelscope.cn/models/Tencent-Hunyuan/WeMM-Embedding-2B) (2B/4B/9B), supporting image-text mixed input for vector representation. Refer to [embedding example](examples/v4/train/embedding).
- 🔥 2026.08.26: Day-0 Support for [Qwen3.8-Flash-Next](https://www.modelscope.cn/models/Qwen/Qwen3.8-Flash-Next), refer to the [SFT examples](examples/v5/models/qwen3_8) for training.
- 🎁 2026.08.21: Support inference and training for the OpenMOSS multimodal model [MOSS-VL-Instruct-0708](https://modelscope.cn/models/openmoss/MOSS-VL-Instruct-0708), with LoRA and full-parameter fine-tuning, covering single/multi-image, single/multi-video and mixed-media scenarios.
- 🎁 2026.08.11: Support inference and training for the multimodal model [Muse-Glimmer-30B](https://modelscope.cn/models/meta-models/Muse-Glimmer-30B), with Megatron-SWIFT support as well.
- 🎁 2026.07.22: Support inference for the moonshotai multimodal model [Kimi-K3](https://modelscope.cn/models/moonshotai/Kimi-K3), including the XTML chat template, thinking channel (`reasoning_effort`) and tool calling (`--agent_template kimi_k3`).
- 🎁 2026.06.10: Megatron-Ray now supports GRPO and GKD training. See [docs](./docs/v4/source_en/Instruction/Ray.md) and [examples](examples/v4/ray).
- 🎁 2026.03.03: **ms-swift v4.0** major version is officially released. For release notes, please refer to [here](https://github.com/modelscope/ms-swift/releases/tag/v4.0.0). You can provide your suggestions to us in [this issue](https://github.com/modelscope/ms-swift/issues/7250). Thank you for your support.

</details>

<details><summary>Older releases</summary>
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
- 🎁 2025.03.15: Fine-tuning of embedding models for both pure text and multimodal models is supported. Please check the [training script](examples/v4/train/embedding).
- 🎁 2025.03.05: The hybrid mode for GRPO is supported, with a script for training a 72B model on 4 GPUs (4*80G) available [here](examples/v4/train/grpo/internal/vllm_72b_4gpu.sh). Tensor parallelism with vllm is also supported, with the training script available [here](examples/v4/train/grpo/internal).
- 🎁 2025.02.21: The GRPO algorithm now supports LMDeploy, with the training script available [here](examples/v4/train/grpo/internal/full_lmdeploy.sh). Additionally, the performance of the GRPO algorithm has been tested, achieving a training speed increase of up to 300% using various tricks. Please check the WanDB table [here](https://wandb.ai/tastelikefeet/grpo_perf_test?nw=nwuseryuzezyz).
- 🎁 2025.02.21: The `swift sample` command is now supported. The reinforcement fine-tuning script can be found [here](docs/v4/source_en/Instruction/Reinforced-Fine-tuning.md), and the large model API distillation sampling script is available [here](examples/v4/sampler/distill/distill.sh).
- 🔥 2025.02.12: Support for the GRPO (Group Relative Policy Optimization) training algorithm has been added. Documentation is available [here](docs/v4/source_en/Instruction/GRPO/GetStarted/GRPO.md).
- 🎁 2024.12.04: Major update to **ms-swift 3.0**. Please refer to the [release notes and changes](https://github.com/modelscope/ms-swift/releases/tag/v3.0.0).
- 🎉 2024.08.12: The ms-swift paper has been published on arXiv and can be read [here](https://arxiv.org/abs/2408.05517).
- 🔥 2024.08.05: Support for using [evalscope](https://github.com/modelscope/evalscope/) as a backend for evaluating large models and multimodal models.
- 🔥 2024.07.29: Support for using [vllm](https://github.com/vllm-project/vllm) and [lmdeploy](https://github.com/InternLM/lmdeploy) to accelerate inference for large models and multimodal models. When performing infer/deploy/eval, you can specify `--infer_backend vllm/lmdeploy`.
- 🔥 2024.07.24: Support for human preference alignment training for multimodal large models, including DPO/ORPO/SimPO/CPO/KTO/RM/PPO.
- 🔥 2024.02.01: Support for Agent training! The training algorithm is derived from [this paper](https://arxiv.org/pdf/2309.00986.pdf).
</details>

## 🧩 Components and Data Flow

![Agentic training components and data flow: Ray and remote training service](docs/v5/assets/agentic-rollout-flow.en.gif)

StreamingDriver schedules multi-turn sampling and sandbox interactions per sample. The sampling cluster can resize during training to adjust rollout capacity. See [Agentic training](https://modelscope.github.io/ms-swift-space/en/docs/latest/algorithms/agentic/).

## ✨ Usage

The tables and command templates below cover training, inference, deployment and export. Replace model and dataset IDs with supported resources, and fill in task-specific options where `...` appears. For complete scripts, see [examples/v5](https://github.com/modelscope/ms-swift/tree/main/examples/v5) and the [Swift 5 documentation](https://modelscope.github.io/ms-swift-space/en/).

### Training

Choose a training method below. Backend, parallelism and launch options are covered in the [CLI guide](https://modelscope.github.io/ms-swift-space/en/docs/latest/interfaces/cli/).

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
| [Agentic RL](https://github.com/modelscope/ms-swift/tree/main/examples/v5/rl/agentic) (multi-turn tools, sandboxes, external harnesses) | `swift rl --rl_type grpo --tools ... --max_turns N` | — | ✅ |

Non-training features:

| Feature | Command | Example |
| --- | --- | --- |
| Inference (interactive / batch, including the embedding, reranker and reward-model task heads) | `swift infer` | [infer](https://github.com/modelscope/ms-swift/tree/main/examples/v5/infer) |
| Merge LoRA | `swift merge` | [merge](https://github.com/modelscope/ms-swift/tree/main/examples/v5/export/merge) |
| Deploy an OpenAI-compatible endpoint (vLLM / SGLang etc.) | `swift deploy` | [deploy](https://github.com/modelscope/ms-swift/tree/main/examples/v5/deploy) |
| Export and quantization (GPTQ / AWQ / FP8 etc.) | `swift export` | [export](https://github.com/modelscope/ms-swift/tree/main/examples/v5/export) |
| Evaluation | `swift eval` | [eval](https://github.com/modelscope/ms-swift/tree/main/examples/v5/eval) |

Pre-training on 8 GPUs with Ray:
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

Data-parallel SFT with torchrun:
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

For multi-node setup, see the [distributed training options](https://modelscope.github.io/ms-swift-space/en/docs/latest/interfaces/cli/).

Megatron SFT with tensor parallelism on 2 GPUs:
```shell
CUDA_VISIBLE_DEVICES=0,1 \
swift sft \
    --mode ray \
    --nproc_per_node 2 \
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

Connect to a configured twinkle-server and replace `--server_base_url` with your endpoint. The client does not need a GPU.

```shell
swift sft \
    --mode remote \
    --server_base_url http://127.0.0.1:8000 \
    --model Qwen/Qwen3.5-4B \
    --dataset 'swift/self-cognition#600' \
    --tuner lora \
    --output_dir output/remote-sft
```

Self-hosting and service access are covered in [Server and client](https://modelscope.github.io/ms-swift-space/en/docs/latest/interfaces/server-client/).

The base models currently deployed by the ModelScope hosted service are listed below: the training backend is **Megatron** or **Transformers** (marked per row) and the sampling backend is **vLLM**; lengths are in tokens, and the list returned by the capability query is authoritative.

| Model | Training | Max training length | Sampling | Max sampling length | Supported task types |
| --- | --- | --- | --- | --- | --- |
| `Qwen/Qwen3.8-27B` | Megatron · resident | 32,768 | vLLM · resident | 32,768 | `causal_lm` (generative), `decision`, `seq_cls`, `reranker`, `embedding` |
| `Qwen/Qwen4-35B-A3B` | Megatron · resident | 16,384 | vLLM · resident | 16,384 | `causal_lm` (generative), `decision`, `seq_cls`, `reranker`, `embedding` |
| `Qwen/Qwen3.5-4B` | Megatron · on demand | 4,096 | vLLM · resident | 8,192 | `causal_lm` (generative), `decision`, `seq_cls`, `reranker`, `embedding` |
| `Qwen/Qwen3.5-9B` | Megatron · on demand | 4,096 | — | — | `causal_lm` (generative), `decision`, `seq_cls`, `reranker`, `embedding` |
| `Qwen/Qwen3-Embedding-0.6B` | Transformers · on demand | 2,048 | — | — | `embedding` |
| `Qwen/Qwen3-Reranker-0.6B` | Megatron · on demand | 2,048 | — | — | `causal_lm` |
| `google/gemma-4-E2B-it` | Transformers · on demand | 4,096 | — | — | `causal_lm` (generative), `decision`, `seq_cls`, `reranker`, `embedding` |
| `google/gemma-4-E4B-it` | Transformers · on demand | 4,096 | — | — | `causal_lm` (generative), `decision`, `seq_cls`, `reranker`, `embedding` |
| `google/gemma-4-12B-it` | Transformers · on demand | 4,096 | — | — | `causal_lm` (generative), `decision`, `seq_cls`, `reranker`, `embedding` |

A resident replica is always online, while an on-demand replica is loaded when a request arrives. A model whose sampling column is `—` provides no sampler and cannot be used for training that samples on the server. `Qwen/Qwen3-Reranker-0.6B` is deployed as `causal_lm`; that model is a causal LM with yes/no scoring. The full description is in [ModelScope Service](https://modelscope.github.io/ms-swift-space/en/services/modelscope/).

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

## 🤝 Contributing

Contributions are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) for setup, issue requirements and testing. AI-assisted contributions must also follow [`AGENTS.md`](AGENTS.md); a human must review the changes and submit the PR.

## 💬 Community & Support

Join Discord or WeChat for usage questions and discussion. Report bugs through [GitHub Issues](https://github.com/modelscope/ms-swift/issues).


[Discord Group](https://discord.gg/yeN59wxjwe)              |  WeChat Group
:-------------------------:|:-------------------------:
<img src="asset/discord_qr.jpg" width="200" height="200">  |  <img src="asset/wechat.png" width="200" height="200">

## 🏛 License

SWIFT is licensed under [Apache 2.0](LICENSE). Models and datasets retain their own licenses; check the original resource pages before use.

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
