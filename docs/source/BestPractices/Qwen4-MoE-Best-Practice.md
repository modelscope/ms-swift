# Qwen4-MoE 最佳实践

[Qwen4-35B-A3B](https://modelscope.cn/models/Qwen/Qwen4-35B-A3B) 是一个多模态超稀疏 MoE 模型，主干 35B 参数（每 token 激活约 3B），另有一张约 20B 的 N-gram 嵌入表和一个 MTP 模块，bf16 权重合计约 114GB。它的 `model_type` 为 `qwen4_moe`，架构与 [Qwen3.8-Flash-Next](./Qwen3_8-Flash-Next-Best-Practice.md)（`qwen4_exp`）一致，同样结合了三个关键设计：

- **Gated DeltaNet 线性注意力**：40 层中有 30 层使用线性注意力，其余 10 层为全注意力（QSA），在长上下文下显著降低注意力计算和 KV Cache 开销。
- **超稀疏 MoE**：256 个路由专家中每 token 仅激活 8 个，另有 1 个共享专家，以较小的激活参数量获得较大的模型容量。
- **PLE（Parameter-Layer Expansion）N-gram 嵌入**：在第 2 层引入约 20B 参数的嵌入表，以显存换取模型容量。

checkpoint 原生支持 1,048,576 token 上下文。

## 环境

```shell
pip install -U ms-swift
pip install -U "transformers>=5.26.0" "qwen_vl_utils>=0.0.14" decord
```

使用 Megatron 后端训练时，还需要安装 Megatron-SWIFT 相关依赖，参考 [Megatron-SWIFT 快速开始](../Megatron-SWIFT/Quick-start.md)。

## 微调

### transformers 后端（FSDP2）

```shell
PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' \
NPROC_PER_NODE=8 \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
swift sft \
    --model Qwen/Qwen4-35B-A3B \
    --dataset 'AI-ModelScope/alpaca-gpt4-data-en#2000' \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 1 \
    --learning_rate 1e-4 \
    --lora_rank 8 \
    --lora_alpha 32 \
    --target_modules all-linear \
    --experts_impl grouped_mm \
    --router_aux_loss_coef 1e-3 \
    --max_length 2048 \
    --num_train_epochs 1 \
    --gradient_checkpointing false \
    --attn_impl sdpa \
    --output_dir output/Qwen4-35B-A3B-fsdp2 \
    --fsdp fsdp2
```

激活重算由 `swift/config/fsdp2.json` 的 `activation_checkpointing` 配置。

不同 seq 长度实测（8 卡、LoRA rank 8、`micro_batch_size=1`、`global_batch_size=8`）：

| seq | 速度 | 每卡显存 |
| --- | --- | --- |
| 2048 | 1.32 s/it | 21.2 GiB |
| 2048, activation checkpointing 关闭 \* | 0.96 s/it | 56.1 GiB |
| 4096 | 1.50 s/it | 29.1 GiB |
| 8192 | 2.48 s/it | 46.0 GiB |

<sub>\* 对应 `swift/config/fsdp2.json` 里的 `activation_checkpointing: false`（默认 `true`）。</sub>

LoRA 训练默认把表卸载到主机内存并冻结，不占用显存（seq=2048 下 21.2 GiB）。全参数训练默认与其他权重一起分片，设 `NGRAM_EMBEDDING_CPU_OFFLOAD=1` 可改为卸载并冻结；`=0` 则连 LoRA 也留在加速器上。

### Megatron 后端

Megatron 后端由 mcore-bridge 的 `NGRAM_EMBEDDING_CPU_OFFLOAD` 控制；脚本里显式设置，新旧版本都生效。

```shell
NGRAM_EMBEDDING_CPU_OFFLOAD=1 \
PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' \
NPROC_PER_NODE=8 \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
megatron sft \
    --model Qwen/Qwen4-35B-A3B \
    --dataset 'AI-ModelScope/alpaca-gpt4-data-en#2000' \
    --tuner_type lora \
    --lora_rank 8 \
    --lora_alpha 32 \
    --target_modules in_proj out_proj linear_proj linear_qkv \
    --tensor_model_parallel_size 1 \
    --expert_model_parallel_size 8 \
    --pipeline_model_parallel_size 1 \
    --moe_permute_fusion true \
    --moe_aux_loss_coeff 1e-3 \
    --micro_batch_size 1 \
    --global_batch_size 8 \
    --recompute_granularity full \
    --recompute_method uniform \
    --recompute_num_layers 1 \
    --mtp_num_layers 0 \
    --lr 1e-4 \
    --num_train_epochs 3 \
    --max_length 2048 \
    --padding_free false \
    --output_dir output/Qwen4-35B-A3B-megatron
```

同样条件下实测：

| seq | 速度 | 每卡显存 |
| --- | --- | --- |
| 2048 | 1.25 s/it | 21.8 GiB |
| 2048, PLE offload 关闭 \* | 1.24 s/it | 59.9 GiB |
| 2048, MTP 开启 † | 1.43 s/it | 23.9 GiB |
| 4096 | 1.36 s/it | 29.4 GiB |
| 8192 | 1.66 s/it | 45.3 GiB |

<sub>\* PLE offload 对应 `NGRAM_EMBEDDING_CPU_OFFLOAD=1`，把约 38 GiB 的 PLE 表卸载到主机内存；此行不设置。<br>
† MTP 指额外训练 1 层，对应 `--mtp_num_layers auto`（默认值）；本节脚本用 `--mtp_num_layers 0` 关闭。</sub>
