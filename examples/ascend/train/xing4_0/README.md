# Xing4.0-29B-A4B 在 Ascend NPU 上进行 FSDP2 LoRA SFT

本示例基于 ms-swift 的 Transformers 训练流程，对 [XingChen-AGI/Xing4.0-29B-A4B](https://modelscope.cn/models/XingChen-AGI/Xing4.0-29B-A4B) 进行 LoRA 监督微调，采用 FSDP2 分布式训练，并启用 NPU Grouped MM 专家计算。

本目录包含：

- `xing4_0_29b_lora_fsdp2.sh`：单机 8 卡 FSDP2 LoRA 训练脚本。
- `fsdp2.json`：FSDP2 分布式训练配置。

## 1. 环境准备

本示例已在 Ascend A3 单机 8 卡环境下完成训练验证，软件环境如下：

| 组件            | 版本           |
| ------------- | ------------ |
| Python        | 3.11.16      |
| PyTorch       | 2.10.0+cpu   |
| torch_npu     | 2.10.0.post4 |
| Transformers  | 5.14.1       |
| PEFT          | 0.20.0       |
| Accelerate    | 1.14.0       |
| CANN          | 9.1.0        |
| triton-ascend | 3.2.2        |

请安装与设备匹配的 Ascend 软件环境及 ms-swift 依赖。Xing4 模型要求 `transformers>=5.14`。

## 2. 模型与数据准备

### 模型

默认模型为 `XingChen-AGI/Xing4.0-29B-A4B`，ms-swift 通过 ModelScope 下载并缓存模型。如需使用 Hugging Face，可追加 `--use_hf true`。

如果已下载模型，可通过 `MODEL` 指定本地模型路径。

### 数据

默认训练数据集：

- `AI-ModelScope/alpaca-gpt4-data-zh`
- `AI-ModelScope/alpaca-gpt4-data-en`
- `swift/self-cognition`

可通过 `--dataset` 指定其他公开数据集或本地数据集，数据格式参考[自定义数据集文档](https://swift.readthedocs.io/zh-cn/latest/Customization/Custom-dataset.html)。

## 3. 启动训练

在 ms-swift 仓库根目录下执行：
```bash
bash examples/ascend/train/xing4_0/xing4_0_29b_lora_fsdp2.sh
```

默认使用设备 0–7。如需指定其他设备，可通过 `ASCEND_RT_VISIBLE_DEVICES` 设置，设备数量需与 `fsdp2.json` 中的 `num_processes` 保持一致。

使用本地模型时：
```bash
MODEL=/path/to/Xing4.0-29B-A4B \
bash examples/ascend/train/xing4_0/xing4_0_29b_lora_fsdp2.sh
```

默认 CANN 安装路径为 `/usr/local/Ascend/ascend-toolkit`，其他安装路径可通过 `CANN_PATH` 指定。

### 默认训练参数

| 参数                     | 默认值                            |
| ---------------------- | ------------------------------ |
| 训练方式                   | LoRA，rank 8，alpha 32，dropout 0 |
| 分布式策略                  | FSDP2，单机 8 卡                   |
| 计算精度                   | BF16                           |
| 专家计算                   | Grouped MM                     |
| Attention Backend      | FlashAttention 2               |
| 每卡 Batch Size          | 1                              |
| 梯度累积步数                 | 4                              |
| 最大序列长度                 | 2048                           |
| Packing                | true，Binpack                   |
| Gradient Checkpointing | false                          |
| 训练轮数                   | 1                              |

训练结果默认保存在 `output/Xing4.0-29B-A4B-lora-fsdp2`。

脚本支持在启动命令后追加 ms-swift 参数。首次运行可以先执行少量训练步，确认训练流程正常：
```bash
bash examples/ascend/train/xing4_0/xing4_0_29b_lora_fsdp2.sh \
    --max_steps 3 \
    --save_strategy no \
    --output_dir output/xing4-smoke
```

该命令不保存模型 Checkpoint。

## 4. 测试与注意事项

### 测试

在 ms-swift 仓库根目录下执行：
```bash
# CPU
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest tests/models/test_xing4_0_moe.py -v

# NPU
SWIFT_RUN_NPU_E2E=1 python -m pytest tests/models/test_xing4_0_moe.py -v
```

NPU 测试需要可用的 Ascend NPU 环境及 torch_npu、PEFT 依赖。

### 注意事项

- **Gradient Checkpointing**：本示例使用 FSDP2 Activation Checkpointing，因此关闭 Trainer Gradient Checkpointing。
- **Checkpoint**：脚本默认设置 `save_only_model=true`。如需断点续训，应从初始训练开始设置 `--save_only_model false`，并通过 `--resume_from_checkpoint` 使用原训练配置恢复。
