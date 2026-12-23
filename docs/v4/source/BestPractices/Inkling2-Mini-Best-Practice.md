# Inkling-2-Mini 最佳实践

[Inkling-2-Mini](https://modelscope.cn/models/thinkingmachines/Inkling-2-Mini) 是 Thinking Machines Lab
Inkling 2 系列中最小的模型，26B 总参数、5.4B 激活参数：

- **循环核心**：24 层中第 6–17 层每 token 执行 3 遍，每遍通过一个低秩门控混回主干。
- **Block Attention Residuals**：每 6 层为一个残差块，层的输出用按深度学习的 softmax 混合"已完成块"与
  "当前部分块"，而不是累加进单一残差流。
- **混合注意力**：20 层 1024-token 滑窗 + 4 层全注意力，带学习到的相对位置偏置与门控输出。
- **MoE**：128 个 sigmoid 路由专家，每 token 激活 8 个，softcap SwiGLU，无共享专家。
- **发布精度**：专家以 NVFP4/MXFP8 块量化发布，训练前反量化为 BF16。

## 环境

```shell
pip install -U "transformers>=5.24"
pip install -U "megatron-core>=0.20"   # Megatron 后端
```

## 微调

### transformers 后端（FSDP2）

```shell
NPROC_PER_NODE=8 \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
swift sft \
    --model thinkingmachines/Inkling-2-Mini \
    --dataset 'AI-ModelScope/alpaca-gpt4-data-en#2000' \
    --tuner_type lora \
    --target_modules all-linear \
    --lora_rank 8 \
    --lora_alpha 32 \
    --torch_dtype bfloat16 \
    --attn_impl eager \
    --gradient_checkpointing true \
    --gradient_checkpointing_kwargs '{"use_reentrant": false}' \
    --fsdp examples/v4/models/inkling2_mini/fsdp2_inkling2.json \
    --max_length 1024 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 1 \
    --learning_rate 1e-4 \
    --num_train_epochs 1 \
    --output_dir output/inkling2-mini-fsdp2
```

8 卡、LoRA rank 8、`micro_batch_size=1`、`global_batch_size=8`：

| 配置 | 速度 | 每卡显存 |
| --- | --- | --- |
| FSDP2, seq 1024 | 1.67 s/it | 21.3 GiB |
| FSDP2, seq 2048 | 3.17 s/it | 25.3 GiB |
| FSDP2, seq 4096 | 3.76 s/it | 35.1 GiB |
| FSDP2, seq 8192 | 9.60 s/it | 68.9 GiB |
| 关闭 FSDP2, seq 1024 \* | 1.27 s/it | 59.4 GiB |

<sub>\* 去掉 `--fsdp examples/v4/models/inkling2_mini/fsdp2_inkling2.json`（8 卡 DDP），其余参数不变。</sub>

### Megatron 后端（EP8）

```shell
NPROC_PER_NODE=8 \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
megatron sft \
    --model thinkingmachines/Inkling-2-Mini \
    --dataset 'AI-ModelScope/alpaca-gpt4-data-en#2000' \
    --tuner_type lora \
    --target_modules all-linear \
    --lora_rank 8 \
    --lora_alpha 32 \
    --torch_dtype bfloat16 \
    --bf16 true \
    --expert_model_parallel_size 8 \
    --moe_router_load_balancing_type none \
    --bias_activation_fusion false \
    --attention_backend local \
    --recompute_granularity full \
    --recompute_method uniform \
    --recompute_num_layers 1 \
    --padding_free true \
    --max_length 1024 \
    --micro_batch_size 1 \
    --global_batch_size 8 \
    --learning_rate 1e-4 \
    --num_train_epochs 1 \
    --output_dir output/inkling2-mini-megatron
```

8 卡、LoRA rank 8、`global_batch_size=8`：

| 配置 | 速度 | 每卡显存 |
| --- | --- | --- |
| EP8, seq 1024 | 10.83 s/it | 33.9 GiB |
| EP8, seq 2048 | 10.21 s/it | 49.7 GiB |
| EP8, seq 4096 | 10.78 s/it | 79.3 GiB |
| EP8, seq 8192 | 13.49 s/it | 144.0 GiB |

<sub>8 卡 EP8、LoRA rank 8、`global_batch_size=8`、8 步稳态；`--use_distributed_optimizer false`，纯文本输入。</sub>
