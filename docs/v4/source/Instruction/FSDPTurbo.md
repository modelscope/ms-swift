# FSDPTurbo

`swift fsdpturbo sft` 根据模型类型选择训练流程。已注册的 `deepseek_v41` 和 `qwen3_5_moe` 保留专用 SFT 计划，支持全参和 PEFT LoRA。其他具有 `_no_split_modules` 声明的 HF 模型复用 Swift 训练器。`swift fsdpturbo rl`（别名 `rlhf`）也使用这条共享路径。

## 共享训练路径（实验性）

SFT、PPO、GRPO 和 GKD 都可使用下列 `full` 或 `lora` 参数组。请根据模型选择实际的线性层作为 LoRA 目标。示例需要与 Swift 配套的 FSDPTurbo 和提供 `fsdp2_prepare_model` 的 Accelerate。每个进程先加载完整模型，再对所有进程做原生 FSDP2 分片。至少启动两个进程，避免叠加其他并行、卸载、DeepSpeed 或 `--fsdp`。

`train.jsonl` 提供带回答的对话，`prompts.jsonl` 提供提示词。GRPO 的 `math.jsonl` 还需提供 `solution` 并安装 `math_verify`。将 `TEACHER` 设为使用相同词表的独立教师模型，`REWARD` 设为兼容的标量奖励模型。PPO 的训练长度由 TRL 按数据量和训练轮数计算。

```bash
export NPROC_PER_NODE=2
model=Qwen/Qwen3-0.6B
common=(--model "$model" --template qwen3 --per_device_train_batch_size 1 --max_steps 2 --bf16 true)
full=(--tuner_type full)
lora=(--tuner_type lora --target_modules q_proj v_proj --lora_rank 4 --lora_alpha 8)

swift fsdpturbo sft "${common[@]}" "${full[@]}" --dataset train.jsonl --output_dir output/full
swift fsdpturbo sft "${common[@]}" "${lora[@]}" --dataset train.jsonl --output_dir output/lora
swift fsdpturbo rl "${common[@]}" "${lora[@]}" --rlhf_type grpo --dataset math.jsonl \
    --reward_funcs accuracy --num_generations 2 --beta 0 --use_vllm false --output_dir output/grpo
swift fsdpturbo rl "${common[@]}" "${full[@]}" --rlhf_type gkd --dataset train.jsonl \
    --teacher_model "$TEACHER" --lmbda 0 --output_dir output/gkd
swift fsdpturbo rl "${common[@]}" "${lora[@]}" --rlhf_type ppo --dataset prompts.jsonl \
    --reward_model "$REWARD" --num_ppo_epochs 1 --num_mini_batches 1 --output_dir output/ppo
```

Swift 负责数据、奖励、损失和训练循环。Accelerate 负责优化器参数映射和保存。FSDPTurbo 在注入 LoRA 后定位分片层。PPO 的策略、价值骨干和评分头分别分片，以支持采样时直接调用。GRPO 示例使用 Transformers 采样，GKD 示例使用离线回答。

## 专用 SFT 计划

下列多维并行选项只适用于相应模型的专用计划。DeepSeek V4.1 复用 FSDPTurbo 的原生模型与算子，不能走共享 RLHF 路径。LoRA 需明确指定受支持的线性层。原生 V4.1 全参训练暂不支持断点续训或 `--save_only_model true`。

### 并行与Host Engram

| 参数 | 含义 |
| --- | --- |
| `fsdp_size` | FSDP分片数量 |
| `ep_size` | 专家并行数量 |
| `efsdp_size` | 专家参数的FSDP分片数量 |
| `cp_size` | 上下文并行数量；原生V4.1使用KV-AllGather |
| `vp_size` | 词表并行数量；原生V4.1默认等于`ep_size`，其他模型默认1 |

新版FSDPTurbo的Host Engram表按VP域分片。原生V4.1默认沿用原EP分片数量，避免升级后每个rank分配整张Host表。
可显式设置`--vp_size`独立选择VP数量；该值必须为正数且整除`WORLD_SIZE`。
`--host_pin_memory`控制Host表的CPU权重是否锁页，未指定时沿用`--pin_memory`。
LoRA训练状态会记录实际VP数量，恢复时要求拓扑一致。

### 模型选项

`--model_kwargs`透传当前原生模型构建接口支持的选项，例如`chunk_loss`、`chunk_loss_size`、`head_compute_dtype`和`ops`。
后端算子迁移后，旧的融合开关可能已经由`ops`取代；不支持的选项会在读取权重前报错。
旧原生JSON配置中的`max_batch_size`字段已移除，批量缓存由模型运行时管理；序列容量仍由Swift的`max_length`设置。
`vp_size`只改变对应的分片域，不扩大单卡容量；模型权重、激活和通信缓冲仍需共同满足显存约束。
