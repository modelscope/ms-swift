# FSDPTurbo

`swift fsdpturbo sft`使用独立的FSDPTurbo训练后端，复用Swift的SFT参数、tokenizer、模板、数据处理及PEFT LoRA。
DeepSeek V4.1使用配套FSDPTurbo中的原生模型，模型结构和算子由后端维护。

## 并行与Host Engram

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

## 模型选项

`--model_kwargs`透传当前原生模型构建接口支持的选项，例如`chunk_loss`、`chunk_loss_size`、`head_compute_dtype`和`ops`。
后端算子迁移后，旧的融合开关可能已经由`ops`取代；不支持的选项会在读取权重前报错。
旧原生JSON配置中的`max_batch_size`字段已移除，批量缓存由模型运行时管理；序列容量仍由Swift的`max_length`设置。
`vp_size`只改变对应的分片域，不扩大单卡容量；模型权重、激活和通信缓冲仍需共同满足显存约束。
