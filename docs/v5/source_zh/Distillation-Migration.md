# v4 蒸馏功能迁移到 v5

v5 保留 v4 的 GKD/GRPO teacher 心智模型，但 teacher 后端、并行配置和多教师路由改为显式配置。

## 参数对照

| v4 | v5 | 说明 |
|---|---|---|
| `--rlhf_type gkd` | `--rlhf_type gkd` | full-vocab、top-k、privileged view、on/off-policy 均保留 |
| `--rlhf_type opsd` | `--rlhf_type gkd` + `teacher_prompt` / `teacher_images` | 恢复为 privileged GKD，不再使用 k3 loss |
| `--rlhf_type mopd` | `--rlhf_type gkd` + 多 `teacher_model` + `teacher_tags` | 每个样本只路由到一个 teacher，不做加权混合 |
| `teacher_model_server` | `teacher_model` + `teacher_backend=sampler` | 默认 sampler，由训练命令启动 teacher engine |
| full-vocab GKD | 显式 `--teacher_backend model` | `gkd_logits_topk` 未设置时 sampler 会 fail-fast |
| `gkd_logits_topk=K` | 默认 sampler，也可显式 model | sampler 使用 prompt logprobs 获取 top-K support |
| `teacher_route_key` | `teacher_tag_key` | 默认值为 `dataset` |
| 多教师 server JSON tags | `--teacher_tags '[["math"],["code"]]'` | 与 `teacher_model` 列表位置对应 |
| model teacher 并行 | `teacher_model_parallel_spec` | P0 必须与 student 有效训练布局一致；省略表示继承 |
| sampler teacher 并行 | `teacher_sampler_parallel_spec` | 只允许 TP/DP，PP 固定为 1 |

## 示例

```bash
# full-vocab GKD
swift rl --rlhf_type gkd --model <student> --teacher_model <teacher> --teacher_backend model

# top-k sampler teacher，独立 TP=4、DP=2
swift rl --rlhf_type gkd --model <student> --teacher_model <teacher> \
  --gkd_logits_topk 64 --teacher_sampler_parallel_spec tp4dp2 \
  --vllm_engine_kwargs '{"max_logprobs":64}'

# GRPO OPD-RL，默认 sampler teacher
swift rl --rlhf_type grpo --model <student> --teacher_model <teacher> \
  --teacher_kl_coef 1.0 --orm accuracy --beta 0

# 多教师逐样本路由
swift rl --rlhf_type gkd --model <student> \
  --teacher_model <math_teacher> <code_teacher> \
  --teacher_tags '[["math"],["code"]]' --teacher_tag_key dataset \
  --gkd_logits_topk 64
```

## 行为约束

- teacher 与 student 的 response token ids 必须完全一致；privileged prompt 只改变 teacher 输入。
- response-framed GKD 只计算 `completion_mask != 0` 的 token；demonstration/context token 不进入 JSD。
- 未知或缺失的路由 tag 会 fail-fast，不会使用 fallback teacher。
- sampler teacher 的 `max_model_len` 必须覆盖 prompt + response + 1 个 scoring token。
- sampler teacher 的 max-logprobs 上限必须不小于 `gkd_logits_topk`；remote 模式下由服务端执行该限制。
- remote teacher 的 revision、type 与并行布局由服务端拥有；客户端设置 `teacher_model_revision`、`teacher_model_type` 或 teacher parallel spec 会 fail-fast。
- sampler 的 prompt logprobs 在温度缩放前计算：GRPO sampled-token teacher logps 要求温度为 1.0，或使用 `teacher_backend=model`。
- dynamic self-teacher 使用当前已同步权重；sampler backend 要求 `async_mode=none`、`parameter_sync_step=1`，GKD 还要求 `lmbda=1`。
- 仅由数据集 `teacher_prompt` / `teacher_images` 推断的 self-teacher 保留当前 policy adapter；显式同模型 teacher 的 LoRA base-view 行为不变。
- full-vocab 词表宽度不同时保留 v4 行为：较窄一侧复制较宽一侧的尾部 logits。
- GRPO 允许无 reward、仅 teacher 信号。
- `args.json` 会持久化解析后的 teacher 配置，包括 `gkd_logits_topk=None`、model teacher 放置方式与 dynamic self-teacher 标记，因此 `--load_args` 可恢复相同 teacher 行为。

## TrainBench WebUI

GKD 表单默认使用 `teacher_backend=sampler` + `gkd_logits_topk=8`。选择 `model` 并清空 top-k 即使用 full-vocab GKD。并行规划器为 model teacher 生成 `teacher_model_parallel_spec`，为 sampler teacher 生成 `teacher_sampler_parallel_spec`；sampler teacher 仅可编辑 TP/DP。未设置 teacher adapter 时，LoRA 与全参自蒸馏都复用 policy 组。GRPO 提交时允许无 ORM/PRM reward、仅由 teacher 信号驱动。

完整可运行脚本见 `examples/v5/rl/gkd/` 与 `examples/v5/rl/grpo/teacher/`。
