# Coding RL：用截图奖励模型训练网页代码生成

这个 example 训练 Qwen/Qwen4-35B-A3B（LoRA），让它按自然语言需求写出可运行的网页。生成侧用 **codex CLI harness**（`--harness codex`）：每个 episode 在 LocalEnv 沙箱会话里跑 `codex exec`，codex 用自己的文件工具对着 rollout 的 responses 协议端点写 index.html。每个 episode 结束时由奖励模型给页面截图打分，这个分数就是 GRPO 的奖励。训练全部在 ModelScope 托管的 Twinkle Server 上跑（赛题平台称 Tango Server），你自己的机器跑沙箱和 codex CLI，不需要训练 GPU。

## 准备

- 安装 ms-swift 与 twinkle，脚本会自己设 USE_SWIFT_V5=1。
- 一个 ModelScope access token：在 https://www.modelscope.cn/my/access/token 创建，导出为 MODELSCOPE_TOKEN（或 TWINKLE_API_KEY）。
- 脚本默认连接 https://www.modelscope.cn/twinkle。要用别的服务就导出 TWINKLE_SERVER_URL，填网关根地址，不带 /api/v1。
- 跑脚本的机器上装好 Playwright 和 Chromium，沙箱在这台机器上运行：

  ```bash
  pip install playwright && playwright install chromium
  ```

- 同一台机器上装好 codex CLI（harness 每个 episode 跑 `codex exec`），codex-cli >= 0.172.0：

  ```bash
  npm install -g @openai/codex   # 提供 PATH 上的 `codex` 可执行文件
  ```

### 服务端要求

服务端要有两个常驻模型槽位，赛题托管服务已经配好。自建的话按下面这张表扩展 server_config.yaml，启动步骤见 [examples/v5/server](../../server/README.md)。

| 槽位 | 模型 | 关键配置 |
| --- | --- | --- |
| policy（训练 + 采样） | `Qwen/Qwen4-35B-A3B` | `train_mode: lora`、`max_r >= 32`、`max_length: 131072`（128K）、队列 `max_input_tokens: 131072`；vLLM 采样器开 `enable_lora`、`max_lora_rank: 32`、`max_model_len: 131072`。128K 需要显存余量：采样器扩 TP / 降 `max_num_seqs` / 调 `gpu_memory_utilization`，trainer 在 128K 激活 OOM 时加 `cp_size > 1`（context parallel）和/或 offload。若 128K 放不下，把 `MAX_LENGTH` 降到能跑通的最大值并报告瓶颈。 |
| 奖励模型 | `Qwen/Qwen3.5-4B` | 原始视觉语言基座（保留 vision tower）；`task_type: seq_cls`、`num_labels: 1`、`max_num_labels: 1`、`backend: transformers`、`template: {template_cls: Template}`、`train_mode: lora`、`max_r >= 8`、`target_modules: [all-linear]`、`max_length: 16384`（截图 vision token 约 4300/页，16384 够用，不必抬） |

## 按顺序运行

```bash
export MODELSCOPE_TOKEN=...   # ModelScope access token

# 1. 需求数据集。prompts.jsonl 已自带 8 条，可跳过这步；运行则生成 24 条
python make_prompts.py

# 2. 奖励模型数据集：从 ModelScope 下载人类美学偏好对和图片
python make_rm_data.py --pairs 150

# 3. 训练截图奖励模型（seq_cls 回归 + LoRA）
bash rm.sh

# 4. GRPO 训练，RM 的截图分进入 advantage
bash coding.sh

# 5. 用训好的 policy 生成网页
ADAPTER=twinkle://<training id>/checkpoint-final bash infer.sh
```

- 第 2 步的偏好数据来自 AI-ModelScope/image-preferences-results（Apache-2.0），每对拆成 chosen（label 1.0）和 rejected（label 0.0）两行，图片从 modelscope.cn 上的 data-is-better-together/open-image-preferences-v1 镜像下载。--pairs 越大，RM 的美学判别信号越强。
- 第 3 步的 checkpoint 写在 output/rm/<版本>/checkpoint-final，第 4 步会自动找到它；也可以用 RM_ADAPTER 手动指定本地目录或 twinkle:// URI。
- 第 4 步跑起来后看 output/coding 下的 completions.jsonl 和步日志：rewards.env 非零说明 RM 分数进来了，grad_norm > 0 说明奖励在驱动学习。
- KL 惩罚：coding.sh 默认 `--beta 0`（标准 GRPO，不加 KL 惩罚，奖励即截图 RM 的 env 分）。**`beta > 0` 同样受支持**——它启用 KL 参考模型，LoRA 下参考复用 policy 基座（禁用 adapter，不另加载参考权重），与 policy 走同一条长序列路径。要加 KL 项把 `--beta` 设为正值（如 0.04）即可；beta=0 只是配方默认，不是长序列运行的必需前提。
- 第 5 步的 training id 在第 4 步的日志里打印。ADAPTER 留空就用基座模型生成，方便和训后模型对比。

## 使用训好的模型

服务端推理用上面的 infer.sh，不需要合并。要导出独立的 HF 权重，用 swift merge 在 CPU 上把 adapter 合并进基座，内存要装得下基座加 adapter，35B 模型的需求很大：

```bash
export USE_SWIFT_V5=1
swift merge \
    --model Qwen/Qwen4-35B-A3B \
    --adapters output/coding/<版本>/checkpoint-final \
    --output_dir output/merged \
    --replace_if_exists true
```

产出的 output/merged 可以直接用 vLLM 或 transformers 加载。

## 文件说明

| 文件 | 职责 |
| --- | --- |
| `make_prompts.py` | 生成需求数据集（`prompts.jsonl`） |
| `prompts.jsonl` | 8 条可直接用的需求 |
| `make_rm_data.py` | 从人类美学偏好对构建 RM 回归数据集 |
| `rm.sh` | 远端 SFT 训练截图奖励模型（seq_cls，LoRA） |
| `coding.sh` | 远端 GRPO，codex harness（`--harness codex`）+ 截图奖励（`--sandbox_rewards "$(basename "$RM_ADAPTER")"`） |
| `score_page.py` | episode 结束插件：沙箱内对 `index.html` 截图，POST 给服务端 RM 打分，把分数作为奖励向量返回 |
| `infer.sh` | 服务端推理，codex harness（`--sampler openai --harness codex`）生成网页（基座或训好的 LoRA） |

## 常见问题

- 每步 grad_norm 都是 0：轨迹在打分之前就被截断，没有一行拿到分数。保持 coding.sh 的 completion 上限（COMPLETION_LENGTH 默认 12288）与 trajectory 上限 MAX_LENGTH，把 completion 缩到比如 1024 会让每个 episode 都在写页面中途被截断。
- 截图步骤报 Target crashed：Chromium 需要的地址空间远超沙箱默认的 2 GB，保留 --sandbox_memory_limit_gb 9999。
- RM 给好页面和坏页面的分数几乎一样：偏好数据太少，调大 --pairs 再重训 rm.sh。
- episode 被丢弃报 "agent did not finish within 1800s"：codex harness 的 CliAgent 默认 timeout（1800s）对长轨迹太短，调大 --harness_timeout（coding.sh HARNESS_TIMEOUT 默认 7200）。harness 下 --max_turns 不界定 episode（agent 自己跑循环），界定的是 agent 退出、--max_trajectory_tokens 与 --max_length。
- 长轨迹在 codex compaction 后丢了早期 token：保留 --segment_policy collect（默认 'drop' 只留最后一段 compaction 可训）。
- 报 MaxLengthError "Current length of row(...) is larger than the max_length"：--segment_policy collect 把多段 compaction 累积成一条训练 row，长 episode 的总 token 可能超过 max_length。保留 --truncation_strategy left（左截断丢最早段、保留 prompt 尾部与 completion，episode 级 RM 奖励不受影响）；RL rollout 只接受 left/delete（right 会截掉 completion 所条件的 prompt 尾部，split 会把一条 prompt 拆成两条 rollout row），默认 None 会按 raise 处理而致命停驱。
- "codex: command not found" 或 harness 构建报错：装好 codex CLI（>= 0.172.0）并在 PATH 上；--harness 下 --tools 只允许 sandbox（其余 tool 插件构建期被拒）。
- 服务端 128K OOM：先区分采样器与 trainer。采样器 KV cache 随 max_model_len 涨——扩 sampler TP / 降 max_num_seqs / 调 gpu_memory_utilization。trainer 侧有三个不同来源：(1) attention——coding.sh 设 `--padding_free true`，让 QSA indexer 走变长 THD 稀疏 kernel（线性显存）；不设则稠密 SBHD bool-mask softmax 随序列长度二次方增长，约 44K 就 OOM，远到不了 128K（beta>0 的 KL 参考前向同样走这条路径）。(2) logits——twinkle 里 vocab-parallel log-softmax 已按行分块（64MB/chunk，backward 重算 softmax），长序列不再物化全 vocab FP32 张量；这是自动的，无需开关。(3) 激活——随 packed micro-batch token 线性增长；若长 micro-batch 仍 OOM，加 `--recompute_granularity full --recompute_method uniform --recompute_num_layers 1`（以算力换内存）、抬 `--gradient_accumulation_steps` 缩小每个 micro-batch，和/或给 trainer 加 `cp_size > 1`。若 128K 仍放不下，把 MAX_LENGTH 降到能跑通的最大值，报告哪个组件在哪个阶段 OOM 及实测显存。
- 刚启动的自建服务器 backend 自动探测 404：coding.sh 显式设 `--backend megatron`。否则 client 从服务端 `get_server_capabilities` 路由自动探测 backend，而该路由最后部署、服务器刚启动时可能返回 404；运行遂保持默认 transformers 分支，拒掉 megatron-only 的 `padding_free`/`recompute` 旋钮。显式 flag 是 authority，消除这一时序依赖（已就绪的托管服务器上自动探测也能工作）。
