# Decision 决策模型训练

SWIFT 通过 `decision` task_type 支持**typed-decision（System-1）打分模型**的训练与推理。与生成 token 的模型不同，决策模型执行一次前向，对每个问题的每个选项输出校准概率，并在该问题自己的选项集合上做 softmax。

适用于分类、是非判断和有序打分等任务——模型需要在每个问题的固定选项集中做出选择，而非生成自由文本。

## 环境准备

```shell
pip install "transformers>=5.2.0" "qwen_vl_utils>=0.0.14" decord
pip install "ms-swift>=4.6.0"
```

如需使用视频功能（多模态决策模型），还需安装系统依赖 `ffmpeg` 和 `ffprobe`。

## 支持模型

1. JEV：Qwen3.5 骨干 + PEFT adapter（verbalizer 打分头；JEV-27B-VL 为多模态布局，JEV-27B / JEV-9B 为纯文本布局，JEV-35B 为多模态 MoE 布局）
  - [JEV-35B](https://www.modelscope.cn/models/autotrust/JEV-35B) / [JEV-27B-VL](https://www.modelscope.cn/models/autotrust/JEV-27B-VL) / [JEV-27B](https://www.modelscope.cn/models/autotrust/JEV-27B) / [JEV-9B](https://www.modelscope.cn/models/autotrust/JEV-9B)
2. Clef：已合并 LoRA 的完整 Qwen3-VL
  - [ModelScope](https://www.modelscope.cn/models/Cloudflare/clef)
3. OmniJev：Qwen3.5-4B（hybrid gated-deltanet + VL）+ PEFT adapter
  - [ModelScope](https://modelscope.cn/models/AI-ModelScope/OmniJev)
4. Kev：Qwen3.5-{0.8,4,9}B-Base（hybrid gated-deltanet）+ PEFT adapter，纯文本
  - [kev-0.8b](https://www.modelscope.cn/models/jaredpalmer/kev-0.8b) / [kev-4b](https://www.modelscope.cn/models/jaredpalmer/kev-4b) / [kev-9b](https://www.modelscope.cn/models/jaredpalmer/kev-9b)
5. THX-02：Qwen3.5 hybrid 底座（已合并，full attention 层为非因果注意力）+ 内联 readout 头
  - [ModelScope](https://modelscope.ai/models/HAL-X/THX-02)
6. Laya：ModernBERT-large 双向编码器 + typed-decision 头，纯文本、非自回归
  - [ModelScope](https://modelscope.cn/models/convaiinnovations/laya) / [HuggingFace](https://huggingface.co/convaiinnovations/laya)
7. StartLux-Decision v1.1 AutoThink：已合并的 Qwen3.5 hybrid（视觉 + 因果注意力），字母 read-out
  - [ModelScope 4B](https://modelscope.cn/models/StartLuxAI/StartLux-Decision-v1.1-4B-AutoThink) / [9B](https://modelscope.cn/models/StartLuxAI/StartLux-Decision-v1.1-9B-AutoThink) / [27B](https://modelscope.cn/models/StartLuxAI/StartLux-Decision-v1.1-27B-AutoThink)
8. H2O-4B：已合并发布版 LoRA 的 Qwen3.5-4B hybrid + 固定 255 行 label readout，单题单序列
  - [ModelScope](https://modelscope.cn/models/h2oai/h2o-lightning-4b) / [HuggingFace](https://huggingface.co/h2oai/h2o-lightning-4b)
9. D3-Flash 使用 Qwen3.5 混合注意力骨干。全注意力层采用双向注意力，Gated DeltaNet 层保持因果扫描。模型从最后一个提示词 token 的隐藏状态为各选项打分。
  - [ModelScope](https://www.modelscope.cn/models/vllm-sr/d3-flash) / [HuggingFace](https://huggingface.co/vllm-sr/d3-flash)
10. THX-03 Lite：Qwen3.5-2B 底座（hybrid，含视觉塔；full attention 层使用分块注意力）+ mixer 决策头
  - [ModelScope](https://modelscope.ai/models/HAL-X/THX-03-Lite) / [HuggingFace](https://huggingface.co/HAL-X-AI/THX-03-Lite)


| 模型         | `--model_type` | 底座                               | 头制品                                                                            | `--loss_type`  |
| ---------- | -------------- | -------------------------------- | ------------------------------------------------------------------------------ | -------------- |
| JEV-27B-VL | `jev`          | Qwen3-VL + PEFT adapter          | `decision_head.json` + `calibration.json`（24 槽 verbalizer bias）                | `distill_rps`  |
| JEV-35B    | `jev`          | Qwen3.5 MoE（35B-A3B）+ PEFT adapter | `decision_head.json` + `calibration.json`（264 槽 verbalizer bias，wide256 布局）      | `distill_rps`  |
| Clef       | `clef`         | 已合并 LoRA 的 Qwen3-VL              | `joint_head.safetensors` + `joint_head_config.json`                            | `smooth_brier` |
| OmniJev    | `omnijev`      | Qwen3.5-4B hybrid + PEFT adapter | `head.pt`（FiLM）+ `ord.pt`（有序回归）+ `new_tok_emb.pt`（2 新 token）+ `head_meta.json` | `ce_rps`       |
| Kev        | `kev`          | Qwen3.5-{0.8,4,9}B-Base hybrid + PEFT adapter | `head.pt`（pointer head，fp32）+ 拟合 `temperature`（仅 eval 生效）                 | `scoring`      |
| THX-02     | `thx02`        | 已合并的 Qwen3.5 hybrid（非因果 full attention） | `readout.safetensors`（255 个答案码上的线性 readout）+ `decision_config.json`（标定温度） | `distill_rps`  |
| Laya       | `laya`         | ModernBERT-large（双向，无 adapter）   | `model.safetensors`（编码器 + 头同文件）+ `rl_agent_config.json`（结构 + per-kind/per-bucket 温度） | `ce_rps`       |
| StartLux   | `startlux`     | 已合并的 Qwen3.5 hybrid（视觉塔，因果） | `decision_config.json`（26 个字母 token id + per-kind read-out 温度）                 | `distill_rps`  |
| H2O-4B     | `h2o`          | 已合并 LoRA 的 Qwen3.5-4B hybrid | `label_rows.safetensors`（255×hidden 固定 readout）+ `serve_config.json`（255 个标签 + per-kind 温度） | `scoring`      |
| D3-Flash | `d3` | Qwen3.5 hybrid | `readout.safetensors`（可训练的 255 行 FP32 读出头）+ `decision_config.json` | `scoring` |
| THX-03 Lite | `thx03` | Qwen3.5-2B hybrid，含视觉塔（分块注意力） | `model.safetensors` 内的 `head.*`（FP32 mixer 头） | `distill_rps` |


开发者可以将任意 CausalLM 转为决策模型，只需指定：

```shell
USE_SWIFT_V5=0 swift sft --task_type decision
```



## 损失函数

所有 decision 损失都是 **proper scoring rule**，按问题在各问题自己的选项集上计算。各模型默认使用的 `--loss_type` 见[支持模型](#支持模型)表格。

### 符号约定

- $Q$：一个 micro-batch 中的问题总数（所有 record 展开后）
- $K_q$：问题 q 的选项数（`noul`=2, `score`=6, `choice`=数据集给定）
- $z_q$：头部输出的 per-option logit（softmax 前），shape $\mathbb{R}^{K_q}$
- $p_q = \mathrm{softmax}(z_q)$：模型预测概率（masked softmax，仅在真实选项上归一化），shape $\mathbb{R}^{K_q}$
- $t_q$：目标分布（硬 one-hot 或软标签蒸馏），shape $\Delta^{K_q}$
- $\hat{p}_q, \hat{t}_q$：$p_q, t_q$ 的累积分布（CDF），其中 $\hat{p}_q^{(k)} = \sum_{j \le k} p_q^{(j)}$



### 公共项：Masked Soft Cross-Entropy

所有损失共享一个基础项——masked soft cross-entropy，即 **log_score**（一种 proper scoring rule）：

$$
\mathcal{L}_{\mathrm{CE}} = \frac{1}{|Q|} \sum_{q \in Q} \left( -\sum_{k=1}^{K_q} t_q^{(k)} \log p_q^{(k)} \right)
$$

当 $t_q$ 为软标签时，此式即 $\mathrm{KL}(t_q \| p_q)$（去掉不影响梯度的常数 $H(t_q)$）；当 $t_q$ 为 one-hot 时，退化为标准交叉熵。各模型专属损失在此基础上叠加校准项。

公共交叉熵项使用 FP32 masked `log_softmax` 计算，不对概率做截断，因此即使预测非常自信但错误（包括 BF16 logits），仍保留纠正梯度。Padding 和没有有效选项的行不贡献 loss 或梯度。

### 各损失详解

**distill_rps**：

$$
\mathcal{L} = \mathcal{L}_{\mathrm{CE}} + \lambda_r \cdot \mathcal{L}_{\mathrm{RPS}}^{\mathrm{score}}
$$

- 基础项使用软标签蒸馏目标（teacher 的概率分布），此时 $\mathcal{L}_{\mathrm{CE}} \equiv \mathrm{KL}(t \| p)$。
- RPS 附加项仅作用于 `score` 类问题（有序打分），权重 $\lambda_r = 0.5$。

$$
\mathcal{L}_{\mathrm{RPS}}^{\mathrm{score}} = \frac{1}{|Q|} \sum_{q \in Q_{\mathrm{score}}} \frac{1}{K_q - 1} \sum_{k=1}^{K_q-1} (\hat{p}_q^{(k)} - \hat{t}_q^{(k)})^2
$$

**smooth_brier**：

$$
\mathcal{L} = \mathcal{L}_{\mathrm{CE}}^{\mathrm{LS}} + \lambda_b \cdot \mathcal{L}_{\mathrm{Brier}}
$$

- 标签平滑后的 CE：将 one-hot 标签 $t_q$ 与均匀分布混合，$\tilde{t}_q^{(k)} = (1-\varepsilon) \cdot t_q^{(k)} + \varepsilon / K_q$，$\varepsilon$ = `CLEF_LABEL_SMOOTHING`（默认 0.1）。
- Brier 分数（所有问题类型均参与），权重 $\lambda_b$ = `CLEF_BRIER_WEIGHT`（默认 1.0）。

$$
\mathcal{L}_{\mathrm{Brier}} = \frac{1}{|Q|} \sum_{q \in Q} \frac{1}{K_q} \sum_{k=1}^{K_q} (p_q^{(k)} - \tilde{t}_q^{(k)})^2
$$

**ce_rps**：

$$
\mathcal{L} = \mathcal{L}_{\mathrm{CE}} + \lambda_r \cdot \mathcal{L}_{\mathrm{RPS}}^{\mathrm{score}}
$$

- 基础项为无标签平滑的 plain log_score（`noul` 2 列二分类 log-score，`choice` $K{+}1$ 列含 abstain 列，`score` $L$ 列有序）。
- RPS 仅作用于 `score` 类问题，权重 $\lambda_r$ = `OMNIJEV_RPS_WEIGHT`（默认 0.5）。
- 与 `distill_rps` 的 RPS 不同，此处不做 per-row 归一化（不除以 $K_q{-}1$）：

$$
\mathcal{L}_{\mathrm{RPS}} = \frac{1}{|Q|} \sum_{q \in Q_{\mathrm{score}}} \sum_{k=1}^{K_q} (\hat{p}_q^{(k)} - \hat{t}_q^{(k)})^2
$$

**scoring**：

$$
\mathcal{L} = \mathcal{L}_{\mathrm{CE}}
$$

- 仅公共项，无附加校准项。适用于不需要模型专属损失的通用场景。



## 准确率

`ScoringTrainer` 在训练和验证期间自动计算两个 accuracy 指标，均记录在训练日志中，无需额外配置：

- `acc`**（per-question）**：对每个问题的选项集做 masked argmax 得到预测，与 gold（`target_probs` 的 argmax）比对——每个问题独立计分。
- `record_acc`**（per-record）**：全对才算对的 record 级 accuracy——一个 record 的所有问题均预测正确时该 record 才计为正确，否则计为错误。对多问题联合解码的模型尤其有意义。



## 温度校准

`temperature_calibration` 回调在训练结束后、最终保存前，于**验证集**上对 decision 模型做**后训练温度校准**（post-training temperature scaling）——让模型输出的置信度数字变得"诚实"（说 80% 把握的题，实际正确率约八成）。

### 为什么需要校准

微调后的模型普遍存在**过度自信**或**信心不足**：softmax 概率偏离真实正确率。温度缩放用一个标量 $T$ 修正 logits：$p = \mathrm{softmax}(z/T)$。由于 $T$ 不改变 logits 间的相对大小，**argmax（预测选项、accuracy）完全不变**，只重塑概率分布的"尖锐程度"——T > 1 拉平分布（降信心），T < 1 拉尖分布（增信心）。下游若拿 confidence 做阈值、排序或风险加权，校准是这些数字可用的前提。

### 触发与跳过条件

**自动启用**：`task_type=decision`时自动挂载，无需手动传参。也可显式指定：

```bash
--callbacks temperature_calibration
```

**静默跳过**（温度保持出厂/加载值，不报错）：

- head 不携带温度 buffer（如 joint schema 类头）；
- 训练器没有 eval_dataset；
- 验证集收集到的总题数 < 10（`SWIFT_CALIBRATION_MIN_ITEMS` 可调）；
- logits 收集阶段抛出异常。

**前提**：需要验证集。各示例脚本的 `--split_dataset_ratio 0` 关闭了自动切分，如需校准请改为 `--split_dataset_ratio 0.1`（从训练集按整 record 切 10% 做验证），或显式传 `--val_dataset`。

### 校准原理（两阶段拟合）

温度不是单一标量，而是**全局 × 每题型**的分解结构：

1. **Stage 1**：把全部问题（noul / choice / score 池化）合在一起拟合一个全局温度 `head_temperature`（$T_h$），捕捉模型整体的"锐度"偏差；
2. **Stage 2**：logits 先除以 $T_h$，再对每个题型单独拟合相对温度 $T_r^{\mathrm{kind}}$，捕捉题型特有的残差；
3. 线上生效温度为二者乘积：$T^{\mathrm{kind}} = T_h \cdot T_r^{\mathrm{kind}}$，最终被夹取到 0.05~20 之间。

拟合目标（最小化对象）由 `SWIFT_CALIBRATION_LOSS` 选择。设 $p = \mathrm{softmax}(z/T)$ 为校准后概率（masked，仅真实选项参与归一化），目标分布为 $t$，两种损失的目标分别为：

$$
\mathcal{L}_{\mathrm{Brier}} = \sum_k \left( p_k - t_k \right)^2 \qquad \mathcal{L}_{\mathrm{NLL}} = -\sum_k t_k \log p_k
$$

| 损失            | 求解器                            | 特点                                |
| ------------- | ------------------------------ | --------------------------------- |
| `brier`（默认）  | 粗网格（0.05~10, 50 步）+ 黄金分割         | 无 scipy/LBFGS 依赖，有界梯度，对噪声稳健       |
| `nll`         | LBFGS + strong_wolfe 线搜索       | 对"高置信但答错"惩罚更重，更激进地压制过度自信         |

**样本门槛**：总题数不足 10 条不启动校准（`SWIFT_CALIBRATION_MIN_ITEMS` 可调）；启动后某题型单独不足 10 条，该题型保持 $T_r = 1$（只校准够数的题型）。少量样本上拟合温度会被偶然模式主导，保持默认 T = 1（不修正）比错误修正更安全。

**报告指标（2-fold 交叉验证）**：为避免"用拟合数据给自己打分"的乐观偏差，日志里的 accuracy / ECE / Brier / NLL 是 **out-of-fold** 的——验证 record 按奇偶分两折，每折的温度在对面那折上拟合，再用来给本折打分。注意：**写进 checkpoint 供线上使用的温度仍是用全部验证数据拟合的**（生产估计），CV 只影响日志口径。同一条 record 的多道题总是落在同一折，避免信息泄漏。

### 日志解读

训练开始时先输出 base 基线（`on_train_begin`，用出厂/加载温度在验证集上评估，纯报告不写入）：

```
temperature_calibration: base metrics (pre-training, n=520): accuracy=0.6231, ece=0.1523, brier=0.2045, nll=1.1023
```

训练结束、校准完成后输出：

```
temperature_calibration done (loss=brier, head_T=1.412): noul: T=1.523 (Brier 0.1823 -> 0.1102, n=180); choice: T=1.298 (Brier 0.2151 -> 0.1534, n=220); score: T=1.611 (Brier 0.2401 -> 0.1620, n=120)
temperature_calibration CV (out-of-fold): accuracy=0.8077, ece=0.0311, brier=0.1420, nll=0.5621
temperature_calibration: base (pre-training, n=520) vs tuned (out-of-fold): accuracy 0.6231 -> 0.8077, ece 0.1523 -> 0.0311, brier 0.2045 -> 0.1420, nll 1.1023 -> 0.5621
temperature_calibration: written to ['output/scoring_head.json', ...]
```

- 第一行：每题型的最终 T、校准前后 in-sample Brier、样本数；
- 第二行：out-of-fold 指标。**accuracy 校准前后必然不变**（温度不改变 argmax），它是对照项；**ECE 是校准是否生效的最直接指标**（纯校准误差，不参与温度拟合）；
- 第三行：训练前 base vs 训练+校准后对比，量化整次微调的收益。

### 持久化与生效

拟合好的温度写入 head 的非持久化 buffer，并通过 `save_pretrained` 序列化到 `output_dir` 和最后 checkpoint 目录的 **`scoring_head.json`**（不进 safetensors，JSON 人类可读）。加载 checkpoint 时由 `maybe_load_trained_scoring_head` → `_load_calibration_meta` 自动恢复，线上推理的概率即为**校准后**温度下的输出，无需任何额外部署步骤。

对 THX-02，拟合出的 `head_temperature` × 各题型温度作用在模型自带的 `decision_config.json` 校准温度**之上**；没有 eval 集时二者保持 1.0，推理概率与发布版的校准完全一致。

### 多卡（DDP）下的行为

DDP 训练时验证集会被分片到各 rank（每个 rank 只看到约 1/world_size 的题），回调对此做了两层处理：

- **收集阶段**：各 rank 在自己的分片上前向收集 logits/target/mask 后，通过 `all_gather_object` 合并成**全量验证集**（record_id 按 rank 偏移防止 CV 分折碰撞）——保证温度在全量数据上拟合，而非某个分片；
- **拟合与写盘阶段**：仅主进程（rank 0）拟合温度、写 `scoring_head.json` 并输出日志，其余 rank 在 gather 后直接返回——保证落盘值与日志值一致、且结果确定。

### 环境变量

| 环境变量                        | 取值            | 默认     | 说明                            |
| --------------------------- | ------------- | ------ | ----------------------------- |
| `SWIFT_CALIBRATION_LOSS`    | `brier` / `nll` | `brier` | 拟合目标（非法值回退 brier 并告警）         |
| `SWIFT_CALIBRATION_MIN_ITEMS` | 正整数           | `10`   | 启动校准 / 单题型拟合的最少样本门槛           |

环境变量为进程级，多机训练需保证每个节点都已 export；其取值不会记录进 `args.json`，复现实验时请注意留存。

```bash
# 示例：切到 NLL 拟合目标，降低样本门槛
export SWIFT_CALIBRATION_LOSS=nll
export SWIFT_CALIBRATION_MIN_ITEMS=5
USE_SWIFT_V5=0 swift sft --task_type decision ... --split_dataset_ratio 0.1
```



## 数据集格式

每个模型有自己的原始 JSONL schema，预处理器将其归一化为统一内部契约。

### 单问题逐行 schema

**适用 `--model_type`：`jev`、`generic_decision`（`kev` 为其纯文本变体、`laya` 为其双向编码器变体，见下文「变体」）**

此类模型**每个前向只评分一个问题**。含多个问题的 record 会被展开为每问题一行。

```json lines
{"state": "The sky is blue.", "questions": [{"kind": "noul", "question": "Is the sky blue?", "gold": 1}]}
{"state": "A review: the product arrived late.", "questions": [{"kind": "choice", "question": "Classify sentiment.", "options": ["positive", "negative", "neutral"], "gold": 1}]}
{"state": "some text to rate", "questions": [{"kind": "score", "question": "Rate quality.", "gold": [0.05, 0.1, 0.15, 0.4, 0.2, 0.1]}]}
```

- `state`：字符串（待评估的文本状态），也可以是 dict 或 JSON 对象。
- `questions`：问题 dict 列表。每项含 `kind`、`question`（文本）、`options`（仅 `choice` 需要；`noul` 和 `score` 使用固定 canonical 选项）、`gold`。
- `gold`：`noul` — int（0 = 否，1 = 是）；`choice` — int 选项索引；`score` — int 档位索引或完整软分布（float 列表，用于蒸馏）。

> **Canonical 选项**：JEV 对 `noul`/`score` 强制固定 canonical 选项并忽略调用方传入的选项文本，只有 `choice` 使用调用方选项。预处理器完整遵循此行为。

#### `kev` 变体

`kev` 使用同一结构（每前向一题、逐行展开，每行 = 状态 + 该问题的分支，普通因果序列，无需 branch mask），但为**纯文本**模型（`state` 不支持图像/视频），问题字段有原生别名：

```json lines
{"state": "The sky is blue.", "questions": [{"instr": "Is the sky blue?", "options": ["false", "true"], "label": 1}]}
{"state": "A review: late and damaged.", "questions": [{"instr": "Sentiment?", "options": ["positive", "negative", "neutral"], "label": 1}]}
{"state": "some text to rate", "questions": [{"instr": "Rate quality.", "options": ["0", "1", "2", "3", "4", "5"], "label": 4}]}
```

- `questions`：问题 dict 列表。原生字段为 `instr`（问题文本）、`options`（选项文本列表）、`label`（正确选项的**索引**）；统一 schema 的 `kind`/`question`/`gold` 也被接受。
- 未提供 `kind` 时按选项集推断：true/false 风格二元 → `noul`；全数字选项 → `score`；其余 → `choice`。
- **adapter-only 仓库**：仓库不含 config.json / 底座权重，`--model` 传底座、`--adapters` 传该仓库，并通过 `KEV_HEAD` 指向 adapter 目录下的 `head.pt`（见 `examples/v4/train/decision/kev.sh`）。

#### `laya` 变体

`laya` 与 `kev` 一样每个前向只评分一个问题，但底座是**双向编码器**（ModernBERT-large）而非因果 LLM：每行构成为 `问题 + 各选项的 <mask> 标记 + state`，头读取每个 `<mask>` 处的隐状态并打分。纯文本、**非自回归**（完全不生成）。除上方的统一 schema 外，还接受 `rl_common.encode_record` 的 laya 原生语料格式（选项文案与 checkpoint 训练分布逐字节一致）：

```json lines
{"state": "Hi, we were billed twice for March.", "qs": [{"t": "choice", "ins": "Which department?", "crit": {"billing": "invoices, payments, refunds", "technical": "bugs, outages", "other": "everything else"}, "y": 0}]}
{"state": "The refund arrived.", "qs": [{"t": "noul", "ins": "Customer is satisfied?", "y": 1}]}
{"state": "Urgent complaint.", "qs": [{"t": "score", "ins": "How urgent?", "crit": ["low", "high"], "soft": [0.25, 0.75]}]}
```

- `qs`：问题列表，原生字段为 `t`（类型）、`ins`（问题文本）、`crit`（选项定义 —— `choice` 渲染为 `'id: criteria'`，`score` 渲染为 `'level i: criteria'`，`noul` 使用固定 false/true 文案）与 `y`（gold 下标）或 `soft`（软分布）。
- 也接受统一 schema（`questions` + `kind`/`question`/`options`/`gold`），选项文案原样透传。
- 仓库自带三个 checkpoint（根目录英文 / `typed-decisions/` / `multilingual/`），用 `LAYA_CHECKPOINT` 选择其一。训练须加 `--tuner_type full` —— 编码器无生成头，默认的 LoRA/PeftModel 因果封装不适用（见 `examples/v4/train/decision/laya.sh`）。

#### `startlux` 变体

`startlux` 每个前向评分一个问题，多模态（state 文本 + 至多 8 张图），通过选项**字母** read-out 打分。接受**原生 System One `/v1/systemone` schema**（官方决策服务器的请求格式，形状与 THX-02 的 Decisions API 一致）以及统一 schema：

```json lines
{"state": {"ticket": "I was charged twice for order #4411."}, "questions": {"team": {"type": "choice", "instructions": "Which team should handle this ticket?", "criteria": {"billing": "Payments and refunds", "shipping": "Delivery", "technical": "App and login"}}, "urgent": {"type": "noul", "instructions": "Should this be answered today?"}, "severity": {"type": "score", "instructions": "How severe?", "criteria": ["cosmetic", "annoying", "blocks the customer"]}}, "answers": {"team": "billing", "urgent": true, "severity": 2}}
{"state": "Look at the image.", "images": ["http://modelscope-open.oss-cn-hangzhou.aliyuncs.com/images/animal.png"], "questions": {"kind": {"type": "choice", "instructions": "What is in the image?", "criteria": {"cat": "a cat", "dog": "a dog"}}}, "answers": {"kind": "cat"}}
{"state": "A review: late and damaged.", "questions": {"topic": {"type": "choice", "instructions": "Pick the topic.", "criteria": {"Technology": null, "Sports": null}}}, "targets": {"topic": [0.3, 0.7]}}
```

- `state`：字符串或任意 JSON 值（非字符串 state 渲染为 JSON，长数组带 `_index` 标注，与官方引擎逐字节一致）。
- `questions`：以问题 ID 为键的 dict。每个值含 `type`（`noul`/`choice`/`score`）、`instructions`（`choice`/`score` 必填；`noul` 默认 "Which answer fits the evidence?"）与 `criteria` —— `choice` 为 `{选项: 描述或 null}`（按给出顺序，2–26 个选项），`score` 为由低到高的档位描述列表（2–10 档），`noul` 可选 `{"true": ..., "false": ...}` 描述（选项渲染为 yes/no）。
- choice 问题上的 `"allow_none": true` 会追加官方服务器内部添加的额外 **"None of the above"** 选项（gold 写 `"none"` 即解析到它）。
- `answers` / `targets`：按问题 ID 给 gold —— 选项 key、选项下标、`noul` 的 bool（`true` = yes），或按选项顺序的完整分布（`targets` 用于蒸馏）。
- `images`：可选的图像路径/URL 列表（至多 8 张），放在 state 的 `<image>` 标记处，或置于无标记 state 之前。
- AutoThink 的门控/思考循环（顶部概率低于门控时先生成一段思考再重读并混合）是官方 `startlux-decide` 包的推理编排；swift 集成覆盖**单遍 read-out**（官方 `think_mode: never`），这也是训练路径。



### 多问题联合 schema

**适用 `--model_type`：`clef`**（全部 decision 模型中唯一的多问题单前向路径）

此类模型在**单次前向中联合解码一个 record 的所有问题**。

```json lines
{"id": "clef_noul", "state": {"text": "The sky is blue.", "lang": "en"}, "questions": {"is_blue": {"type": "noul", "instructions": "Is the sky blue?"}}, "answers": {"is_blue": true}}
{"id": "clef_choice", "state": "A review: the product arrived late.", "questions": {"sentiment": {"type": "choice", "instructions": "Classify sentiment.", "criteria": {"positive": "Good", "negative": "Bad", "neutral": "Mixed"}}}, "answers": {"sentiment": "negative"}}
{"id": "clef_score", "state": {"doc": "some text"}, "questions": {"quality": {"type": "score", "instructions": "Rate quality.", "criteria": ["terrible", "poor", "ok", "good", "great"]}}, "answers": {"quality": 3}}
```

- `state`：字符串或 dict（渲染为 SCHEMA FIELDS 布局）。
- `questions`：以问题 ID 为键的 dict。每个值含 `type`（`noul`/`choice`/`score`）、`instructions`、`criteria`（选项定义：`choice` 为 dict，`score` 为 list）。
- `answers`：以问题 ID 为键的 dict，给出 gold 答案（`noul` — bool；`choice` — key 字符串；`score` — int 索引）。



### 多模态 schema

**适用 `--model_type`：`omnijev`**

此类模型**每个前向只评分一个问题**，在**多模态**状态（图像或预合成的视频 mosaic）上进行。

```json lines
{"state": "Look at the image.", "images": ["http://example.com/animal.png"], "questions": [{"type": "noul", "instructions": "Is there an animal?", "gold": true}]}
{"images": ["http://example.com/animal.png"], "questions": [{"type": "choice", "instructions": "What is in the image?", "options": [{"key": "cat", "text": "a cat"}, {"key": "dog", "text": "a dog"}], "gold": "cat"}]}
{"images": ["http://example.com/animal.png"], "questions": [{"type": "score", "instructions": "How clear?", "levels": ["blurry", "ok", "sharp"], "gold": "sharp"}]}
{"images": ["http://example.com/animal.png"], "questions": [{"type": "choice", "instructions": "Which region?", "options": [{"key": "left", "region": {"box": [0, 0, 100, 100]}}, {"key": "none", "abstain": true}], "gold": "left"}]}
```

- `state`（可选）：文本状态。省略时图像即为状态。
- `images`：图像路径或 URL 列表。
- `questions`：问题 dict 列表。每项含 `type`、`instructions` 及类型相关字段：
  - `noul`：`gold` 为 bool。
  - `choice`：`options` 为 `{key, text}` 或 `{key, region}` 或 `{key, abstain: true}` 列表。`gold` 为 key 字符串。
  - `score`：`levels` 为档位标签列表。`gold` 为档位标签字符串。
- `videos`：视频路径列表。**注意**：训练/推理模板不会在线解码原始视频文件，必须先离线调用 `swift.model.omnijev_media.video_state(path)` 把原始视频转成 `{"images": ["mosaic.jpg"], "video": {...}}` 状态再传入。`video_state` 调用 `ffmpeg`/`ffprobe` 将视频均匀采样 16 帧、合成 4×4 mosaic 图像 + 时间戳元数据。直接传入原始视频路径会报错。



### THX-02

THX-02 在**单次非因果前向中联合读取一条记录的全部问题**，输入格式与 Decisions API 请求一致。图像为可选项，可与任意问题类型组合。

```json lines
{"state": "I was charged twice, please refund the extra payment!", "questions": {"team": {"type": "choice", "instructions": "Which team should handle this?", "criteria": {"billing": "Charges and refunds", "support": "Technical problems"}}, "refund": {"type": "noul", "instructions": "Does the customer ask for a refund?"}, "anger": {"type": "score", "instructions": "How frustrated is the customer?", "criteria": ["calm", "annoyed", "angry"]}}, "answers": {"team": "billing", "refund": true, "anger": 1}}
{"state": {"order": 48213, "status": "delivered"}, "questions": {"route": {"type": "choice", "criteria": {"shipping": "Lost or late deliveries", "billing": "Payments"}}}, "answers": {"route": "shipping"}}
{"state": "A cafe raised the latte price from $4 to $5; daily sales fell from 300 to 200 cups.", "questions": {"revenue": {"type": "choice", "instructions": "What happened to daily revenue?", "criteria": {"up": "Increased", "same": "Unchanged", "down": "Decreased"}}}, "targets": {"revenue": [0.02, 0.08, 0.9]}}
{"state": "Look at the image.", "images": ["http://modelscope-open.oss-cn-hangzhou.aliyuncs.com/images/animal.png"], "questions": {"kind": {"type": "choice", "instructions": "What is in the image?", "criteria": {"cat": "a cat", "dog": "a dog"}}}, "answers": {"kind": "cat"}}
```

- `state`：字符串或任意 JSON 值。
- `questions`：以问题 ID 为键的字典；每项包含 `type`（`noul`/`choice`/`score`）、可选的 `instructions` 和 `criteria`（`choice` 为 `{选项: 描述}`，保持给定顺序；`score` 为档位描述列表；`noul` 可选 `{"false": ..., "true": ...}` 描述）。
- `answers`：每个问题 ID 的 gold：选项 key、选项下标、`noul` 的 bool，或按选项顺序给出的完整分布。也可用 `targets` 给出软分布（例如蒸馏时教师模型的概率）。
- `images`：可选，图像路径、URL 或 data URI 列表。

### THX-03

THX-03 使用与 [THX-02](#thx-02) 相同的数据格式：每条记录一个问题字典，全部问题在单次前向中读取：

```json lines
{"state": "I was charged twice, please refund the extra payment!", "questions": {"team": {"type": "choice", "instructions": "Which team should handle this?", "criteria": {"support": "Technical problems", "billing": "Charges and refunds"}}, "refund": {"type": "noul", "instructions": "Does the customer ask for a refund?"}, "anger": {"type": "score", "instructions": "How frustrated is the customer?", "criteria": ["calm", "annoyed", "angry"]}}, "answers": {"team": "billing", "refund": true, "anger": 1}}
{"state": "Look at the image.", "images": ["http://modelscope-open.oss-cn-hangzhou.aliyuncs.com/images/animal.png"], "questions": {"animal": {"type": "noul", "instructions": "Is there an animal in the image?"}}, "targets": {"animal": [0.95, 0.05]}}
```

- `noul` 的选项顺序为 `[true, false]`，因此软目标写作 `[P(true), P(false)]`（与 THX-02 的顺序相反）。以 bool 给出的 gold 不受顺序影响。
- 形如 `{"messages": [{"role": ..., "content": ...}]}` 的 `state` 按对话读取，图像通过 `images` 字段传入。
- 每个问题最多 255 个选项；选项名不能包含 `<|`。

### H2O

H2O 使用自己的请求格式：`questions` 是**列表**，一次前向只读一个问题，readout 取 `Answer:` 预填前缀最后一个 token（即下一个待生成位置）的隐状态，与固定的 255 行 label 矩阵做点积。

```json lines
{"state": "I was charged twice for the same order.", "questions": [{"type": "choice", "instructions": "Which team should handle this?", "criteria": {"billing": "Charges and refunds", "support": "Technical problems"}}, {"type": "noul", "instructions": "Does the customer ask for a refund?"}], "answers": {"0": "billing", "1": false}}
{"state": {"order": 48213, "status": "delivered"}, "questions": [{"type": "score", "instructions": "How late is the parcel?", "criteria": ["on time", "a day late", "later"]}], "gold": 1}
```

- `state`：字符串或任意 JSON 值；结构化 state 以紧凑 JSON 渲染进 prompt。
- `questions`：列表；每项含 `type`（`noul`/`choice`/`score`）、可选的 `instructions` 和 `criteria`（`choice` 为 `{选项名: 描述}`，保持给定顺序；`score` 为档位描述列表；`noul` 可省略）。
- gold 可写在题目内（`gold`/`answer`/`label`/`target`），或在记录级用 `answers`/`golds`/`targets`（列表题目按**下标**、字典题目按 key 索引）。取值可以是选项名、下标，或按选项顺序的完整分布。
- 与 THX-02 的差异：`questions` 是列表而非字典；选项渲染为 `A) 选项名: 描述`，字母只是展示，readout 的 255 行按 `criteria` 顺序与选项一一对应；每条记录只渲染一个问题。

### D3-Flash

D3-Flash 使用通用 JSONL 加载器。每行包含一个 `state` 和一个 `questions` 列表，`D3Preprocessor` 将列表展开为每题一条样本。

```json lines
{"state":"订单已付款，尚未发货。","questions":[{"kind":"choice","question":"选择订单状态","options":["paid: 已付款","shipped: 已发货"],"gold":[1,0]},{"kind":"noul","question":"订单是否已发货？","gold":[1,0]}]}
```

`choice` 按展示顺序列出 1–255 个选项文本，`noul` 默认按 `false, true` 排列，`score` 列出 2–10 个互异的有序等级。`gold` 可以是从 0 开始的下标，也可以是按选项顺序排列的分布。同一文件内的字段类型应一致。混用硬标签与软标签时，将硬标签写成 one-hot 数组；混用文本和结构化状态时，将结构化状态写成 JSON 字符串。训练集和验证集先按原始记录划分。

## 训练

ms-swift 为每个已接入模型提供训练脚本 `examples/v4/train/decision/<model_type>.sh`（使用**本地 mini 数据集**，无需联网下载），通过 `--external_plugins examples/v4/train/decision/dataset.py --dataset <model_type>_decision` 加载本地数据；同时支持使用**远程数据集**（`--dataset open_jev_<model_type>:all`，需在线下载 Open-Jev 语料）。两种方式仅数据来源不同，其余参数完全一致，详见[数据集](#数据集)章节。各模型的完整可运行命令（含 `--adapters` 路径获取、头制品环境变量导出等）见对应脚本。

通用数据集不绑定模型：[SWE-Decision](https://modelscope.cn/datasets/uchicagobooth/SWE-Decision)（17.26M 条、压缩后 15 GiB，`routing` 与 `programming` 两个任务）以 `--dataset swe_decision:programming` 或 `--dataset swe_decision:routing` 加载，`swe_decision_val` / `swe_decision_test` 为其 validation / test 切分；每条记录转为一道 `choice` 题，标签是多模型集成给出的逐选项概率。配套脚本 `examples/v4/train/decision/swe_decision.sh` 以 `--model_type generic_decision` 在任意因果 LM 上训练；请用 `--streaming true` 读取，`#N` 只在流式模式下限制保留的行数；hub 上所有分片都以 `programming` 命名，`routing` 行靠 `task` 列过滤得到，流式取前几条 `routing` 也要先扫过大量 `programming` 行。

### 命令骨架

所有 decision 模型共用同一条命令骨架——`--model` / `--model_type` / `--loss_type` 的取值见[支持模型](#支持模型)表格：

```bash
USE_HF=0 \
CUDA_VISIBLE_DEVICES=0 \
USE_SWIFT_V5=0 swift sft \
    --model <模型或底座，见支持模型表格> \
    --model_type <model_type> \
    --task_type decision \
    --loss_type <损失，默认值见支持模型表格> \
    --dataset open_jev_<model_type>:all \
    --torch_dtype bfloat16 \
    --num_train_epochs 1 \
    --per_device_train_batch_size 1 \
    --learning_rate 1e-4 \
    --gradient_accumulation_steps 4 \
    --gradient_checkpointing true \
    --logging_steps 1 \
    --save_steps 50 \
    --save_total_limit 2 \
    --max_length 4096 \
    --split_dataset_ratio 0 \
    --output_dir output \
    --dataloader_num_workers 1
```

关键参数：

- `--model` / `--model_type` / `--loss_type` — 取值及各模型默认损失见[支持模型](#支持模型)表格
- `--task_type decision` — 路由到 `ScoringTrainer` + decision data collator
- `--adapters` — 发布为 adapter 的模型传该 adapter 路径以续训（is_trainable=True）
- 头制品不在底座目录的模型（adapter-only 仓库）需先导出环境变量指向头制品，见[头制品环境变量覆盖](#头制品环境变量覆盖)
- 使用 branch 缓存机制的模型还需 `export MSO_BRANCH_CKPT=1` 且 `--gradient_checkpointing false`，见[下方说明](#omnijev-mso-branch-ckpt-gradient-checkpointing)
- `--split_dataset_ratio 0` — 示例脚本默认关闭验证集切分；如需训练后温度校准，改为 `0.1` 或显式传 `--val_dataset`

### THX-02

THX-02 在同一个仓库中发布已合并的底座与 readout 头，因此在其上训练新的 LoRA，readout 联合训练：

```bash
MODELSCOPE_ENDPOINT=https://www.modelscope.ai \
USE_HF=0 \
CUDA_VISIBLE_DEVICES=0 \
USE_SWIFT_V5=0 swift sft \
    --external_plugins examples/v4/train/decision/dataset.py \
    --model HAL-X/THX-02 \
    --model_type thx02 \
    --task_type decision \
    --loss_type distill_rps \
    --dataset thx02_decision \
    --tuner_type lora \
    --target_modules all-linear \
    --freeze_vit true \
    --torch_dtype bfloat16 \
    --attn_impl sdpa \
    --num_train_epochs 1 \
    --per_device_train_batch_size 1 \
    --learning_rate 1e-4 \
    --lora_rank 16 \
    --lora_alpha 32 \
    --gradient_accumulation_steps 4 \
    --gradient_checkpointing true \
    --logging_steps 1 \
    --save_steps 50 \
    --save_total_limit 2 \
    --max_length 8192 \
    --split_dataset_ratio 0 \
    --output_dir output \
    --dataloader_num_workers 1
```

关键参数：

- `--model_type thx02` — 从 THX-02 自带的 `config.json`（`backbone_config`）读取底座配置，将 full attention 层切换为对非 padding token 的双向注意力，并把 readout 挂载为 `scoring_head`
- `--loss_type distill_rps` — 对目标分布（one-hot gold 或教师软概率）的 KL + `score` 问题上的 RPS
- `--target_modules all-linear` — 仅匹配语言模型的投影层；readout 直接训练（不经 LoRA），保存为 `scoring_head.safetensors`
- 不支持 packing / `--padding_free`：非因果注意力会让打包在一起的记录互相可见。二者在解析参数阶段（加载模型之前）即被拒绝
- 记录永不截断：超过 `--max_length` 的记录会抛出 `MaxLengthError`（与默认 `--truncation_strategy raise` 下其他超长样本一样被跳过），无论 `--truncation_strategy` 设为何值，因为截断会丢失问题或图像 patch 并使所有 readout 位置错位
- 图像分辨率：图像上限为 `decision_config.json` 中的 `max_pixels`（THX-02 训练时的上限），下限为 65536 像素。`--max_pixels` 先生效，因此可以把分辨率降低到该下限，但不能超过上限

### THX-03

```bash
# LoRA
sh examples/v4/train/decision/thx03.sh
# 用训练后的 checkpoint 推理
USE_SWIFT_V5=0 swift infer --adapters output/vx-xxx/checkpoint-xxx \
    --external_plugins examples/v4/train/decision/dataset.py --val_dataset thx03_decision
# 合并 adapter，得到可独立使用的 checkpoint
USE_SWIFT_V5=0 swift export --adapters output/vx-xxx/checkpoint-xxx --merge_lora true --output_dir thx03-merged
```

- `--model_type thx03` — 从同一个 `model.safetensors` 加载底座与打分头。state 只能看到自身；问题可以看到 state 以及彼此。该 mask 需要 `--attn_impl sdpa`
- `--tuner_type lora` 训练 LoRA 与打分头，`--tuner_type full` 训练语言模型与打分头（加 `--freeze_vit false` 可同时训练视觉塔）
- 与 THX-02 相同：拒绝 `--packing` / `--padding_free`，超长记录抛出 `MaxLengthError`
- 图像分辨率以 `config.json` 中的 `media.images_kwargs.size` 为界。`--max_pixels` 可以降低分辨率，但不能提高

**不参与训练的部分。** Engram 表、Proof 头、取值搜索头和 box 头在加载时跳过，也不会写入 checkpoint。它们针对发布版的底座权重拟合，与微调后的底座不匹配，请勿复制过去。全量 checkpoint 与合并后的 checkpoint 保持发布版的张量命名，可在关闭这些部分后用 `thx03` 库加载：

```python
from thx03 import THX
thx = THX.load("thx03-merged", proof=False, extract=False, engram=False)
```

该库只读取训练后的权重。swift 拟合的温度保存在 `scoring_head.json` 中，swift 加载时会应用，该库不会应用。

### H2O

H2O 的发布仓库同时包含底座、已合并的发布版 LoRA 与 255 行 readout。在其上训练新 LoRA 时 readout 保持固定（`label_rows` 以 buffer 保存，不参与训练），只有 LoRA 更新。

H2O 的请求格式与 THX-02 不同（`questions` 为列表），需要先用一个外部插件注册数据集（样例数据与训练脚本不在仓库内分发）：

```python
# h2o_dataset.py
from swift.dataset import DatasetMeta, register_dataset
from swift.dataset.preprocessor.decision import H2OPreprocessor

register_dataset(
    DatasetMeta(dataset_name='h2o_decision', dataset_path='data/h2o.jsonl',
                preprocess_func=H2OPreprocessor()),
    exist_ok=True)
```

```bash
USE_HF=0 \
CUDA_VISIBLE_DEVICES=0 \
USE_SWIFT_V5=0 swift sft \
    --external_plugins h2o_dataset.py \
    --model h2oai/h2o-lightning-4b \
    --model_type h2o \
    --task_type decision \
    --loss_type scoring \
    --dataset h2o_decision \
    --tuner_type lora \
    --target_modules q_proj k_proj v_proj o_proj in_proj_qkv in_proj_z in_proj_a in_proj_b out_proj gate_proj up_proj down_proj \
    --lora_rank 64 \
    --lora_alpha 128 \
    --freeze_vit true \
    --torch_dtype bfloat16 \
    --attn_impl sdpa \
    --num_train_epochs 1 \
    --per_device_train_batch_size 1 \
    --learning_rate 1e-5 \
    --gradient_accumulation_steps 8 \
    --gradient_checkpointing true \
    --logging_steps 1 \
    --save_steps 50 \
    --save_total_limit 2 \
    --max_length 4096 \
    --split_dataset_ratio 0 \
    --output_dir output \
    --dataloader_num_workers 1
```

关键参数：

- `--model_type h2o` — 按 checkpoint 自带的 `config.json`（`qwen3_5`）加载 hybrid 底座，并把 `label_rows.safetensors` 挂载为 `scoring_head`；读头无参数，只有 LoRA 参与训练
- `--loss_type scoring` — 255 个答案码上的 masked soft cross-entropy
- 发布权重**已包含** H2O 的 LoRA，不要再把模型目录里的 adapter 传给 `--adapters`，否则会叠加两次
- 不支持 packing / `--padding_free`（单题单序列）；记录永不截断，超过 `--max_length` 抛 `MaxLengthError`
- 注意力模式跟随 checkpoint 自带的 `serve_config.json`（`two_way.default = bidirectional`），即**默认双向**，gated-deltanet 层保持因果；`H2O_TWO_WAY=1/0` 可显式覆盖（`1` 双向、`0` 单向）
- 双向需要 `transformers>=5.13.0`，低版本只能用 `H2O_TWO_WAY=0` 走单向；两种模式的 per-kind 温度分别取自 `two_way.temperature` 与顶层 `temperature`，不要混用
- 训练输出目录包含 adapter、`scoring_head.safetensors`（255 行 readout）与 `scoring_head.json`（`head_temperature` + per-kind `temperatures`）

### D3-Flash

D3-Flash 从发布目录加载 Qwen3.5 骨干和 `readout.safetensors`。示例按 Qwen3.5 的多模态架构映射选择语言骨干中的 LoRA 目标层，并同时更新 255 行 FP32 读出头。使用 `transformers>=5.13.1`，在仓库根目录运行以下命令，将 `--model` 替换为本地模型目录。

```bash
swift sft \
    --model /path/to/d3-flash \
    --model_type d3 --task_type decision \
    --external_plugins examples/v4/train/decision/dataset.py \
    --dataset d3_decision --val_dataset d3_decision_val --split_dataset_ratio 0 \
    --tuner_type lora --tuner_backend peft \
    --lora_rank 8 --lora_alpha 16 --lora_dropout 0 \
    --loss_type scoring --padding_side left --attn_impl sdpa \
    --torch_dtype bfloat16 --max_length 2048 \
    --gradient_checkpointing true \
    --gradient_checkpointing_kwargs '{"use_reentrant": false}' \
    --per_device_train_batch_size 1 --per_device_eval_batch_size 1 \
    --learning_rate 1e-4 --gradient_accumulation_steps 1 --max_steps 4 \
    --eval_strategy steps --eval_steps 2 --save_steps 2 --logging_steps 1 \
    --output_dir output/d3
```

**关键参数**

- 插件为训练集和验证集注册 `D3Preprocessor`。使用自有数据时，设置 `D3_TRAIN_FILE` 和 `D3_VAL_FILE` 指向对应的 JSONL 文件。
- `--loss_type scoring` 在每道题的有效选项上计算交叉熵，监督目标取自 `target_probs`。
- `--padding_side left` 使批内每道题的最后一个提示词 token 对齐到序列末尾，供读出头打分。`--attn_impl sdpa` 用于双向的 full-attention 层，Gated DeltaNet 层保持因果扫描。
- D3-Flash 每条序列处理一个文本问题，训练时关闭 packing 和 padding-free。提示词超过长度上限时会抛出 `MaxLengthError`。

示例运行 4 个优化步，每 2 步评估并保存一次。也可设置 `D3_MODEL_DIR` 和 `D3_OUTPUT_DIR`，运行[训练脚本](../../../../examples/v4/train/decision/d3.sh)。

加载已合并的 LoRA 导出模型或全量微调 checkpoint 时，将 `--model` 指向对应目录，并传入 `--model_type d3 --task_type decision`。加载器从 `scoring_head.json` 读取决策配置，并恢复训练后的读出头和校准参数。加载未合并的 LoRA checkpoint 时，将 `--model` 指向发布模型，并传入 `--adapters /path/to/checkpoint`。

**左 padding 对齐验证（原始发布权重）**：在训练集群用 `d3_position_parity.py` 对照官方与 Swift 打分路径。三条单独请求的序列宽度为 111、150、176；两组混批中，短 `noul` 请求分别有 39 和 65 个左 padding token。7 条结果的 Top-1 全部一致，最大 logits 绝对误差为 0.0650291，最大概率绝对误差为 0.0026893。

### StartLux

StartLux-Decision v1.1 AutoThink 自带已合并的底座，因此在其上训练全新 LoRA，字母 read-out 联合训练：

```bash
MODELSCOPE_ENDPOINT=https://www.modelscope.ai \
USE_HF=0 \
CUDA_VISIBLE_DEVICES=0 \
USE_SWIFT_V5=0 swift sft \
    --external_plugins examples/v4/train/decision/dataset.py \
    --model StartLuxAI/StartLux-Decision-v1.1-27B-AutoThink \
    --model_type startlux \
    --task_type decision \
    --loss_type distill_rps \
    --dataset startlux_decision \
    --tuner_type lora \
    --target_modules all-linear \
    --freeze_vit true \
    --torch_dtype bfloat16 \
    --attn_impl sdpa \
    --num_train_epochs 1 \
    --per_device_train_batch_size 1 \
    --learning_rate 1e-4 \
    --lora_rank 16 \
    --lora_alpha 32 \
    --gradient_accumulation_steps 4 \
    --gradient_checkpointing true \
    --logging_steps 1 \
    --save_steps 50 \
    --save_total_limit 2 \
    --max_length 8192 \
    --split_dataset_ratio 0 \
    --output_dir output \
    --dataloader_num_workers 1
```

关键参数：

- `--model StartLuxAI/StartLux-Decision-v1.1-{4,9,27}B-AutoThink` — ModelScope 上的 checkpoint（4B / 9B / 27B）；27B 需要多卡或 offload
- `--model_type startlux` — 加载已合并的 Qwen3.5 hybrid 底座，并从目录中的 `decision_config.json`（26 个字母 token id + per-kind 温度）构建字母 read-out 挂载为 `scoring_head`
- `--loss_type distill_rps` — 对目标分布（one-hot gold 或教师软概率）的 KL + `score` 问题上的 RPS
- 记录永不截断：超过 `--max_length` 的记录抛出 `MaxLengthError` —— read-out 位于 prompt 最后一个 token、问题/选项位于尾部，截断会使 read-out 错位到错误的 state 上。请保持足够的 `--max_length`
- 不支持 packing / `--padding_free`（记录会互相 attend）
- **Instant**（prompt 双向注意力）StartLux 目录会被 loader 拒绝 —— 它需要本集成未实现的注意力模式；`--model` 请指向 AutoThink checkpoint



训练后可合并 adapter，供官方决策服务器使用：

```bash
USE_SWIFT_V5=0 swift export --adapters output/checkpoint-xxx --merge_lora true --output_dir output/startlux-merged
```

StartLux 合并后的底座权重不再包含 vLLM 无法加载的 `scoring_head.*`。导出会把训练后的 read-out 写入
`decision_config.json`：`letter_bias` 按 A–Z 顺序保存 26 个偏置，`temperature_by_type` 包含全局和 per-kind
校准温度的乘积，同时保留原目录的 prompt 和 AutoThink 设置。**请保留导出的配置；用原始配置覆盖它会丢失
训练后的 read-out。** 推理需要支持 `letter_bias` 的 `startlux-decide` 版本；旧版本会忽略这些偏置。
计算时先将偏置加到对应字母的 log-probability 上，再除以该问题类型的温度。

### 从零训练任意 CausalLM

`generic_decision` 模型类型允许将任意文本 CausalLM 转为决策模型。与各模型专属路径不同，此路径从 tokenizer 构建随机初始化的 `JevVerbalizerHead`，无需预置头权重：

> `JevVerbalizerHead` **工作原理**：该头是一种轻量级 verbalizer 打分头，不引入额外的神经网络层，而是直接复用底座 CausalLM 的 `lm_logits`。它在每个问题 prompt 的最后一个 token 位置读取 `lm_logits`，做 `log_softmax` 后，按 `kind` 从中抽取对应 verbalizer token 的 log-probability。三种 kind 对应 **24 个固定 verbalizer token**：
>
> - `noul`（2 个）：`false`, `true`
> - `score`（6 个）：`0`, `1`, `2`, `3`, `4`, `5`
> - `choice`（16 个）：`A` … `P`
>
> 每个 verbalizer token 拥有一个可训练的 fp32 bias 标量（共 24 个），再加上 3 个 per-kind 温度参数。前向计算为 `z = (log_prob + bias) / temperature`，随后在问题自己的选项集上做 softmax。`from_tokenizer` 构建路径会从 tokenizer 解析这 24 个 token id，bias 零初始化、温度单位初始化，使其可以直接从随机状态开始与 LoRA adapter 联合训练。

```bash
USE_HF=0 \
CUDA_VISIBLE_DEVICES=0 \
USE_SWIFT_V5=0 swift sft \
    --model Qwen/Qwen2.5-7B-Instruct \
    --model_type generic_decision \
    --task_type decision \
    --loss_type distill_rps \
    --dataset open_jev_jev:all \
    --tuner_type lora \
    --target_modules all-linear \
    --torch_dtype bfloat16 \
    --num_train_epochs 1 \
    --per_device_train_batch_size 1 \
    --learning_rate 1e-4 \
    --lora_rank 8 \
    --lora_alpha 32 \
    --gradient_accumulation_steps 4 \
    --gradient_checkpointing true \
    --logging_steps 1 \
    --save_steps 50 \
    --save_total_limit 2 \
    --max_length 4096 \
    --split_dataset_ratio 0 \
    --output_dir output \
    --dataloader_num_workers 1
```

关键参数：

- `--model <任意 CausalLM>` — 任何 `AutoModelForCausalLM.from_pretrained` 能加载的模型
- `--model_type generic_decision` — 选取 `GenericDecisionLoader`，通过 `JevVerbalizerHead.from_tokenizer` 构建头（从 tokenizer 解析 24 个 verbalizer token id，零初始化 bias，单位温度）
- `--loss_type distill_rps` — KL(target‖model) + 0.5 × RPS（`score`）；或用 `--loss_type scoring` 走无 RPS 项的纯 soft CE
- `--tuner_type lora --target_modules all-linear` — `lm_head` 含于 `all-linear`，适配头所读的 verbalizer 行

头的 24 个 fp32 bias 标量与 LoRA adapter 联合训练——`ScoringTrainer.__init__` 自动重新激活 `scoring_head` 参数（设置 `requires_grad=True`，fp16→fp32）。训练后 checkpoint 含 `adapter_model.safetensors` + `scoring_head.safetensors` + `scoring_head.json`，部署命令：

```bash
USE_SWIFT_V5=0 swift infer \
    --model Qwen/Qwen2.5-7B-Instruct \
    --model_type generic_decision \
    --adapters output/checkpoint-xxx
```

数据格式使用单问题逐行 schema（见[数据集格式](#数据集格式)）。

## 数据集

Decision 模型的数据集有两种来源：**本地数据集**（通过 `--external_plugins` 注册，使用对应的 `ScoringPreprocessor` 子类）和**远程数据集**（SWIFT 内置的 Open-Jev 语料，直接用 `--dataset <名称>` 加载）。

> **重要**：Decision 数据**不能**通过 `--dataset /path/to/file.jsonl` 直接加载。swift 的标准数据加载方法（直接传文件路径，使用 `AutoPreprocessor`）不适用于 decision 数据——`AutoPreprocessor` 不认识 `{state, questions: [{kind, question, options, gold}]}` 这种 schema，会静默走错路径或报错。必须通过 `--external_plugins` 注册一个 Python 插件，用对应的 `ScoringPreprocessor` 子类处理数据。



### 远程数据集（Open-Jev）

SWIFT 将 [Open-Jev](https://www.modelscope.cn/datasets/ZefanCai/Open-Jev) 和 [Open-Jev-v1.1](https://modelscope.cn/datasets/ZefanCai/Open-Jev-v1.1)语料注册为内置远程数据集。无需 `--external_plugins`，直接用 `--dataset <名称>` 即可。


数据集名按 **`open_jev_<model_type>`** 规则命名——每个已接入模型（见[支持模型](#支持模型)表格）都按此约定注册了对应的远程数据集，预处理使用该模型专属的 `ScoringPreprocessor` 子类。使用 v1.1 语料时替换为带 `_v11` 后缀的名称（如 `--dataset open_jev_<model_type>_v11`）。

本文档训练命令中的 `--dataset` 使用远程数据集名称（如 `open_jev_jev`），需要在线下载 `ZefanCai/Open-Jev` 语料。

#### Open-Jev 原始行样例

Open-Jev 数据集中的一行包含一个独立问题记录，字段包括 `kind`、`question`、`state`、`options`、`target`：

```json lines
{"kind": "choice", "question": "What is the capital of France?", "state": "France is a country in Western Europe. Its capital city is Paris.", "options": ["London", "Paris", "Berlin", "Madrid"], "target": [0.1, 0.7, 0.15, 0.05]}
{"kind": "noul", "question": "Is the sky blue during daytime?", "state": "The sky appears blue due to Rayleigh scattering.", "target": [0.1, 0.9]}
{"kind": "score", "question": "Rate the quality of this response.", "state": "The response is mostly accurate but lacks detail.", "target": [0.0, 0.0, 0.2, 0.5, 0.2, 0.1]}
```

- `kind`：问题类型（`noul` / `choice` / `score`）。
- `question`：问题文本。
- `state`：待评估的文本状态（字符串或 JSON 对象）。
- `options`：选项列表（仅 `choice` 需要；`noul` 和 `score` 使用固定 canonical 选项，可省略）。
- `target`：教师软分布（float 列表），用于蒸馏。长度与选项数对齐。



#### 经过预处理器后的输出行

`OpenJevPreprocessor(JevPreprocessor())` 将每行归一化为统一内部契约。`target` 会被重映射到与标准选项对齐的顺序：

choice（`options` 保留原始顺序，`target` 与之对齐）：

```json
{"messages": [{"role": "user", "content": "France is a country in Western Europe. Its capital city is Paris."}], "questions": ["What is the capital of France?"], "kinds": ["choice"], "options": [["London", "Paris", "Berlin", "Madrid"]], "target_probs": [[0.1, 0.7, 0.15, 0.05]]}
```

noul（`options` 被强制设为标准 `["false", "true"]`，`target` 重映射）：

```json
{"messages": [{"role": "user", "content": "The sky appears blue due to Rayleigh scattering."}], "questions": ["Is the sky blue during daytime?"], "kinds": ["noul"], "options": [["false", "true"]], "target_probs": [[0.1, 0.9]]}
```

score（`options` 被强制设为标准 `["0", "1", "2", "3", "4", "5"]`）：

```json
{"messages": [{"role": "user", "content": "The response is mostly accurate but lacks detail."}], "questions": ["Rate the quality of this response."], "kinds": ["score"], "options": [["0", "1", "2", "3", "4", "5"]], "target_probs": [[0.0, 0.0, 0.2, 0.5, 0.2, 0.1]]}
```

> **注意**：每行只渲染一个问题（`JevPreprocessor` 将记录拆为每问题一行），`noul`/`score` 的选项被强制设为标准 verbalizer 集合，`target` 被重映射到与标准选项对齐。



### 本地数据集

本地数据集需要编写 Python 插件文件，通过 `--external_plugins` 传入。插件使用 `register_dataset` 配合对应的 `ScoringPreprocessor` 子类。

#### 现成示例

仓库提供了一套完整可用的本地 mini 数据集，位于 `examples/v4/train/decision/`：`dataset.py` 为插件注册文件，按 **`<model_type>_decision`** 规则为各模型注册本地数据集名；`data/<model_type>.jsonl` 为各 schema 的 mini 示例（4 行）；`<model_type>.sh` 为对应的训练脚本。


直接运行训练脚本即可：

```bash
sh examples/v4/train/decision/<model_type>.sh
```

脚本内部通过 `--external_plugins examples/v4/train/decision/dataset.py --dataset <model_type>_decision` 加载本地数据，无需下载远程数据集。而本文档正文训练命令用的是远程数据集（如 `--dataset open_jev_jev`），两者仅数据来源不同，其余参数完全一致。

#### 编写自定义插件

```python
# my_decision_dataset.py
import os
from swift.dataset import DatasetMeta, register_dataset
from swift.dataset.preprocessor.decision import JevPreprocessor, ClefPreprocessor, OmniJevPreprocessor

register_dataset(
    DatasetMeta(
        dataset_name='my_jev_decision',
        dataset_path='/path/to/my_jev_data.jsonl',
        preprocess_func=JevPreprocessor(),
    ),
    exist_ok=True,
)
```

训练时使用：

```bash
USE_SWIFT_V5=0 swift sft --external_plugins my_decision_dataset.py --dataset my_jev_decision ...
```

根据数据 schema 选择预处理器（与[数据集格式](#数据集格式)的三类 schema 一一对应）：

- `JevPreprocessor` — 单问题逐行 schema（`{state, questions: [{kind, question, options, gold}]}`，每问题一行）
- `KevPreprocessor` — 单问题逐行 schema 的纯文本变体（`{state, questions: [{instr, options, label}]}`）
- `LayaPreprocessor` — 单问题逐行 schema 的双向编码器变体（`{state, qs: [{t, ins, crit, y | soft}]}`，选项文案按 `rl_common.render_options` 渲染）
- `StartLuxPreprocessor` — 单问题逐行 schema 的字母 read-out 变体（原生 System One `/v1/systemone` 请求 `{state, questions: {qid: {type, instructions, criteria, allow_none?}}, answers | targets, images?}`；每问题一行）
- `ClefPreprocessor` — 多问题联合 schema（`{state, questions: {qid: {type, instructions, criteria}}, answers}`，全部问题一行）
- `OmniJevPreprocessor` — 多模态 schema（含 `images`/`videos` 和选项块）
- `GenericDecisionPreprocessor` — 与 `JevPreprocessor` 行为相同，配套 `generic_decision` 模型类型



## 数据增强

决策数据集支持训练时 schema 增强，通过 CLI 参数控制。全部默认关闭——当所有参数为默认值时，增强为零开销透传。


| CLI 参数                         | 类型      | 默认值     | 说明                                             |
| ------------------------------ | ------- | ------- | ---------------------------------------------- |
| `--decision_drop_instructions` | `float` | `0.0`   | 丢弃问题指令文本的概率（布局仍渲染，但文本置空）                       |
| `--decision_subsample_options` | `int`   | `0`     | 将 `choice` 选项采样至至多 N 个（保留 gold + N-1 干扰项）。0 关闭 |
| `--decision_state_as_text`     | `float` | `0.0`   | 将 dict `state` 展平为人类可读文本的概率                    |
| `--decision_shuffle_fields`    | `bool`  | `False` | 打乱 dict `state` 字段顺序及多问题记录的问题顺序                |


> 增强随机种子复用 `--data_seed`，无需单独指定。

示例——启用 30% 指令丢弃、选项采样至 8、字段打乱：

```bash
USE_SWIFT_V5=0 swift sft \
    --model_type jev \
    --task_type decision \
    --loss_type distill_rps \
    --dataset open_jev_jev:all \
    --adapters .../adapter_vllm \
    --decision_drop_instructions 0.3 \
    --decision_subsample_options 8 \
    --decision_shuffle_fields true \
    --torch_dtype bfloat16 \
    --output_dir output \
    ...
```

增强在预处理阶段由 `augment_decision_row` 应用，从 CLI 参数自动注入，无需插件代码。

## 推理

Decision 模型仅使用 transformers 后端（`decision` task_type 不支持 vLLM）。推理走标准 `swift infer` 路径——训好的头通过 guarded hook 自动加载。

### 命令行

所有 decision 模型共用同一条命令骨架——`--model` / `--model_type` 的取值见[支持模型](#支持模型)表格：

```bash
USE_SWIFT_V5=0 swift infer \
    --model <模型或底座，见支持模型表格> \
    --model_type <model_type> \
    --adapters output/checkpoint-xxx
```

- 头制品不在底座目录的模型（adapter-only 仓库）需先导出环境变量指向头制品，见[头制品环境变量覆盖](#头制品环境变量覆盖)；
- 使用 branch 缓存机制的模型还需 `export MSO_BRANCH_CKPT=1`，见[下方说明](#omnijev-mso-branch-ckpt-gradient-checkpointing)；
- 各模型的训练命令见 `examples/v4/train/decision/<model_type>.sh`。

模型返回 per-option 概率（在各问题自己的选项集上 softmax），而非生成文本。每条记录的推理输出是一个列表，每问题一项：

```json
[{"index": 1, "probs": [0.1, 0.7, 0.2]}]
```

其中 `index` 为模型预测的选项索引（argmax of `probs`），`probs` 为各选项的 softmax 概率。

### 推理评测（accuracy）

推理时传入 `--metric acc`，swift 会自动对 decision 数据集计算 per-question accuracy：

```bash
USE_SWIFT_V5=0 swift infer \
    --model <模型或底座，见支持模型表格> \
    --model_type <model_type> \
    --adapters output/checkpoint-xxx \
    --metric acc
```

计算逻辑：取 `target_probs` 的 argmax 作为 gold 答案，取 `response` 中每问的 `index` 作为预测，逐问比对后输出 `{'acc': ...}`。

## Head 存盘 / 读回机制

Decision 模型携带**可插拔打分头**，与 backbone（或 LoRA adapter）联合训练。头权重**单独存储**，避开「config 声明生成模型但权重含分类器」的不一致问题：

- **存盘**：`ScoringTrainer._save` 先通过标准路径存 adapter（或全量模型），然后在旁边写入头制品。对于 adapter（LoRA）训练，写入 `scoring_head.safetensors`（头参数）和 `scoring_head.json`（头类型 + 标定元数据）。对于全量微调训练，只写入 `scoring_head.json`——头参数已在模型权重中（`from_pretrained` 因 `scoring_head` 尚未挂载而忽略了它们）。
- **读回**：`maybe_load_trained_scoring_head(model, adapter_dir)` 在 `Swift.from_pretrained` 之后自动调用，覆盖续训、断点恢复、推理三条路径。处理两种场景：当 `scoring_head.safetensors` 存在时（adapter checkpoint），从中加载权重；当仅 `scoring_head.json` 存在时（全量微调 checkpoint），从模型权重中提取头权重，支持 safetensors 和 PyTorch `.bin` 的单文件与分片格式，优先读取 safetensors。对非 decision 模型是**受守卫的空操作**。

- **LoRA 合并导出**：`swift export --merge_lora true` 对 JEV、StartLux、Clef、THX-02、OmniJev、Kev、
  Laya 七类头统一处理：骨干权重文件及分片索引不含 `scoring_head.*`，训练后的头参数写入
  `scoring_head/scoring_head.safetensors`，构造参数与校准元数据写入 `scoring_head.json`。请保留这两个文件，
  在 Swift 中以 `--model <合并目录>` 和对应的 `--model_type` 加载，无需再传 adapter。
  头权重放在子目录中，避免被扫描顶层权重文件的推理引擎误加载。
  仅加载骨干模型的推理引擎不会自动执行这些打分头；原生决策服务仍需要各自的头格式和推理支持。
  THX-03 例外：其打分头以 `head.*` 保留在模型文件中，与发布版布局一致。
  StartLux 还会将训练后的字母偏置及有效温度导出到 `decision_config.json`，其推理版本要求见上文。

加载全量微调 checkpoint 时，将 checkpoint 目录传给 `--model`，并指定对应的 `--model_type`
（`jev`、`startlux`、`clef`、`omnijev`、`kev`、`thx02`、`thx03` 或 `laya`）。当目录中缺少原始头制品时，
共享 loader 从 `scoring_head.json` 重建头，再恢复训练后的权重与校准状态。元数据包含
`head_type` 类型标识和构造参数，包括非默认的头维度；类型不匹配时会报错。原始头制品和环境变量
覆盖路径仍优先，原始制品不完整或格式错误时仍报错。

新保存的 OmniJev 全量 checkpoint 会在 `config.json` 中记录选项 token ID，并保留训练后的
embedding，重载时不再用 `new_tok_emb.pt` 重新初始化这些行。新保存的 THX-02 全量 checkpoint
会在 `config.json` 中保留实际使用的答案编码、注意力模式、温度和图像尺寸限制。仍兼容没有类型
标识的旧元数据，但缺少结构参数或上述处理器／tokenizer 设置的旧 checkpoint 仍需原始制品。
若旧全量 checkpoint 将输出 embedding 存在 `scoring_head._output_embeddings.*` 别名下，
则需要先迁移权重；loader 会明确拒绝该旧布局，避免用随机输出头悄悄替代训练后的权重。
LoRA checkpoint 使用原基座模型配合 `--adapters <checkpoint>` 加载。

新增 decision head 时，定义 `head_type`、原始制品位置和 `_from_factory` 加载方法。
`extra_state_for_save()` 应返回可被 `cls(**meta)` 接收的 JSON 可序列化构造参数；基类负责
元数据保存和 checkpoint 重建。模型专用的处理器或 tokenizer 状态也必须经过正常保存／加载路径保留。

## OmniJev：`MSO_BRANCH_CKPT` 与 `gradient_checkpointing` 互斥说明

OmniJev 的 hybrid Qwen3.5-4B backbone 使用线性注意力层，沿序列携带递归状态。block-diagonal 注意力 mask 无法隔离选项，因为递归状态会在选项块之间泄漏信息。该问题用**两段缓存 branch**机制解决（`swift/model/decision_branch.py`）：

1. 共享前缀（chat template + 图像 token + instruction）只前向一次，保留 KV/recurrent cache。
2. 每个 (问题, 选项) 对是一行，通过 `expand_cache` 复用前缀 cache，选项之间物理隔离。

`--gradient_checkpointing` **与此机制互斥。** HF 在 `gradient_checkpointing=True` 且 `training=True` 时强制 `use_cache=False`，但 branch 的前缀 pass 必须返回非 None cache。branch forward 内部会自动关闭 gradient_checkpointing，因此该 flag 对 OmniJev 实际上是**空操作**。

**改用** `MSO_BRANCH_CKPT=1` 节省显存（实测：14.3 GiB vs 不开 16.2 GiB）。

```bash
export MSO_BRANCH_CKPT=1
# ...
USE_SWIFT_V5=0 swift sft --gradient_checkpointing false ...
```

OmniJev adapter 还需通过环境变量指向四个头制品（位于 adapter 目录而非底座目录）：


| 环境变量                  | 文件               | 用途                |
| --------------------- | ---------------- | ----------------- |
| `OMNIJEV_HEAD`        | `head.pt`        | FiLM 双 MLP 打分头    |
| `OMNIJEV_ORD`         | `ord.pt`         | 有序回归（CORAL/CORN）头 |
| `OMNIJEV_HEAD_META`   | `head_meta.json` | 头元数据（各 kind 温度等）  |
| `OMNIJEV_NEW_TOK_EMB` | `new_tok_emb.pt` | 2 个新 token（`<\|opt\|>`/`<\|/opt\|>`） |




### 头制品环境变量覆盖

当头制品与底座不在同一目录时（adapter-only 仓库、自定义部署路径），各模型通过环境变量覆盖头制品的加载路径，命名遵循 `<MODEL>_<制品>` 约定。已接入模型的环境变量：


| 环境变量                      | 适用 `--model_type` | 覆盖文件                     | 用途                            |
| ------------------------- | ---- | ------------------------ | ----------------------------- |
| `JEV_DECISION_HEAD`       | `jev`  | `decision_head.json`     | 覆盖 verbalizer bias / ids 加载路径 |
| `JEV_DECIDE_CALIBRATION`  | `jev`  | `calibration.json`       | 覆盖 per-kind 温度标定路径            |
| `CLEF_JOINT_HEAD_CONFIG`  | `clef` | `joint_head_config.json` | 覆盖头配置加载路径                     |
| `CLEF_JOINT_HEAD_WEIGHTS` | `clef` | `joint_head.safetensors` | 覆盖头权重加载路径                     |
| `KEV_HEAD`                | `kev`  | `head.pt`                | 指向 adapter 目录下的 pointer head 权重（kev 仓库为 adapter-only，必设） |
| `THX02_READOUT`           | `thx02` | `readout.safetensors`  | 覆盖 readout 权重加载路径              |
| `THX02_DECISION_CONFIG`   | `thx02` | `decision_config.json` | 覆盖温度 / 答案码配置加载路径           |
| `LAYA_CHECKPOINT`         | `laya` | checkpoint 目录           | 指向仓库自带三个 checkpoint（根目录 / `typed-decisions` / `multilingual）之一 |
| `LAYA_CONFIG`             | `laya` | `rl_agent_config.json`   | 覆盖头结构 + 温度标定配置加载路径 |
| `STARTLUX_DECISION_CONFIG` | `startlux` | `decision_config.json` | 覆盖字母 token id + per-kind read-out 温度配置加载路径 |
| `H2O_LABEL_ROWS`          | `h2o`  | `label_rows.safetensors` | 覆盖 255 行 readout 权重加载路径 |


未设置时，加载器会自动在 `model_dir`（及 `jev` 的 `adapter_vllm/` 子目录）下查找对应文件。文件缺失时报错信息中会提示设置对应环境变量。

## 已知限制

- **多卡 FSDP / DeepSpeed-zero3 头存盘**：单卡正确，分片下 rank0 可能只拿到分片。
- `--target_modules all-linear` **注入 head**：`clef` / `omnijev` 的 head 含 Linear，all-linear 可能叠加 LoRA。
- **`jev` choice > 16 选项**：仅支持 `single` 模式（≤16 一次前向）。
- **`omnijev` 音频频谱图**：不在推理路径内，需用户自备转换器。
- **`thx02` packing**：会拒绝 `--packing` / `--padding_free`，因为非因果注意力会让打包的记录互相可见。
- **`thx02` 截断**：超长记录抛出 `MaxLengthError` 而不是被截断；`--max_pixels` 只能在 [65536 像素, `decision_config.json` 的 `max_pixels`] 范围内降低图像分辨率。
- **`thx03` 仅支持决策头**：Engram 表、Proof、取值搜索和 box 头既不加载也不训练；packing 与截断的限制同 `thx02`。
- **`laya` 须用 `--tuner_type full`**：双向编码器无生成头，默认 LoRA/PeftModel 因果封装不适用。
- **`startlux` 仅单遍 read-out**：AutoThink 门控/思考循环不在范围内（需要时请用官方 `startlux-decide` 包）；choice 单次至多 26 个选项（官方服务器的淘汰赛轮次未实现）；Instant（prompt 双向）目录会被拒绝；记录永不截断（超长记录抛 `MaxLengthError`）。
- **`h2o` 单题单序列**：每次前向只读一个问题，`--packing` / `--padding_free` 会被拒绝；记录永不截断（超长记录抛 `MaxLengthError`）。
- **`h2o` 读头固定**：`label_rows` 以 buffer 保存，不参与训练；`serve_config.json`（255 个标签 + per-kind 温度）必须随 checkpoint 一起提供。
- **`h2o` 双向注意力**：默认跟随 `serve_config.json` 的 `two_way.default`（bidirectional），可用 `H2O_TWO_WAY=0` 回退单向；双向需 `transformers>=5.13.0`，Ascend NPU 上 full-attention mask 展开为 `[B,1,S,S]`。
- **`h2o` 暂不支持图像输入**：模板层已能透传图像，但数据集侧尚未从记录中抽取图片，当前仅支持文本 `state`；后续补充。
- `tie_word_embeddings=True` **adapter 合并**：仅影响合并/转格式，训练与推理不受影响。



## 验证报告

> **验证环境**：transformers 5.16.1 / ms-swift 4.6.0.dev0 / 8× L20X (143 GiB) / ffmpeg + ffprobe 已安装
>
> **验证方式**：4 个模型逐一执行「训练前推理 → 本地数据集训练 → 训练后推理」全流程，采用的CLI均为上述示例
>
> **Generic Decision**:采用的是Qwen2.5-0.5B 底座



### Benchmark — 训练后推理对比

| #   | 模型               | before acc | after acc  | Δ acc   | before top prob | after top prob | 结果      |
| --- | ------------ | ---------------- | ---------- | ---------- | ------- | --------------- | -------------- |
| 1   | JEV              | 0.6667     | **1.0000** | +0.3333 | 0.9855          | **1.0000**     | ✅ +50%  |
| 2   | Clef             | 0.5000     | **0.8333** | +0.3333 | 0.9712          | 0.9311         | ✅ +67%  |
| 3   | OmniJev          | 0.5500     | 0.7500     | +0.2884 | 0.8465          | 0.8196         | ✅ +37%  |
| 4   | Generic Decision | 0.1667     | **0.6667** | +0.5000 | 0.5682          | 0.9363         | ✅ +300% |
| 5   | THX-02           | 0.7143     | **1.0000** | +0.2857 | 0.8827          | **0.9154**     | ✅ +40%  |

> THX-02（第 5 行）在 transformers 5.17.0、1× RTX 4090 上测得，使用 `examples/v4/train/decision/thx02.sh` 在 `thx02_decision` 上训练 3 个 epoch。

### 温度模块消融实验：同 checkpoint 有/无温度后处理

用**同一份 checkpoint**（权重与 bias 完全一致）在训练时真正留出的 80 条 held-out 数据上单次前向，对同一份 raw logits 分别按有无温度缩放计算指标（温度是 softmax 前的单调缩放，argmax 不变，故 acc 必须恒等——这也是实验的有效性校验）。

实验配置：JEV-27B-VL + 发布 adapter 续训（`open_jev_jev:all#800`，`split_dataset_ratio 0.1`，1 epoch，checkpoint-23）；温度消融是对该 checkpoint 留出集 logits 的离线分析，分析脚本未随仓库发布。

| 变体 | T | acc | conf | gap(conf−acc) | ECE | Brier |
| --- | --- | --- | --- | --- | --- | --- |
| **无温度** | 1.000 | 0.7500 | 0.7023 | −0.048 | 0.1650 | 0.0882 |
| checkpoint 落盘 T | 0.903 | 0.7500 | 0.7204 | −0.030 | 0.1304 | 0.0860 |
| 训练日志 T（分片拟合） | 0.528 | 0.7500 | 0.8132 | +0.063 | 0.0830 | 0.0829 |
| 全量重拟合（in-sample） | 0.618 | 0.7500 | 0.7871 | +0.037 | 0.0961 | 0.0823 |
| **2-fold out-of-fold** | ~0.645 | 0.7500 | 0.7873 | +0.037 | 0.1210 | **0.0798** |

分题型（无温度 → out-of-fold 温度）：

| 题型 | n | acc | conf 变化 | ECE 变化 | 说明 |
| --- | --- | --- | --- | --- | --- |
| noul | 50 | 0.900 | 0.781 → 0.862 | 0.130 → 0.089 | 欠自信主因，T<1 提信心方向正确 |
| choice | 22 | 0.636 | 0.613 → 0.705 | 0.185 → 0.228 | 中性偏正 |
| score | 8 | 0.125 | 0.456 → 0.550 | 0.379 → 0.455 | **反例**：样本少且 acc 极低，统一 T<1 有害，需 per-kind 温度 |

结论：

1. **方向与量级合理**：模型欠自信（conf 0.702 < acc 0.750，noul 差 −0.119），拟合出 T<1 正确；out-of-fold（未参与拟合的一半数据）Brier 0.0882→0.0798（−9.5%）、ECE 0.1650→0.1210，改善可泛化而非 in-sample 假象；
2. **per-kind 温度有价值**：score 题型 acc 仅 0.125 且样本少（8 < 10），统一温度对它有害——两阶段 per-kind 拟合的设计是必要的，样本不足的题型保持 T=1 是安全兜底；
3. **拟合样本量决定噪声**：10 条分片拟合出 0.528/0.903 两个互异值，全量 80 条拟合 0.618，40 条子集分别为 0.446/0.844——校准数据越多，温度越稳定。
