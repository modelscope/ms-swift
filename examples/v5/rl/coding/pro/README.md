# coding pro：赛题细化版参考配方（内部验证用）

目标：在 Qwen4-35B-A3B 上，用 Twinkle Server（`--mode remote`）+ LoRA rank 32 训练网站代码生成能力，
并给出「跑通且有效」的证据。验证完成后按文末剥离清单去掉配方细节，产出公开的通用版 example。
基础机制（rollout 循环、sandbox 工具、checks 列、奖励折叠）见 `../coding.sh` 与 `../coding.py`，本目录不重复实现。

## 文件地图

| 文件 | 职责 |
|---|---|
| `make_prompts_pro.py` | 生成训练/评测需求集：12 域 × 3 难度档，每条带 checks 列（运行门 weight 3 + 动态交互 weight 2 + 组件/约束 weight 1）；train 36 条与 eval 12 条组合不重叠（脚本内 assert） |
| `score_page_pro.py` | `episode_end` 插件：沙箱内整页截图 + 缺陷普查（console/pageerror/外部请求/加载失败），用 run_checks 给 checks 列打分，可选把截图 POST 给 served RM；返回 [check 分, RM 分] 奖励向量 |
| `page_rules.py` | 两条 orm 规则：`page_defects`（按普查扣分，clamp 到 [-1,0]）、`truncation_penalty`（截断 -0.5） |
| `coding_pro.sh` | GRPO 主训练：remote、rank 32、16384 预算、三源奖励 |
| `eval_pro.sh` + `eval_pro.py` | 一次性成功率评测：同一 rollout 机器，`--learning_rate 0 --num_generations 1`，`ADAPTER` 空=基座；报告按档/域成功率与 check 方差 |
| `make_rm_data_pro.py` | 从 completions.jsonl 重建 index.html → 本地整页截图 → label=check 分（episode_end.check_report.score），产出 RM 训练数据 |
| `rm_pro.sh` | 截图 RM：seq_cls 回归头（`--modules_to_save score`），先跑 cookbook `prepare_seq_cls_model.py` 固定头 |
| `make_sft_from_completions.py` | 拒绝采样：只留 check==1 且未截断的轨迹，产出冷启动 SFT 数据 |
| `sft_coldstart_pro.sh` | 冷启动 LoRA SFT，产物经 `COLDSTART_ADAPTER` 注入 `coding_pro.sh` |

## 运行顺序（pilot 主线）

```bash
# 1. 数据（本地即可，无 GPU）
python make_prompts_pro.py            # -> prompts_pro.jsonl / eval_prompts_pro.jsonl

# 2. 基座基线 + RM 数据 v0（同一份 completions 两用）
bash eval_pro.sh                      # ADAPTER 空 = 基座；记录基线成功率
python make_rm_data_pro.py output/eval_pro/completions.jsonl --out-dir rm_data

# 3. RM v0（本地 GPU；先跑 rm_pro.sh 头部的 step 0 固定 score 头）
bash rm_pro.sh                        # -> output/rm_pro；上传后把 RM_ADAPTER 指向 twinkle:// URI

# 4. GRPO run A（不带冷启动，先看机制是否活着）
RM_ADAPTER=twinkle://<id>/checkpoint-final bash coding_pro.sh

# 5. 冷启动（run A 已有成功轨迹才有数据；0 行则先调难度/奖励再训）
python make_sft_from_completions.py output/coding_pro/completions.jsonl
bash sft_coldstart_pro.sh             # -> output/coldstart_pro

# 6. RM v1：混入 run A 的日志重做数据、重训 RM（label 分布不再常数）
python make_rm_data_pro.py output/eval_pro/completions.jsonl output/coding_pro/completions.jsonl --out-dir rm_data
bash rm_pro.sh

# 7. GRPO run B：冷启动 + RM v1
COLDSTART_ADAPTER=<coldstart ckpt> RM_ADAPTER=twinkle://<id v1>/checkpoint-final bash coding_pro.sh

# 8. 训后评测：与步骤 2 同协议，delta = run B 成功率 − 基座成功率
ADAPTER=<run B ckpt> bash eval_pro.sh
```

环境变量：`TWINKLE_SERVER_URL` / `TWINKLE_API_KEY` 必设；`RM_MODEL` 默认 Qwen/Qwen3.5-4B；
`RM_ADAPTER` 默认值是占位符不是真实 id。本地 ray 变体（自有 8×80GB）的并行布局待 pilot 冻结，
`coding_pro.sh` 尾部注释只给方向不给猜测参数。

## 有效性诊断：跑通 ≠ 有效，看三个信号

1. **组内奖励方差非零**。GRPO 的 advantage = 个体奖励 − 组均值；一组全同分（全过或全挂）则梯度为零。
   `../coding.sh` 的 1024 token 截断就是全零先例。读法：`eval_pro.py` 的 check std；
   训练期看 completions.jsonl 里同一 prompt 的 num_generations 条 rewards 是否分化。
   全挂 → 降难度档或先冷启动；全过 → 升档或加约束。
2. **checks 通过率随训练移动**。对比 run A/B 前后期 completions 的 check 分均值（episode_end.check_report.score）；
   不动说明信号没进梯度（先查信号 1）或 lr/步数不够。
3. **eval delta > 0 且超噪声**。步骤 8 减步骤 2，按档分开看；12 条 eval 样本少，
   delta 在 ±1 条以内不足为证，需要扩 eval 集或多次采样复测。

三个信号都过，才算「有效半」完成，才有资格做剥离。

## 待验证清单（pilot 中逐项关闭，不要当假设用）

- **RM 是否真的读图**：seq_cls 走 VL 配置加载，但图像消费未验证。用
  `examples/v5/infer/reward_model/infer.sh` 对同一文本配两张不同截图打分，分数相同 = 图像通道是死的，
  截图 RM 整条线作废，退回纯 checks。
- **RM label 是程序代理不是美观**：v0 的 label=check 分，只能把 checklist 信号稠密化到像素；
  美观维度要等人工/成对偏好标签迭代，不要对外声称 RM 度量美观。
- **截断率**：12288 completion + 16384 trajectory 预算下统计 truncated 比例；仍高则先减组件数而不是加预算
  （服务端上限 16384 已顶格）。
- **expert modules**：35B-A3B 是 MoE，`target_modules all-linear` 是否覆盖 expert 投影、
  rank 32 下显存/收敛如何，pilot 记录后冻结进赛题协议。
- **served RM 权重语义**：被沙箱服务的 RM 自身 orm 权重槽位会被 `validate.py` 收窄丢弃
  （分数经 episode_end 插件返回、折进 rewards.env）；check:RM 的相对强度靠 `--sandbox_reward_weights`
  与 RM label 范围调。

## 通用版剥离清单（去配方，不去机制）

验证有效后，公开版保留机制、去掉以下「答案」：

| 去掉 | 公开版保留 |
|---|---|
| 12 域 × 3 档的具体需求文本与组件 id 契约 | checks 列的写法 + 2~3 条示例需求 |
| 动态交互 check（购物车求和）的具体实现 | 「checks 可以驱动浏览器交互」的机制说明 |
| page_defects / truncation_penalty 的具体扣分数值 | episode_end + orm 规则插件的注册与读数路径 |
| 截图 RM 全链路（rm_pro / make_rm_data） | 「可用 seq_cls 头训 RM」的指路注释，不给数据配方 |
| 冷启动拒绝采样脚本与阈值 | 「check==1 的轨迹可做 SFT 冷启动」一句话 |
| 36/12 的 train/eval 划分与 offset 去重 | 自行划分数据的提示 |

剥离后必须重新冒烟：公开版自身能跑通（数据生成 → 训练数步 → eval 出报告），
否则地板比选手起点还低。剥离不改变赛题协议中的机制承诺（checks、sandbox、RM 可选、LoRA rank≤32）。
