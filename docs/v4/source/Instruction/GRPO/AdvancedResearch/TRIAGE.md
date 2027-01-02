# TRIAGE

[TRIAGE](https://arxiv.org/abs/2610.07043) 根据 advantage 的方向处理训练与推理之间的概率偏差。如果训练策略给采样 token 的概率已经偏低，负 advantage 可能让概率进一步下降，正 advantage 则意味着应该提高概率。Gate 限制前一种更新，Repair 为后一种更新提供额外梯度。

## 用法

```bash
USE_SWIFT_V5=0 swift rlhf \
    --rlhf_type grpo \
    --model Qwen/Qwen2.5-1.5B-Instruct \
    --dataset AI-MO/NuminaMath-TIR \
    --reward_funcs accuracy \
    --loss_type triage --use_vllm true \
    --vllm_mode colocate \
    --num_generations 4 \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 2
```

v4 的 `GRPOTrainer` 需要 `rollout_per_token_logps`。请使用 vLLM >= 0.10.2，或提供对齐的逐 token rollout log 概率。缺失时训练会报错。TRIAGE 不支持 `--use_liger_kernel true`。

## Gate

$$
d_t=\log\pi_\theta(y_t\mid x,y_{<t})-\log\pi_{\mathrm{rollout}}(y_t\mid x,y_{<t}).
$$

Gate 和 Repair 分别从每条回复的首个有效 token 开始，按各自的窗口宽度划分互不重叠的段。多轮对话中的掩码位置占用分段宽度，但不参与统计。对每个非空段 $s$，记有效 token 的平均偏差为 $\bar d_s$，advantage 之和为 $A_s$。

$$
m_s=\begin{cases}
w_s & \bar d_s < \tau_s,\\
w_m & \tau_s \le \bar d_s < \tau_m,\\
1 & \bar d_s \ge \tau_m,
\end{cases}
\qquad
q_s=\min\left(1,\frac{\#\{t\in s:d_t<\tau_t\}}{K}\right),
\qquad h_s=(1-q_s)+w_s q_s.
$$

$$
r_t=\begin{cases}
\min(m_s,h_s) & A_s<0\ \text{and}\ d_t<0,\\
1 & \text{otherwise},
\end{cases}
\qquad
g_t=\operatorname{stopgrad}\left(\frac{n\,r_t}{\sum_{j=1}^n r_j}\right).
$$

这里 $n$ 是回复中的有效 token 数。默认情况下，一个尾部 token 对应 $h_s=0.55$，两个及以上对应 $0.1$。归一化前，只有负 advantage 段内的负偏差 token 会降权。归一化后每条回复的权重之和仍为 $n$。

## Repair

$$
v_s=\max(0,\tau_r-\bar d_s),\qquad
P_s=\mathbf{1}[A_s>0]\,b^2\left(\sqrt{1+(v_s/b)^2}-1\right).
$$

对触发 Repair 的分段，增大训练策略的平均 log 概率会减小惩罚。每段对平均偏差的梯度绝对值不超过 $b$。保留最终掩码中的分段后，全局目标为

$$
L=\frac{\sum_t M_t I_t (E_t g_t \ell^{\mathrm{PPO}}_t+\beta\,\mathrm{KL}_t)}{\max(1,N)}
+\lambda\frac{\sum_s P_s}{\max(1,S)}.
$$

$M_t$ 是过滤超长和 off-policy 序列后的掩码，$E_t$ 是熵掩码，$I_t$ 是 rollout IS 权重。后两者未启用时取 1。Gate 只作用于裁剪后的 PPO 策略项，KL 项仍参与 IS 校正。Repair 独立计算。Gate 计算后被整条过滤的回复不参与两项损失的分子和 TRIAGE 指标统计，其他回复的归一化权重保持不变。

$N$ 是过滤前的全局 completion token 数。$S$ 是过滤超长回复后、应用 off-policy 序列掩码前的全局非空 Repair 分段数，包含未触发惩罚的段。各 rank 和 micro-batch 共享同一生成批次的计数。为使分母与一次参数更新对齐，请保持 `steps_per_generation` 与 `gradient_accumulation_steps` 相等（默认行为）。显式设置 `generation_batch_size` 时也应满足此条件。

## 参数

| 参数 | 默认值 | 含义 |
| --- | ---: | --- |
| `--triage_gate_segment_size` | 64 | Gate 分段宽度（位置数） |
| `--triage_gate_mean_gap_threshold` | -0.15 | 中度偏差阈值 $\tau_m$ |
| `--triage_gate_mean_gap_weight` | 0.3 | 中度偏差权重 $w_m$ |
| `--triage_gate_severe_gap_threshold` | -0.45 | 严重偏差阈值 $\tau_s$ |
| `--triage_gate_severe_weight` | 0.1 | 最低权重 $w_s$ |
| `--triage_gate_tail_gap_threshold` | -1.5 | 尾部 token 阈值 $\tau_t$ |
| `--triage_gate_tail_count` | 2 | 尾部权重降至 $w_s$ 所需的 token 数 $K$ |
| `--triage_repair_segment_size` | 128 | Repair 分段宽度（位置数） |
| `--triage_repair_gap_threshold` | -0.03 | 目标平均偏差 $\tau_r$ |
| `--triage_repair_huber_beta` | 0.022360679775 | 伪 Huber 尺度 $b$ |
| `--triage_repair_coef` | 0.015 | Repair 系数 $\lambda$，设为 0 可关闭 Repair |

## 日志指标

- `triage/gate_downweighted_ratio` 归一化前 $r_t<1$ 的有效 token 占比。
- `triage/gate_weight_mean` 归一化后的平均权重，非空回复为 1。
- `triage/repair_penalty` 当前 micro-batch 对归一化惩罚的贡献，尚未乘以 $\lambda$。
- `triage/repair_active_segment_ratio` 满足 $A_s>0$ 且 $v_s>0$ 的分段占全部有效 Repair 分段的比例。

关闭 Repair 时，两项 Repair 指标均为 0。Trainer 先在每个 rank 内合并分块，再对各 rank 的指标取平均。
