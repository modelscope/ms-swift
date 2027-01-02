# TRIAGE

[TRIAGE](https://arxiv.org/abs/2610.07043) handles training–inference mismatch according to the direction of the update. When the learner already assigns a sampled token lower probability than the rollout policy, a negative advantage can push it even lower. Gate limits that update. For positive advantages, Repair adds a gradient that helps the learner recover probability.

## Usage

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

The v4 `GRPOTrainer` requires `rollout_per_token_logps`. Use vLLM >= 0.10.2 or supply aligned per-token rollout log-probabilities. Training fails if they are missing. TRIAGE does not support `--use_liger_kernel true`.

## Gate

$$
d_t=\log\pi_\theta(y_t\mid x,y_{<t})-\log\pi_{\mathrm{rollout}}(y_t\mid x,y_{<t}).
$$

Gate and Repair each start at the first valid token of a response and use their own non-overlapping windows. Masked positions between turns occupy space but contribute no statistics. For a nonempty segment $s$, let $\bar d_s$ be the mean gap and $A_s$ the sum of advantages over valid tokens.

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

Here $n$ counts valid tokens in the response. With the defaults, one tail token gives $h_s=0.55$ and two or more give $0.1$. Only negative-gap tokens in negative-advantage segments receive a raw discount. Normalization scales all valid weights to sum to $n$ per response.

## Repair

$$
v_s=\max(0,\tau_r-\bar d_s),\qquad
P_s=\mathbf{1}[A_s>0]\,b^2\left(\sqrt{1+(v_s/b)^2}-1\right).
$$

For a violating positive-advantage segment, increasing the learner’s mean log-probability reduces the penalty. The gradient magnitude with respect to its mean gap is bounded by $b$. Using the segments retained by the final mask gives the global objective below.

$$
L=\frac{\sum_t M_t I_t (E_t g_t \ell^{\mathrm{PPO}}_t+\beta\,\mathrm{KL}_t)}{\max(1,N)}
+\lambda\frac{\sum_s P_s}{\max(1,S)}.
$$

$M_t$ is the final mask after overlong and off-policy sequence filtering. The entropy mask $E_t$ and rollout IS weight $I_t$ default to 1. Gate scales only the clipped PPO policy term. IS also scales the KL term. Repair is separate. A sequence dropped after Gate contributes to neither loss term nor the TRIAGE metrics. Other responses keep their own normalized weights.

$N$ counts all completion tokens before filtering. $S$ counts all nonempty Repair segments after overlong filtering and before off-policy sequence masking, including segments with zero penalty. Ranks and micro-batches share the counts for one generation batch. To align the denominators with one optimizer update, keep `steps_per_generation` equal to `gradient_accumulation_steps` (the default), including when setting `generation_batch_size` explicitly.

## Parameters

| Option | Default | Meaning |
| --- | ---: | --- |
| `--triage_gate_segment_size` | 64 | Gate width in positions |
| `--triage_gate_mean_gap_threshold` | -0.15 | Moderate gap threshold $\tau_m$ |
| `--triage_gate_mean_gap_weight` | 0.3 | Moderate weight $w_m$ |
| `--triage_gate_severe_gap_threshold` | -0.45 | Severe gap threshold $\tau_s$ |
| `--triage_gate_severe_weight` | 0.1 | Minimum weight $w_s$ |
| `--triage_gate_tail_gap_threshold` | -1.5 | Tail token threshold $\tau_t$ |
| `--triage_gate_tail_count` | 2 | Tail count $K$ for full suppression to $w_s$ |
| `--triage_repair_segment_size` | 128 | Repair width in positions |
| `--triage_repair_gap_threshold` | -0.03 | Target mean gap $\tau_r$ |
| `--triage_repair_huber_beta` | 0.022360679775 | Pseudo-Huber scale $b$ |
| `--triage_repair_coef` | 0.015 | Repair coefficient $\lambda$. Set to 0 to disable Repair |

## Metrics

- `triage/gate_downweighted_ratio` Fraction of valid tokens with $r_t<1$ before normalization.
- `triage/gate_weight_mean` Mean normalized weight, 1 for nonempty responses.
- `triage/repair_penalty` Micro-batch contribution to the normalized penalty before multiplying by $\lambda$.
- `triage/repair_active_segment_ratio` Fraction of valid Repair segments with $A_s>0$ and $v_s>0$.

Both Repair metrics are zero when Repair is disabled. The trainer combines chunks on each rank before averaging metrics across ranks.
