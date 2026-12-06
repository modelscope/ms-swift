# Copyright (c) ModelScope Contributors. All rights reserved.
"""A4 (gap_20261129 L2 formula layer): PPO value face, CPU PR-tier.

Independent oracle: hand-written numpy fp32 closed forms (clipped value loss, textbook GAE
recursion), never another path of the implementation. Tolerance fixed BEFORE measuring:
atol 1e-6 (fp32, O(1) values, short reductions).

Sub-checks:
  * A4.1 value clip binds: on a constructed case where |values - old_values| exceeds
    cliprange_value, the product equals the CLIPPED closed form and differs from the
    UNCLIPPED one; vf_coef scales the loss;
  * A4.2 GAE <-> critic sync: returns - advantages == values (the critic regresses onto the
    same target GAE bootstrapped), and at values == old_values the value loss equals
    0.5 * mean(advantages^2) computed from the HAND recursion;
  * A4.3 critic update never writes back into the actor: the real product
    ``train_mini_batches`` drives two real torch modules wrapped in the minimal
    TrainingModel contract; the actor's post-step weights must equal an independent
    policy-only SGD reference (any critic-lane step on the actor parameter breaks it).

Reverse control per sub-check: single data/parameter point perturbation, the SAME assertion
shown RED for the right reason, then restored GREEN. No product source is edited and no
in-process code injection is used (the A4.3 reverse perturbs the test double's optimizer
membership, simulating a leaky critic, to prove the oracle detects the write-back).

Product code under test (live tree):
  twinkle/src/twinkle/loss/value.py          -- PPOValueLoss.__call__ (clip at line 68-74)
  twinkle/src/twinkle/advantage/gae.py       -- GAEAdvantage.token_advantages
  swift/dev/recipe/policy/run_policy.py      -- train_mini_batches (critic lane, lines 180-184)
"""

import numpy as np
import torch
from twinkle.advantage import GAEAdvantage
from twinkle.loss.value import PPOValueLoss

from swift.dev.recipe.policy.run_policy import train_mini_batches

TOL = 1e-6

MEASUREMENTS = []


def _record(tag, expected, measured, tol, reverse_measured=None, reverse_msg=None):
    MEASUREMENTS.append(
        {
            "tag": tag,
            "expected": float(expected),
            "measured": float(measured),
            "tol": tol,
            "reverse_measured": None if reverse_measured is None else float(reverse_measured),
            "reverse_red": reverse_msg,
        }
    )


def _close(measured, expected, tol, tag):
    assert abs(float(measured) - float(expected)) <= tol, (
        f"{tag} measured={float(measured):.9g} expected={float(expected):.9g} tol={tol:g}"
    )


def _red(fn, tag):
    try:
        fn()
    except AssertionError as exc:
        assert tag in str(exc), f"{tag}: red for the wrong reason: {exc}"
        return str(exc)
    raise AssertionError(f"{tag}: reverse control did NOT go red")


def _value_loss_oracle(values, old_values, returns, mask, clip, vf_coef):
    """Hand-written clipped PPO value loss: 0.5 * masked-mean(max((v-r)^2, (clip(v)-r)^2))."""
    v = np.asarray(values, dtype=np.float32)
    ov = np.asarray(old_values, dtype=np.float32)
    r = np.asarray(returns, dtype=np.float32)
    m = np.asarray(mask, dtype=bool)
    clipped = ov + np.clip(v - ov, -clip, clip)
    per_token = 0.5 * np.maximum((v - r) ** 2, (clipped - r) ** 2)
    return float(vf_coef * per_token[m].mean())


def _unclipped_value_loss_oracle(values, returns, mask, vf_coef):
    v = np.asarray(values, dtype=np.float32)
    r = np.asarray(returns, dtype=np.float32)
    m = np.asarray(mask, dtype=bool)
    return float(vf_coef * (0.5 * (v - r) ** 2)[m].mean())


def _gae_hand_oracle(rewards, values, gamma, lam):
    """Textbook GAE recursion in pure python floats (independent of the product)."""
    n = len(values)
    adv = [0.0] * n
    last = 0.0
    for t in range(n - 1, -1, -1):
        next_v = values[t + 1] if t + 1 < n else 0.0
        delta = rewards[t] + gamma * next_v - values[t]
        last = delta + gamma * lam * last
        adv[t] = last
    return adv, [a + v for a, v in zip(adv, values)]


# --- A4.1 value clip binds on a constructed out-of-range case -----------------------------------


def test_value_clip_binds_closed_form():
    tag = "a4.value_clip_binds"
    # 2 rows x 5 positions; position 0 is prompt (masked out). Row 0 moves +0.9 (> 0.2 clip),
    # row 1 moves -0.7 (< -0.2 clip); returns lie BEYOND the moved values, so clipping pulls
    # the estimate AWAY from the target and the max picks the clipped branch (clip binds).
    labels = torch.tensor([[-100, 3, 4, 5, 6], [-100, 7, 8, 9, 10]])
    old_values = torch.tensor([[0.0, 0.10, 0.20, 0.30, 0.40], [0.0, -0.10, -0.20, -0.30, -0.40]])
    values = (old_values + torch.tensor([[0.0, 0.9, 0.9, 0.9, 0.9], [0.0, -0.7, -0.7, -0.7, -0.7]])).clone()
    values.requires_grad_(True)
    returns = old_values + torch.tensor([[0.0, 1.5, 1.5, 1.5, 1.5], [0.0, -1.5, -1.5, -1.5, -1.5]])
    mask = (labels != -100).numpy()
    clip = 0.2
    loss_fn = PPOValueLoss(cliprange_value=clip, vf_coef=1.0)
    out = loss_fn({"labels": labels}, {"values": values}, old_values=old_values, returns=returns)
    expected = _value_loss_oracle(values.detach().numpy(), old_values.numpy(), returns.numpy(), mask, clip, 1.0)
    unclipped = _unclipped_value_loss_oracle(values.detach().numpy(), returns.numpy(), mask, 1.0)
    _close(out["loss"].item(), expected, TOL, tag)
    # the clip must actually BIND: clipped != unclipped by a wide margin on this construction
    assert abs(expected - unclipped) > 1e-3, f"{tag}: construction does not exercise the clip"
    assert abs(out["loss"].item() - unclipped) > 1e-3, f"{tag}: product ignored the value clip"
    assert out["loss"].requires_grad and out["loss"].grad_fn is not None, f"{tag}: loss detached"
    out["loss"].backward()
    assert values.grad is not None and torch.isfinite(values.grad).all(), f"{tag}: no finite grad"
    _record(tag, expected, out["loss"].item(), TOL)
    # vf_coef scales the whole loss
    out_half = PPOValueLoss(cliprange_value=clip, vf_coef=0.5)(
        {"labels": labels}, {"values": values.detach()}, old_values=old_values, returns=returns
    )
    _close(out_half["loss"].item(), 0.5 * expected, TOL, f"{tag}.vf_coef")
    _record(f"{tag}.vf_coef", 0.5 * expected, out_half["loss"].item(), TOL)
    # reverse control: shrink BOTH moves INSIDE the clip range (single point: the move magnitude
    # 0.9/0.7 -> 0.1); then clipped == unclipped and the "clip binds" assertion must go RED.
    values_in = old_values + torch.tensor([[0.0, 0.1, 0.1, 0.1, 0.1], [0.0, -0.1, -0.1, -0.1, -0.1]])
    out_in = loss_fn({"labels": labels}, {"values": values_in}, old_values=old_values, returns=returns)
    exp_in = _value_loss_oracle(values_in.numpy(), old_values.numpy(), returns.numpy(), mask, clip, 1.0)
    _close(out_in["loss"].item(), exp_in, TOL, tag)  # closed form still holds
    unclipped_in = _unclipped_value_loss_oracle(values_in.numpy(), returns.numpy(), mask, 1.0)

    def _binds():
        assert abs(out_in["loss"].item() - unclipped_in) > 1e-3, f"{tag}: product ignored the value clip"

    msg = _red(_binds, tag)
    MEASUREMENTS[-2]["reverse_measured"] = float(out_in["loss"].item())
    MEASUREMENTS[-2]["reverse_red"] = msg


# --- A4.2 GAE and the critic see the same advantages / returns ----------------------------------


def test_gae_critic_sync_identity_and_value_target():
    tag = "a4.gae_critic_sync"
    rewards = [0.2, -0.1, 1.0, 0.4]
    values = [0.1, 0.2, 0.3, 0.5]
    gamma, lam = 0.9, 0.8
    est = GAEAdvantage(gamma=gamma, gae_lambda=lam, normalize=False, kl_kind="k1")
    adv, ret = est.token_advantages([rewards], [values])
    exp_adv, exp_ret = _gae_hand_oracle(rewards, values, gamma, lam)
    for t in range(4):
        _close(adv[0][t], exp_adv[t], TOL, f"{tag}.adv{t}")
        _close(ret[0][t], exp_ret[t], TOL, f"{tag}.ret{t}")
        # sync identity: the critic target minus the GAE advantage is exactly the value estimate
        _close(ret[0][t] - adv[0][t], values[t], TOL, f"{tag}.identity{t}")
    _record(tag, exp_ret[0], ret[0][0], TOL)
    # Feed the critic the SAME returns GAE wrote back, at values == old_values (the first PPO
    # epoch): the value loss must equal 0.5 * mean(exp_adv^2) from the HAND recursion -- proving
    # the critic regresses onto GAE's own bootstrap, not a second, drifted target.
    labels = torch.tensor([[-100, 3, 4, 5, 6]])
    v = torch.tensor([[0.0] + values])
    old_v = torch.tensor([[0.0] + values])
    returns_t = torch.tensor([[0.0] + ret[0]])
    out = PPOValueLoss(cliprange_value=0.2)({"labels": labels}, {"values": v}, old_values=old_v, returns=returns_t)
    expected = 0.5 * float(np.mean(np.asarray(exp_adv, dtype=np.float32) ** 2))
    _close(out["loss"].item(), expected, TOL, f"{tag}.value_target")
    _record(f"{tag}.value_target", expected, out["loss"].item(), TOL)
    # reverse control: perturb ONE return by +0.5 (single point) -> the hand-recursion target RED
    returns_bad = returns_t.clone()
    returns_bad[0, 1] += 0.5
    out_bad = PPOValueLoss(cliprange_value=0.2)(
        {"labels": labels}, {"values": v}, old_values=old_v, returns=returns_bad
    )
    msg = _red(lambda: _close(out_bad["loss"].item(), expected, TOL, tag), tag)
    MEASUREMENTS[-1]["reverse_measured"] = float(out_bad["loss"].item())
    MEASUREMENTS[-1]["reverse_red"] = msg


# --- A4.3 the critic optimizer never writes back into the actor ---------------------------------


class _ToyModel:
    """A real torch module behind the minimal TrainingModel contract train_mini_batches uses.

    forward_backward computes a real loss on its OWN parameters and backwards it;
    clip_grad_and_step steps its OWN real SGD optimizer. ``leak=True`` simulates the defect
    "the critic optimizer also owns the actor parameter" (the reverse control).
    """

    def __init__(self, name, lr=0.1, actor=None, leak=False):
        self.name = name
        self.weight = torch.nn.Parameter(torch.tensor([1.0, -2.0]))
        self.opt = torch.optim.SGD([self.weight], lr=lr)
        self.device_mesh = type("Mesh", (), {"data_world_size": 1})()
        self.actor = actor
        self.leak = leak
        self.tasks = []
        self.rows_seen = []

    def forward_backward(self, inputs=None, gradient_accumulation_steps=1, task=None, **kw):
        self.tasks.append(task)
        self.rows_seen.append(inputs)
        self.opt.zero_grad(set_to_none=True)
        loss = (self.weight**2).sum()
        loss.backward()

    def clip_grad_and_step(self, max_grad_norm=None, gradient_accumulation_steps=1):
        if self.leak:
            # single-point defect simulation: the critic optimizer ALSO owns the actor param
            self.actor.opt.step()
        self.opt.step()


class _ToyState:
    def __init__(self, model, max_steps=2):
        self.model = model
        self.ga = 1
        self.dp_balance = False
        self.padding_free = False
        self.max_grad_norm = 1.0
        self.global_step = 0
        self.micro_step = 0
        self.max_steps = max_steps
        self.handler = self
        self.records = 0

    def reached_max(self):
        return self.global_step >= self.max_steps

    def should_stop(self):
        return False

    def on_step_begin(self):
        pass

    def publish_state(self, **kwargs):
        pass

    def on_pre_optimizer_step(self):
        pass

    def on_optimizer_step(self):
        pass

    def record(self, extra_metrics=None):
        self.records += 1
        self.global_step += 1

    def record_rollout_training(self, indices):
        raise AssertionError("a4.critic_no_writeback: critic lane must not record rollout replay")

    def rollout_memory_metrics(self):
        pass

    def step_tail(self, save=None):
        pass


def _policy_only_reference(w0, lr, steps):
    """Independent closed form: loss=||w||^2, grad=2w, SGD w <- w - lr*2w, `steps` times."""
    w = np.asarray(w0, dtype=np.float64).copy()
    for _ in range(steps):
        w = w - lr * 2.0 * w
    return w


def test_critic_update_does_not_write_actor():
    tag = "a4.critic_no_writeback"
    from swift.dev.config import RLConfig

    rl = RLConfig(rl_type="ppo", advantage_estimator="gae")
    actor = _ToyModel("actor", lr=0.1)
    critic = _ToyModel("critic", lr=0.05, actor=actor)
    state = _ToyState(actor, max_steps=2)
    trajs = [{"labels": [1, 2], "response_token_ids": [1, 2]} for _ in range(4)]
    lengths = [2] * 4
    w0 = actor.weight.detach().numpy().copy()
    c0 = critic.weight.detach().numpy().copy()
    steps = train_mini_batches(state, rl, trajs, lengths, train_batch_size=2, temperature=1.0, repeats=1, critic=critic)
    assert steps == 2, f"{tag}: expected 2 optimizer steps, got {steps}"
    # actor weights must equal the INDEPENDENT policy-only SGD reference exactly
    ref = _policy_only_reference(w0, 0.1, 2)
    got = actor.weight.detach().numpy().astype(np.float64)
    _close(np.abs(got - ref).max(), 0.0, 1e-6, tag)
    _record(tag, float(ref[0]), float(got[0]), 1e-6)
    # the critic DID move (its own lane ran) and saw task='value' on the original rows
    assert np.abs(critic.weight.detach().numpy() - c0).max() > 1e-6, f"{tag}: critic never updated"
    assert critic.tasks == ["value", "value"], f"{tag}: critic tasks {critic.tasks}"
    assert all(t is None for t in actor.tasks), f"{tag}: actor lane must not carry task=value"
    # (the weight equality against the independent policy-only reference above is the binding
    # write-back check: any critic-lane step on the actor parameter would break it)
    # reverse control: single-point defect -- critic optimizer ALSO steps the actor (leak=True).
    actor_r = _ToyModel("actor", lr=0.1)
    critic_r = _ToyModel("critic", lr=0.05, actor=actor_r, leak=True)
    state_r = _ToyState(actor_r, max_steps=2)
    w0r = actor_r.weight.detach().numpy().copy()
    train_mini_batches(state_r, rl, trajs, lengths, train_batch_size=2, temperature=1.0, repeats=1, critic=critic_r)
    ref_r = _policy_only_reference(w0r, 0.1, 2)
    got_r = actor_r.weight.detach().numpy().astype(np.float64)
    msg = _red(lambda: _close(np.abs(got_r - ref_r).max(), 0.0, 1e-6, tag), tag)
    MEASUREMENTS[-1]["reverse_measured"] = float(got_r[0])
    MEASUREMENTS[-1]["reverse_red"] = msg
    # restore GREEN: the clean actor/critic pair above already passed; re-run one clean step
    actor_g = _ToyModel("actor", lr=0.1)
    critic_g = _ToyModel("critic", lr=0.05, actor=actor_g)
    state_g = _ToyState(actor_g, max_steps=1)
    train_mini_batches(
        state_g, rl, trajs[:2], lengths[:2], train_batch_size=2, temperature=1.0, repeats=1, critic=critic_g
    )
    ref_g = _policy_only_reference(w0, 0.1, 1)
    _close(np.abs(actor_g.weight.detach().numpy().astype(np.float64) - ref_g).max(), 0.0, 1e-6, tag)
