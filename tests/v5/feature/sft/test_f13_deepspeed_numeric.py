# Copyright (c) ModelScope Contributors. All rights reserved.
"""F13 (gap_20261129) — Q07-2 (U3:17): ZeRO-2 world_size=1 numeric parity vs the non-DeepSpeed path.

The report's oracle is the NON-DeepSpeed numerics: the same initial weights, the same input, the
same client optimizer (torch AdamW) must give the same loss, the same gradients and the same
post-step parameters through twinkle's REAL ``DeepSpeedStrategy`` (accelerate + DeepSpeed ZeRO-2,
the product path ``sft --deepspeed zero2`` rides) as through a plain torch loop. fp32, CPU,
world_size=1 — measured reachable on this box (results/H/f_ut_gaps/f13_q072_strategy_cpu.log).

Reverse (single config point): doubling the ZeRO side's learning rate must move the post-step
parameters off the oracle (the comparison is numeric, not a tautology).

Unmarked L1-CPU; ``importorskip('deepspeed')`` per the report's dependency note.
"""
import os

import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('deepspeed')


def _dist_env(monkeypatch):
    for key, value in (('MASTER_ADDR', '127.0.0.1'), ('MASTER_PORT', '29613'),
                       ('RANK', '0'), ('WORLD_SIZE', '1'), ('LOCAL_RANK', '0')):
        monkeypatch.setenv(key, value)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')


def _model():
    torch.manual_seed(7)
    return torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.ReLU(), torch.nn.Linear(8, 8))


def _plain_side(model, x, lr):
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    loss = model(x).square().mean()
    loss.backward()
    grads = [p.grad.detach().clone() for p in model.parameters()]
    opt.step()
    return float(loss.detach()), grads, [p.detach().clone() for p in model.parameters()]


def _zero2_side(model, x, lr):
    from twinkle.model.transformers.strategy.deepspeed import DeepSpeedStrategy
    # ZeRO-2 moves grads into flat partitioned buffers (param.grad may be None afterwards), so
    # capture each parameter's gradient at computation time with a tensor hook.
    captured = {}
    for name, param in model.named_parameters():
        param.register_hook(lambda grad, name=name: captured.__setitem__(name, grad.detach().clone()))
    strategy = DeepSpeedStrategy(mixed_precision='no', deepspeed_config={
        'zero_optimization': {'stage': 2}, 'fp16': {'enabled': False},
        'train_micro_batch_size_per_gpu': 2, 'gradient_accumulation_steps': 1})
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    strategy.fill_auto(2, 1)
    engine, opt = strategy.accelerator.prepare(model, opt)
    loss = engine(x).square().mean()
    strategy.accelerator.backward(loss)
    grads = [captured[name] for name, _ in model.named_parameters()]
    opt.step()
    opt.zero_grad()
    return float(loss.detach()), grads, [p.detach().clone() for p in model.parameters()]


def test_zero2_world1_matches_plain_torch_numerics(monkeypatch):
    _dist_env(monkeypatch)
    x = torch.randn(2, 8)
    ref_model = _model()
    ds_model = _model()  # same seed -> identical initial weights
    for a, b in zip(ref_model.parameters(), ds_model.parameters()):
        assert torch.equal(a, b)
    ref_loss, ref_grads, ref_params = _plain_side(ref_model, x, lr=1e-3)
    ds_loss, ds_grads, ds_params = _zero2_side(ds_model, x, lr=1e-3)
    assert ds_loss == pytest.approx(ref_loss, rel=1e-5), (ds_loss, ref_loss)
    for g_ref, g_ds in zip(ref_grads, ds_grads):
        assert g_ds is not None
        assert torch.allclose(g_ref, g_ds, atol=1e-6), 'ZeRO-2 gradients diverge from plain torch'
    for p_ref, p_ds in zip(ref_params, ds_params):
        assert torch.allclose(p_ref, p_ds, atol=1e-6), 'ZeRO-2 post-step weights diverge'


def test_reverse_doubled_lr_moves_the_update(monkeypatch):
    _dist_env(monkeypatch)
    x = torch.randn(2, 8)
    ref_loss, _, ref_params = _plain_side(_model(), x, lr=1e-3)
    ds_loss, _, ds_params = _zero2_side(_model(), x, lr=2e-3)  # single-point perturbation
    assert ds_loss == pytest.approx(ref_loss, rel=1e-5)  # forward unchanged
    moved = [not torch.allclose(a, b, atol=1e-6) for a, b in zip(ref_params, ds_params)]
    assert any(moved), 'lr perturbation did not move the update -- the comparison is vacuous'
