# Copyright (c) ModelScope Contributors. All rights reserved.
"""ZeRO-2 world_size=1 (fp32, CPU) must match the non-DeepSpeed plain-torch numerics: same loss,
gradients and post-step parameters from the same initial weights, input and client optimizer."""
import os
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('deepspeed')


@pytest.fixture(autouse=True)
def _isolated_deepspeed_state(monkeypatch):
    """Pin the declared fp32/CPU/world1 contract and undo the process-global DeepSpeed state.

    CVD='' alone does NOT force the CPU accelerator once torch.cuda has cached a positive device
    count: DS_ACCELERATOR=cpu plus clearing the cached real_accelerator.ds_accelerator is required.
    Teardown must reset AcceleratorState and restore os.environ: deepspeed.initialize leaves the
    default process group initialized and accelerate sets ACCELERATE_USE_DEEPSPEED=true.
    """
    from accelerate.state import AcceleratorState
    env_before = dict(os.environ)
    AcceleratorState._reset_state(reset_partial_state=True)
    from deepspeed.accelerator import real_accelerator
    monkeypatch.setattr(real_accelerator, 'ds_accelerator', None)
    yield monkeypatch
    AcceleratorState._reset_state(reset_partial_state=True)
    os.environ.clear()
    os.environ.update(env_before)


@pytest.fixture(autouse=True, scope='module')
def _release_deepspeed_process_group():
    """After the LAST test of this module, release the default process group and the cached
    deepspeed parallel groups so the next file starts from a clean process.

    Per-test destruction is wrong: deepspeed caches its data-parallel groups in globals and
    _init_tp_mesh_device early-returns while they are set, so a later test would broadcast over a
    dead group; within the module tests reuse the live group.
    """
    yield
    import torch.distributed as dist
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()
    from deepspeed.utils import groups as ds_groups
    ds_groups._TENSOR_MODEL_PARALLEL_GROUP = None
    ds_groups._DATA_PARALLEL_GROUP = None
    ds_groups._MODEL_PARALLEL_GROUP = None


def _dist_env(monkeypatch):
    for key, value in (('MASTER_ADDR', '127.0.0.1'), ('MASTER_PORT', '29613'), ('RANK', '0'), ('WORLD_SIZE', '1'),
                       ('LOCAL_RANK', '0')):
        monkeypatch.setenv(key, value)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    monkeypatch.setenv('DS_ACCELERATOR', 'cpu')
    # ACCELERATE_USE_CPU pins the CPU branch: torch.cuda.is_available() stays True on a GPU-visible
    # host even with CVD='', and deepspeed's TorchBackend otherwise dies building the shm op.
    monkeypatch.setenv('ACCELERATE_USE_CPU', 'true')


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
    strategy = DeepSpeedStrategy(
        mixed_precision='no',
        deepspeed_config={
            'zero_optimization': {
                'stage': 2
            },
            'fp16': {
                'enabled': False
            },
            'train_micro_batch_size_per_gpu': 2,
            'gradient_accumulation_steps': 1
        })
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
