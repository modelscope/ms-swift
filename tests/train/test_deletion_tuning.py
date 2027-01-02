# Copyright (c) ModelScope Contributors. All rights reserved.
import copy
import pytest
import runpy
import torch
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from swift.callbacks import callbacks_map
from swift.metrics import MeanMetric
from swift.tuner_plugin import model_prepare_hooks, tuners_map

EXAMPLE = Path(__file__).resolve().parents[2] / 'examples/v4/train/tuners/deletion'


@pytest.fixture
def plugin(monkeypatch):
    monkeypatch.delenv('DELETION_CALIBRATION', raising=False)
    with patch.dict(tuners_map), patch.dict(callbacks_map), patch.dict(model_prepare_hooks):
        yield SimpleNamespace(**runpy.run_path(str(EXAMPLE / 'deletion_plugin.py')))


@pytest.fixture
def base():
    # 15 weights also exercise padding in the last byte of the packed mask.
    model = torch.nn.Module()
    model.layer = torch.nn.Module()
    model.layer.mlp = torch.nn.Module()
    model.layer.mlp.gate_proj = torch.nn.Linear(5, 3)
    model.head = torch.nn.Linear(3, 2)
    return model


def test_train_and_deploy(plugin, base, tmp_path):
    tuner = tuners_map['deletion']
    model = tuner.prepare_model(None, copy.deepcopy(base))
    gate = model.layer.mlp.gate_proj
    assert [n for n, p in model.named_parameters() if p.requires_grad] == ['layer.mlp.gate_proj.logits']
    assert (gate.logits < 0).sum() == 1
    x = torch.ones(2, 5)
    gate(x).sum().backward()
    assert gate.logits.grad.abs().sum() > 0
    assert torch.equal(gate.weight, base.layer.mlp.gate_proj.weight)
    with torch.no_grad():
        sampled = gate(x)
    assert torch.equal(sampled, gate.eval()(x))
    tuner.save_pretrained(model, tmp_path, state_dict=model.state_dict())
    (tmp_path / 'gates.safetensors').unlink()
    with pytest.raises(ValueError, match='inference-only'):
        tuner.from_pretrained(copy.deepcopy(base), tmp_path, is_trainable=True)
    deployed = tuner.from_pretrained(copy.deepcopy(base), tmp_path)
    assert type(deployed.layer.mlp.gate_proj) is torch.nn.Linear
    assert torch.equal(sampled, deployed.layer.mlp.gate_proj(x))


@pytest.mark.parametrize('trainable', [False, True])
def test_reject_changed_base(plugin, base, tmp_path, trainable):
    tuner = plugin.DeletionTuner
    tuner.save_pretrained(tuner.prepare_model(None, copy.deepcopy(base)), tmp_path)
    with torch.no_grad():
        base.layer.mlp.gate_proj.weight[0, 0] += 1
    before = base.layer.mlp.gate_proj.weight.clone()
    with pytest.raises(ValueError, match='target weights'):
        tuner.from_pretrained(base, tmp_path, is_trainable=trainable)
    assert torch.equal(before, base.layer.mlp.gate_proj.weight)


def make_trainer(model):
    trainer = SimpleNamespace(
        state=SimpleNamespace(max_steps=4, log_history=[]),
        accelerator=SimpleNamespace(optimizer_step_was_skipped=False),
        custom_metrics={'train': defaultdict(lambda: MeanMetric(device='cpu'))},
        compute_loss=lambda m, batch: m.layer.mlp.gate_proj(torch.ones(1, 5)).sum())
    callback = callbacks_map['deletion'](None, trainer)
    callback.on_init_end(None, trainer.state, None, model)
    return trainer, callback


def test_accumulation_and_resume_without_logs(plugin, base, tmp_path):
    tuner = plugin.DeletionTuner
    model = tuner.prepare_model(None, copy.deepcopy(base))
    trainer, callback = make_trainer(model)
    gate = model.layer.mlp.gate_proj
    optimizer = torch.optim.AdamW([gate.logits], lr=1e-3, weight_decay=0.1)

    def update(*advantages):
        optimizer.zero_grad()
        for advantage in advantages:
            batch = {'grpo_batch': SimpleNamespace(advantages=torch.tensor([advantage]))}
            trainer.compute_loss(model, batch).backward()
        callback.on_pre_optimizer_step(None, trainer.state, None)
        if not trainer.accelerator.optimizer_step_was_skipped:
            optimizer.step()
        callback.on_step_end(None, trainer.state, None)

    update(1., 0.)
    assert model._deletion_steps == 1
    before = gate.logits.detach().clone()
    update(0., 0.)
    assert torch.equal(before, gate.logits)
    assert optimizer.state[gate.logits]['step'] == 1
    trainer.accelerator.optimizer_step_was_skipped = True
    update(1.)
    assert model._deletion_steps == 1
    assert trainer.custom_metrics['train']['deletion/update_rate'].compute()['value'] == pytest.approx(1 / 3)
    tuner.save_pretrained(model, tmp_path)
    resumed = tuner.from_pretrained(base, tmp_path, is_trainable=True)
    restored, _ = make_trainer(resumed)
    restored._load_from_checkpoint(tmp_path)
    assert restored.state.log_history == []
    assert torch.equal(restored.compute_loss(resumed, {}), trainer.compute_loss(model, {}))
    assert resumed.layer.mlp.gate_proj.alpha == gate.alpha == 4000.


def test_callback_is_scoped_to_deletion(plugin, base):
    args = SimpleNamespace(tuner_type='lora', training_args=SimpleNamespace(callbacks=[]))
    assert model_prepare_hooks['deletion'](args, base) is base
    assert not args.training_args.callbacks


def test_soft_mask_tail(plugin):
    logits = torch.tensor([0.02], requires_grad=True)
    plugin.soft_mask(logits, 1000.).backward()
    assert logits.grad.item() > 0


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
def test_mixed_precision_preserves_fp32_logits(plugin, base, dtype):
    gate = plugin.DeletionTuner.prepare_model(None, base.to(dtype)).layer.mlp.gate_proj
    assert gate.weight.dtype == dtype
    assert gate.logits.dtype == torch.float32
    assert gate(torch.ones(1, 5, dtype=dtype)).dtype == dtype


def test_calibration_failure_removes_hooks(plugin, base, tmp_path):
    path = tmp_path / 'empty.jsonl'
    path.write_text('')
    layer = base.layer.mlp.gate_proj
    with pytest.raises(ValueError, match='every target'):
        plugin.calibrate(base, plugin.targets(base), None, path)
    assert layer.training and not layer._forward_pre_hooks


def test_reject_unsupported_backends(plugin, base):
    args = SimpleNamespace(
        tuner_type='deletion',
        task_type='causal_lm',
        rlhf_type='grpo',
        use_vllm=True,
        training_args=SimpleNamespace(world_size=1, fsdp=None, deepspeed=None, load_best_model_at_end=False))
    with pytest.raises(ValueError, match='use_vllm'):
        plugin.prepare_deletion(args, base)
    args.training_args.world_size = 2
    with pytest.raises(ValueError, match='single-process'):
        plugin.prepare_deletion(args, base)
