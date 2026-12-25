# Copyright (c) ModelScope Contributors. All rights reserved.
"""Regression tests for saving checkpoints under the model's own key names."""
import json
import os
import torch
from safetensors.torch import save_file
from torch import nn
from transformers import GPT2Config, GPT2LMHeadModel
from types import SimpleNamespace

from swift.trainers.mixin import SwiftMixin
from swift.trainers.utils import align_state_dict_keys_to_model, verify_saved_checkpoint_keys


def _inner():
    return nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2))


def _save_safetensors(output_dir, keys):
    save_file({key: torch.zeros(1) for key in keys}, os.path.join(output_dir, 'model.safetensors'))


def test_strips_constant_prefix_and_keeps_values():
    inner = _inner()
    source = {
        f'model.language_model.{key}': torch.full((1, ), float(idx))
        for idx, key in enumerate(inner.state_dict())
    }
    aligned = align_state_dict_keys_to_model(source, inner)
    assert set(aligned) == set(inner.state_dict())
    for key, value in aligned.items():
        assert torch.equal(value, source[f'model.language_model.{key}'])


def test_noop_when_keys_match():
    inner = _inner()
    state_dict = dict(inner.state_dict())
    assert align_state_dict_keys_to_model(state_dict, inner) is state_dict


def test_noop_when_only_part_of_the_keys_are_prefixed():
    inner = _inner()
    state_dict = dict(inner.state_dict())
    for key in list(state_dict)[:2]:
        state_dict[f'model.{key}'] = state_dict.pop(key)
    assert align_state_dict_keys_to_model(state_dict, inner) is state_dict


def test_verify_reports_unexpected_keys(tmp_path):
    inner = _inner()
    _save_safetensors(tmp_path, inner.state_dict())
    assert verify_saved_checkpoint_keys(str(tmp_path), inner) is None

    _save_safetensors(tmp_path, [f'model.{key}' for key in inner.state_dict()])
    assert verify_saved_checkpoint_keys(str(tmp_path), inner) == {f'model.{key}' for key in inner.state_dict()}


def test_verify_reads_sharded_index(tmp_path):
    inner = _inner()
    weight_map = dict.fromkeys(inner.state_dict(), 'model-00001-of-00001.safetensors')
    with open(os.path.join(tmp_path, 'model.safetensors.index.json'), 'w') as f:
        json.dump({'weight_map': weight_map}, f)
    assert verify_saved_checkpoint_keys(str(tmp_path), inner) is None


def _save_model(model, output_dir, state_dict=None):
    trainer = nn.Module()
    trainer.model = model
    trainer.args = SimpleNamespace(
        tuner_type='full', safe_serialization=True, max_shard_size='5GB', use_flash_ckpt=False)
    SwiftMixin._save_model(trainer, str(output_dir), state_dict=state_dict)


def test_save_model_writes_model_keys(tmp_path):
    model = GPT2LMHeadModel(GPT2Config(n_layer=1, n_embd=16, n_head=2, vocab_size=32, tie_word_embeddings=False))

    _save_model(model, tmp_path / 'clean')
    assert verify_saved_checkpoint_keys(str(tmp_path / 'clean'), model) is None

    broken = {f'model.language_model.{key}': value for key, value in model.state_dict().items()}
    _save_model(model, tmp_path / 'broken', state_dict=broken)
    assert verify_saved_checkpoint_keys(str(tmp_path / 'broken'), model) is None


def test_save_model_writes_broken_keys_without_alignment(tmp_path, monkeypatch):
    monkeypatch.setattr('swift.trainers.mixin.align_state_dict_keys_to_model', lambda state_dict, model: state_dict)
    model = GPT2LMHeadModel(GPT2Config(n_layer=1, n_embd=16, n_head=2, vocab_size=32, tie_word_embeddings=False))
    broken = {f'model.language_model.{key}': value for key, value in model.state_dict().items()}
    _save_model(model, tmp_path / 'broken', state_dict=broken)
    assert verify_saved_checkpoint_keys(str(tmp_path / 'broken'), model)
