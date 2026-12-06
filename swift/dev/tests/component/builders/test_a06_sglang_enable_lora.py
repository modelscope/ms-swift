# Copyright (c) ModelScope Contributors. All rights reserved.
"""A-06 sglang_lora: _enable_lora reserves rank AND target modules for sglang's lazy LoRA.

Zero-card. Oracle: sglang's check_lora_server_args requires both max_lora_rank and lora_target_modules
when lora_paths is empty at engine build; the vllm branch already sized rank, the sglang branch did not.
"""
import json
import os

import torch
from safetensors.torch import save_file

from swift.dev.builder.sampler import _enable_lora, _sglang_lora_target_modules


def _adapter(tmp_path, r=8, suffixes=('q_proj', 'in_proj_qkv', 'in_proj_a')):
    d = os.path.join(tmp_path, 'ckpt')
    os.makedirs(d, exist_ok=True)
    sd = {}
    for i, s in enumerate(suffixes):
        sd[f'base_model.model.model.layers.{i}.{s}.lora_A.weight'] = torch.randn(r, 16)
        sd[f'base_model.model.model.layers.{i}.{s}.lora_B.weight'] = torch.randn(16, r)
    save_file(sd, os.path.join(d, 'adapter_model.safetensors'))
    with open(os.path.join(d, 'adapter_config.json'), 'w') as f:
        json.dump({'r': r, 'target_modules': '^regex$'}, f)
    return d


def test_sglang_branch_sets_rank_and_targets(tmp_path):
    ad = _adapter(tmp_path)
    kwargs = {}
    _enable_lora(kwargs, 'sglang', [ad])
    assert kwargs['enable_lora'] is True
    assert kwargs['max_loras_per_batch'] == 1
    assert kwargs['max_lora_rank'] == 8
    assert kwargs['lora_target_modules'] == ['in_proj_a', 'in_proj_qkv', 'q_proj']


def test_sglang_explicit_user_args_win(tmp_path):
    ad = _adapter(tmp_path)
    kwargs = {'max_lora_rank': 32, 'lora_target_modules': ['all'], 'max_loras_per_batch': 4}
    _enable_lora(kwargs, 'sglang', [ad])
    assert kwargs['max_lora_rank'] == 32
    assert kwargs['lora_target_modules'] == ['all']
    assert kwargs['max_loras_per_batch'] == 4


def test_sglang_unreadable_weights_fall_back_to_all(tmp_path):
    d = os.path.join(tmp_path, 'hubid')
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, 'adapter_config.json'), 'w') as f:
        json.dump({'r': 16}, f)
    assert _sglang_lora_target_modules([d]) == ['all']
    kwargs = {}
    _enable_lora(kwargs, 'sglang', [d])
    assert kwargs['lora_target_modules'] == ['all']
    assert kwargs['max_lora_rank'] == 16


def test_vllm_branch_unchanged(tmp_path):
    ad = _adapter(tmp_path)
    kwargs = {}
    _enable_lora(kwargs, 'vllm', [ad])
    assert kwargs['max_lora_rank'] == 8 and kwargs['max_loras'] == 1
    assert 'lora_target_modules' not in kwargs


def test_transformers_branch_noop(tmp_path):
    ad = _adapter(tmp_path)
    kwargs = {}
    _enable_lora(kwargs, 'transformers', [ad])
    assert kwargs == {}