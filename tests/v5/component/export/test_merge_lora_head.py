# Copyright (c) ModelScope Contributors. All rights reserved.
"""Merging a seq_cls adapter whose trained head rides task_head.safetensors into a model that
builds its own classification head: the rows go into that head, so the merged dir stays a
standard ``*ForSequenceClassification``.
"""
import pytest
import torch
from safetensors.torch import save_file

from swift.dev.recipe.export.merge_lora import _restore_trained_head


def _sidecar(tmp_path, **tensors):
    path = str(tmp_path / 'task_head.safetensors')
    save_file(tensors, path)
    return path


def _native_head(num_labels=2, hidden=4):
    return torch.nn.Linear(hidden, num_labels)


def test_trained_rows_land_in_the_native_head(tmp_path):
    head = _native_head()
    path = _sidecar(
        tmp_path, **{
            'task_head.classifier.weight': torch.full((2, 4), 0.25),
            'task_head.classifier.bias': torch.tensor([0.5, -0.5])
        })

    _restore_trained_head(head, path)

    assert torch.equal(head.weight, torch.full((2, 4), 0.25))
    assert torch.equal(head.bias, torch.tensor([0.5, -0.5]))


def test_wider_trained_head_fills_the_first_rows(tmp_path):
    """A multi-LoRA slot trains a wider head than the deployment's num_labels; only the first rows count."""
    head = _native_head(num_labels=2)
    path = _sidecar(
        tmp_path, **{
            'task_head.classifier.weight': torch.arange(12, dtype=torch.float32).reshape(3, 4),
            'task_head.classifier.bias': torch.tensor([9.0, 8.0, 7.0])
        })

    _restore_trained_head(head, path)

    assert torch.equal(head.weight, torch.arange(8, dtype=torch.float32).reshape(2, 4))
    assert torch.equal(head.bias, torch.tensor([9.0, 8.0]))


def test_narrower_trained_head_is_rejected(tmp_path):
    head = _native_head(num_labels=3)
    path = _sidecar(tmp_path, **{'task_head.classifier.weight': torch.zeros(2, 4)})

    with pytest.raises(ValueError, match='num_labels does not match'):
        _restore_trained_head(head, path)


def test_head_without_the_named_parameter_is_rejected(tmp_path):
    head = _native_head()
    path = _sidecar(tmp_path, **{'task_head.classifier.weight': torch.zeros(2, 4)})

    with pytest.raises(ValueError, match=r'tensors ending in \.bias'):
        _restore_trained_head(head, path)
