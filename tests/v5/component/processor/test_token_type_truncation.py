# Copyright (c) ModelScope Contributors. All rights reserved.
"""_truncate must keep token_type_ids / mm_token_type_ids aligned with input_ids."""
import torch

from swift.template.base import Template


def _template(max_length=4):
    t = object.__new__(Template)
    t.placeholder_tokens = []
    t.max_length = max_length
    return t


def test_truncate_token_type_ids_list():
    encoded = {'token_type_ids': [0, 0, 1, 1, 1, 1]}
    input_ids, _ = _template()._truncate(list(range(6)), None, encoded, 'right')
    assert input_ids == [0, 1, 2, 3]
    assert encoded['token_type_ids'] == [0, 0, 1, 1]


def test_truncate_2d_token_type_tensors():
    mask = torch.tensor([[0, 0, 1, 1, 1, 1]])
    encoded = {'token_type_ids': mask.clone(), 'mm_token_type_ids': mask.clone()}
    input_ids, _ = _template()._truncate(list(range(6)), None, encoded, 'left')
    assert input_ids == [2, 3, 4, 5]
    for key in ('token_type_ids', 'mm_token_type_ids'):
        assert encoded[key].shape == (1, 4)
        assert encoded[key].dtype == mask.dtype
        assert encoded[key].tolist() == [[1, 1, 1, 1]]
