# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest
import torch

from swift.template.message_tree import merge_message_branches, message_tree_attention_mask


def _branch(tokens, labels, pixels=None):
    return {
        'input_ids': tokens,
        'labels': labels,
        'mm_token_type_ids': torch.tensor([0, 1, 0, 0, 0]),
        'image_grid_thw': torch.tensor([[1, 2, 2]]),
        'pixel_values': torch.zeros(4, 4) if pixels is None else pixels,
    }


def test_shared_prefix_keeps_predictor_and_eos():
    rows = [_branch([3, 4, 5, a, 9], [-100, -100, -100, a, 9]) for a in (7, 8)]
    merged = merge_message_branches(rows)
    assert merged['input_ids'] == [3, 4, 5, 7, 9, 5, 8, 9]
    assert merged['labels'] == [-100, -100, -100, 7, 9, -100, 8, 9]
    assert merged['message_tree_lengths'] == [2, 3, 3]
    assert merged['mm_token_type_ids'].tolist() == [0, 1, 0, 0, 0, 0, 0, 0]


def test_unequal_media_is_rejected():
    first = _branch([3, 4, 5, 7, 9], [-100, -100, -100, 7, 9])
    second = _branch([3, 4, 5, 8, 9], [-100, -100, -100, 8, 9], torch.ones(4, 4))
    with pytest.raises(ValueError, match='identical preprocessed images'):
        merge_message_branches([first, second])


def test_tree_mask_isolates_branches_and_padding():
    mask = message_tree_attention_mask(torch.tensor([[0, 0, 1, 1, 2, 2, -1]]))[0, 0]
    assert mask.nonzero().tolist() == [
        [0, 0],
        [1, 0],
        [1, 1],
        [2, 0],
        [2, 1],
        [2, 2],
        [3, 0],
        [3, 1],
        [3, 2],
        [3, 3],
        [4, 0],
        [4, 1],
        [4, 4],
        [5, 0],
        [5, 1],
        [5, 4],
        [5, 5],
        [6, 6],
    ]


def test_collator_restores_each_branch_positions(monkeypatch):
    from swift.template.base import Template
    from swift.template.templates.qwen import Qwen3VLMessageTreeTemplate

    rows = [_branch([3, 4, 5, a, 9], [-100, -100, -100, a, 9]) for a in (7, 8)]
    merged = merge_message_branches(rows)

    def collate(self, batch, padding_to=None):
        grid = batch[0].pop('image_grid_thw')
        return {'input_ids': torch.tensor([batch[0]['input_ids']]), 'image_grid_thw': grid}

    def rope(ids, types, image_grid_thw):
        assert types.tolist() == [[0, 1, 0, 0, 0]]
        assert image_grid_thw.tolist() == [[1, 2, 2]]
        return torch.arange(ids.shape[-1]).expand(3, 1, -1), None

    monkeypatch.setattr(Template, '_data_collator', collate)
    template = object.__new__(Qwen3VLMessageTreeTemplate)
    monkeypatch.setattr(template, '_get_get_rope_index', lambda: rope)
    result = template._data_collator([merged])
    assert result['position_ids'][:, 0].tolist() == [[0, 1, 2, 3, 4, 2, 3, 4]] * 3
    assert result['message_tree_branch_ids'].tolist() == [[0, 0, 1, 1, 1, 2, 2, 2]]
