# Copyright (c) ModelScope Contributors. All rights reserved.
"""Cog templates must keep loss_scale aligned and preserve images in mixed batches."""
import copy
import types

import pytest
import torch

import swift.template.templates.glm as glm
from swift.template.base import Template
from swift.template.templates.glm import Cog2VideoTemplate, CogTemplate


def _model_stub():
    return types.SimpleNamespace(
        build_conversation_input_ids=lambda *args, **kwargs: {
            'token_type_ids': torch.tensor([0, 1, 1]),
            'images': [torch.zeros(3, 4, 4)],
        },
        dtype=torch.float32)


def test_cog_encode_extends_loss_scale(monkeypatch):
    encoded = {'input_ids': [10, 11], 'labels': [-100, 11], 'loss_scale': [0., 2.]}
    monkeypatch.setattr(Template, '_encode', lambda self, inputs: copy.deepcopy(encoded))
    template = object.__new__(CogTemplate)
    template.model = _model_stub()
    template.processor = types.SimpleNamespace(pad_token_id=0)
    template.model_info = types.SimpleNamespace(torch_dtype=torch.float32)
    inputs = types.SimpleNamespace(images=[object()], to_history=lambda: {'query': 'q', 'history': []})

    out = template._encode(inputs)

    assert out['input_ids'] == [10, 0, 0, 11]
    assert out['labels'] == [-100, -100, -100, 11]
    assert out['loss_scale'] == [0., 0., 0., 2.]


def test_cog2video_encode_extends_loss_scale(monkeypatch):
    encoded = {'input_ids': [10, 11], 'labels': [-100, 11], 'loss_scale': [0., 2.]}
    monkeypatch.setattr(Template, '_encode', lambda self, inputs: copy.deepcopy(encoded))
    monkeypatch.setattr(glm, 'load_batch', lambda paths, fn: [torch.zeros(3, 4, 4)] if paths else [])
    template = object.__new__(Cog2VideoTemplate)
    template.model = _model_stub()
    template.processor = types.SimpleNamespace(pad_token_id=0)
    template.model_info = types.SimpleNamespace(torch_dtype=torch.float32)
    inputs = types.SimpleNamespace(videos=['dummy.mp4'], to_history=lambda: {'query': 'q', 'history': []})

    out = template._encode(inputs)

    assert out['input_ids'] == [10, 0, 0, 11]
    assert out['loss_scale'] == [0., 0., 0., 2.]


@pytest.mark.parametrize('image_first', [True, False])
def test_cog_collator_preserves_images_in_mixed_batch(monkeypatch, image_first):
    monkeypatch.setattr(Template, '_data_collator', lambda self, batch, **kwargs: {})
    img = torch.ones(1, 3, 4, 4)
    img_row = {'images': [[img]]}
    txt_row = {}
    batch = [img_row, txt_row] if image_first else [txt_row, img_row]

    res = object.__new__(CogTemplate)._data_collator(batch)

    assert len(res['images']) == 2
    if image_first:
        assert res['images'][0][0] is img and res['images'][1] == []
    else:
        assert res['images'][0] == [] and res['images'][1][0] is img


def test_cogagent_rejects_mixed_batch(monkeypatch):
    monkeypatch.setattr(Template, '_data_collator', lambda self, batch, **kwargs: {})
    img = torch.ones(1, 3, 4, 4)
