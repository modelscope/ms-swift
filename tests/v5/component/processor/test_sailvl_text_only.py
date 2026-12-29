# Copyright (c) ModelScope Contributors. All rights reserved.
"""SailVL text-only rows must initialize labels and text embeddings in both template stacks."""

import copy
import importlib
import types

import pytest
import torch
from torch import nn

TEMPLATE_MODULES = [
    'swift.template.templates.seed',
    'swift.dev.template.families.seed',
]


def _load_template(module_name, monkeypatch):
    module = importlib.import_module(module_name)
    deepspeed_check = 'is_deepspeed_zero3_enabled' if '.dev.' in module_name else 'is_deepspeed_enabled'
    monkeypatch.setattr(module, deepspeed_check, lambda: False)
    return module, object.__new__(module.SailVLTemplate)


class _DummyVisionModel(nn.Module):

    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(32, 4)
        self.language_model = self
        self.vision_calls = 0

    def get_input_embeddings(self):
        return self.embedding

    def extract_feature(self, pixel_values):
        self.vision_calls += 1
        return torch.arange(self.embedding.embedding_dim, dtype=pixel_values.dtype).unsqueeze(0) + 10


@pytest.mark.parametrize('module_name', TEMPLATE_MODULES)
def test_sailvl_text_only_encode_preserves_labels(module_name, monkeypatch):
    module, template = _load_template(module_name, monkeypatch)
    base_encoded = {'input_ids': [1, 2, 3], 'labels': [-100, 4, 5]}
    monkeypatch.setattr(module.SailVLTemplate.__mro__[1], '_encode', lambda self, inputs: copy.deepcopy(base_encoded))
    template.processor = types.SimpleNamespace()

    encoded = template._encode(types.SimpleNamespace(images=[]))

    assert encoded['input_ids'] == [1, 2, 3]
    assert encoded['labels'] == [-100, 4, 5]
    assert encoded['loss_scale'] is None


@pytest.mark.parametrize('module_name', TEMPLATE_MODULES)
def test_sailvl_text_only_post_encode_returns_text_embeddings(module_name, monkeypatch):
    _, template = _load_template(module_name, monkeypatch)
    model = _DummyVisionModel()
    input_ids = torch.tensor([[1, 2, 3]])

    output = template._post_encode(model, {'input_ids': input_ids})

    torch.testing.assert_close(output['inputs_embeds'], model.get_input_embeddings()(input_ids))
    assert model.vision_calls == 0


@pytest.mark.parametrize('module_name', TEMPLATE_MODULES)
def test_sailvl_image_post_encode_still_replaces_visual_tokens(module_name, monkeypatch):
    _, template = _load_template(module_name, monkeypatch)
    template.img_context_token_id = 9
    model = _DummyVisionModel()
    input_ids = torch.tensor([[1, 9, 3]])
    pixel_values = torch.zeros((1, 3, 32, 32))

    output = template._post_encode(model, {'input_ids': input_ids, 'pixel_values': pixel_values})

    base = model.get_input_embeddings()(input_ids)
    assert model.vision_calls == 1
    torch.testing.assert_close(output['inputs_embeds'][0, 0], base[0, 0])
    torch.testing.assert_close(output['inputs_embeds'][0, 2], base[0, 2])
    expected_visual = torch.arange(model.embedding.embedding_dim, dtype=base.dtype) + 10
    torch.testing.assert_close(output['inputs_embeds'][0, 1], expected_visual)
