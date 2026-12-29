# Copyright (c) ModelScope Contributors. All rights reserved.
"""PaliGemma token_type_ids must put the last prompt token in 0 and the first answer token in 1."""
import copy
import types

import pytest

from swift.template.base import Template
from swift.template.templates.gemma import PaliGemmaTemplate


@pytest.mark.parametrize('labels,expected', [
    ([-100, -100, 5, 6], [0, 0, 1, 1]),
    ([-100, -100, -100, -100], [0, 0, 0, 0]),
])
def test_paligemma_token_type_boundary(monkeypatch, labels, expected):
    encoded = {'input_ids': [1, 2, 3, 4], 'labels': labels}
    monkeypatch.setattr(Template, '_encode', lambda self, inputs: copy.deepcopy(encoded))
    template = object.__new__(PaliGemmaTemplate)
    template.processor = types.SimpleNamespace()

    out = template._encode(types.SimpleNamespace(images=[]))

    assert out['token_type_ids'] == expected
