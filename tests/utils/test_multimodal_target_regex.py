# Copyright (c) ModelScope Contributors. All rights reserved.
import re
from torch import nn
from types import SimpleNamespace

from swift.utils import get_multimodal_target_regex


def _make_dummy_moe_vlm():
    model = nn.Module()
    model.model_info = SimpleNamespace(is_moe_model=True)
    model.model_meta = SimpleNamespace(
        is_multimodal=True,
        model_arch=SimpleNamespace(
            language_model=['language_model'],
            vision_tower=[],
            aligner=[],
            lm_head='lm_head',
        ),
    )
    model.language_model = nn.Module()
    model.language_model.self_attn = nn.ModuleDict({
        'q_proj': nn.Linear(8, 8, bias=False),
        'o_proj': nn.Linear(8, 8, bias=False),
    })
    model.language_model.mlp = nn.ModuleDict({
        'gate': nn.Linear(8, 4, bias=False),
        'shared_expert_gate': nn.Linear(8, 1, bias=False),
        'gate_proj': nn.Linear(8, 16, bias=False),
        'up_proj': nn.Linear(8, 16, bias=False),
        'down_proj': nn.Linear(16, 8, bias=False),
    })
    return model


def test_exclude_router_excludes_gate_and_shared_expert_gate():
    model = _make_dummy_moe_vlm()
    pattern = get_multimodal_target_regex(
        model, freeze_llm=False, freeze_vit=True, freeze_aligner=True, exclude_router=True)
    assert not re.fullmatch(pattern, 'language_model.mlp.gate')
    assert not re.fullmatch(pattern, 'language_model.mlp.shared_expert_gate')
    assert re.fullmatch(pattern, 'language_model.mlp.gate_proj')
    assert re.fullmatch(pattern, 'language_model.mlp.up_proj')
    assert re.fullmatch(pattern, 'language_model.mlp.down_proj')
    assert re.fullmatch(pattern, 'language_model.self_attn.q_proj')


def test_include_router_keeps_gate_and_shared_expert_gate():
    model = _make_dummy_moe_vlm()
    pattern = get_multimodal_target_regex(
        model, freeze_llm=False, freeze_vit=True, freeze_aligner=True, exclude_router=False)
    assert re.fullmatch(pattern, 'language_model.mlp.gate')
    assert re.fullmatch(pattern, 'language_model.mlp.shared_expert_gate')
    assert re.fullmatch(pattern, 'language_model.mlp.gate_proj')
