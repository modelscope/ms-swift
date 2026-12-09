# Copyright (c) ModelScope Contributors. All rights reserved.
"""Pins the twinkle surface dev consumes and the template surface dev supplies; update a pin only
together with a deliberate dev-side adaptation, never silently."""

import pytest

#: ``(class, member, dev consumer)`` for every twinkle symbol dev's runtime touches.
TWINKLE_SURFACE = (
    # -- Template: the encode entry points twinkle's Model and samplers call --------------------------
    ('twinkle.template.Template', 'encode', 'sampler/generation.py:53, vllm_sampler.py:217, sglang:154'),
    ('twinkle.template.Template', 'batch_encode', 'model/transformers.py:669 (_not_encoded fallback)'),
    ('twinkle.template.Template', 'pre_forward_hook', 'model/transformers.py:540'),
    ('twinkle.template.Template', 'is_multimodal', 'model/transformers.py:_resolve_mm_graph_context'),
    ('twinkle.template.Template', 'encode_prompt', 'vllm_sampler.py/sglang_sampler.py trajectory path'),
    ('twinkle.template.Template', 'append_completion', 'sampler generation/response attachment'),
    ('twinkle.template.Template', 'decode_response', 'sampler/base.py:decode_response'),
    ('twinkle.template.Template', 'decode_message', 'partial_rollout.py:merged response'),
    # -- InputProcessor: the base class dev's processor builds on -------------------------------------
    ('twinkle.processor.InputProcessor', 'padding_map', 'processor/base.py:51-55'),
    ('twinkle.processor.InputProcessor', 'VLM_CONCAT_FIELDS', 'processor/base.py (media concat boundary)'),
    ('twinkle.processor.InputProcessor', 'prepare_inputs', 'processor/base.py:100 (super())'),
    ('twinkle.processor.InputProcessor', 'collate_fn', 'processor/base.py:203 (super())'),
    ('twinkle.processor.InputProcessor', 'to_transformers_dict', 'processor/base.py:240 (super())'),
    ('twinkle.processor.InputProcessor', 'pad_cp', 'processor/base.py:266 (super())'),
    ('twinkle.processor.InputProcessor', 'split_cp', 'processor/base.py:269 (super())'),
    ('twinkle.processor.InputProcessor', '_get_packed_seq_params', 'processor/base.py:63 (super())'),
)

#: What dev's Template must provide for twinkle to drive it.
TEMPLATE_MUST_HAVE = (
    'encode',
    'batch_encode',
    'pre_forward_hook',
    'is_multimodal',
    'encode_prompt',
    'append_completion',
    'finalize_appended_features',
    'decode_response',
    'decode_message',
)

#: Twinkle members absent by design on dev; empty because dev Template inherits the whole twinkle
#: surface. Pin any future deliberate gap here to re-activate the diverged/missing assertions.
KNOWN_DIVERGENCE = {}

#: Dev overrides of members twinkle no longer defines; each must stay DEAD -- if twinkle brings the
#: name back this test fails so the override can be re-evaluated (and removed if redundant).
DEAD_OVERRIDES = {
    'postprocess_tensor_gather':
    'no caller nor definition anywhere in twinkle dev-swift-v5 (grepped src/); '
    'twinkle reshapes via postprocess_tensor_cp / postprocess_tensor_sp',
}


def _resolve(dotted: str):
    import importlib

    module, _, name = dotted.rpartition('.')
    return getattr(importlib.import_module(module), name)


def test_dev_template_provides_required_surface():
    """Every member twinkle calls on a stored template exists on dev's Template -- or is a pinned divergence."""
    from swift.dev.template import Template

    missing_impl, missing_twinkle, diverged = [], [], []
    for member in TEMPLATE_MUST_HAVE:
        if not hasattr(Template, member):
            missing_impl.append(member)
    assert not missing_impl, (f'dev Template lacks {missing_impl}, which twinkle calls on whatever set_template stored '
                              '(e.g. vllm_sampler.py -> append_completion)')
    for member, reason in KNOWN_DIVERGENCE.items():
        from twinkle.template import Template as TwinkleTemplate

        if not hasattr(TwinkleTemplate, member):
            missing_twinkle.append(member)
        if hasattr(Template, member):
            diverged.append(f'{member}: {reason}')
    assert not missing_twinkle, (
        f'{missing_twinkle} are pinned as known divergences but twinkle no longer defines them; '
        'drop them from KNOWN_DIVERGENCE')
    assert not diverged, ('these were pinned as deliberate gaps but now exist on dev Template; drop them from '
                          'KNOWN_DIVERGENCE (or keep and re-justify):\n' + '\n'.join(diverged))


def test_twinkle_surface_exists():
    """Every symbol dev reaches for must exist wherever twinkle puts it today."""
    missing = []
    for dotted, member, consumer in TWINKLE_SURFACE:
        try:
            target = _resolve(dotted)
        except Exception as exc:  # noqa: BLE001
            missing.append(f'{dotted}: cannot import ({exc}) [consumer: {consumer}]')
            continue
        if not hasattr(target, member):
            missing.append(f'{dotted}.{member} is gone [consumer: {consumer}]')
    assert not missing, ('twinkle dev-swift-v5 surface drifted; either update the pin or adapt the consumer:\n'
                         + '\n'.join(missing))


def test_processor_contract_members_match_twinkle():
    """The members dev's InputProcessor overrides must still exist upstream, or the override is dead code."""
    from twinkle.processor import InputProcessor as TwinkleIP

    from swift.dev.processor import InputProcessor

    overridden = {'prepare_inputs', 'collate_fn', 'to_transformers_dict', 'split_cp'}
    for name in overridden:
        assert hasattr(TwinkleIP, name), f'twinkle InputProcessor lost {name}, which dev overrides'
        assert name in vars(InputProcessor), f'dev InputProcessor must override {name} to stay in contract'
    assert '_get_packed_seq_params' not in vars(InputProcessor)
    assert InputProcessor._get_packed_seq_params is TwinkleIP._get_packed_seq_params


@pytest.mark.parametrize(
    'method',
    [
        'encode_prompt',
        'append_completion',
        'render_delta',
        'decode_message',
        'decode_response',
        'finalize_appended_features',
    ],
)
def test_phase3_role_method_signatures_match(method):
    import inspect
    from twinkle.template import Template as TwinkleTemplate

    from swift.dev.template import Template as SwiftTemplate

    swift_params = list(inspect.signature(getattr(SwiftTemplate, method)).parameters)
    twinkle_params = list(inspect.signature(getattr(TwinkleTemplate, method)).parameters)
    assert swift_params == twinkle_params


def test_templates_satisfy_shared_runtime_protocol():
    from twinkle.template import Template as TwinkleTemplate
    from twinkle.template.contract import TemplateProtocol

    from swift.dev.template import Template as SwiftTemplate

    assert isinstance(object.__new__(SwiftTemplate), TemplateProtocol)
    assert isinstance(object.__new__(TwinkleTemplate), TemplateProtocol)


def test_twinkle_template_encoder_hook_signature():
    """Pin twinkle's _encode_messages signature: dev's batch_encode feeds it via
    (trajectory, add_generation_prompt, with_labels), so any drift must be caught."""
    import inspect
    from twinkle.template import Template as TwinkleTemplate

    params = list(inspect.signature(TwinkleTemplate._encode_messages).parameters)
    assert params == [
        'self', 'trajectory', 'add_generation_prompt', 'with_labels', 'kwargs'
    ], (f'twinkle changed _encode_messages signature to {params}; update dev Template.batch_encode, which '
        'feeds it via the same (trajectory, add_generation_prompt, with_labels) call shape')
