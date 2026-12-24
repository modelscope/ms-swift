# Copyright (c) ModelScope Contributors. All rights reserved.
"""Compare Hy4-flash SFT and generation prompts with the checkpoint's own chat template."""
import os
import pytest

from swift.dev.builder import build_template
from swift.dev.builder.model import load_model_processor
from swift.dev.config import ModelConfig, TemplateConfig
from swift.dev.model.loader import match_model_types_by_architectures
from swift.dev.template import INFER, TRAIN


@pytest.fixture(scope='module')
def processor():
    pytest.importorskip('transformers.models.hy_v4_flash')
    model = os.getenv('HY4_FLASH_MODEL_DIR', 'Tencent-Hunyuan/Hy4-flash')
    family, = match_model_types_by_architectures(['HYV4FlashForConditionalGeneration'])
    _, proc = load_model_processor(ModelConfig(model=model, model_type=family), load_model=False)
    return proc


def _cases():
    user = dict(role='user', content='1+1=?')
    answer = dict(role='assistant', content='2')
    reasoned = dict(answer, reasoning_content='R2')
    history = [dict(role='user', content='0+1=?'), dict(role='assistant', content='1', reasoning_content='R1')]
    return [
        ([user], None),
        ([dict(role='system', content='Be brief.'), user], None),
        ([user, answer], None),
        ([user, reasoned], None),
        ([user, dict(answer, reasoning='R2')], None),
        ([user, dict(answer, reasoning_content='\nR2\n')], None),
        ([user, dict(reasoned, content='\n2')], None),
        ([user, dict(reasoned, content='literal <think> 2')], None),
        ([user, dict(reasoned, reasoning='preferred')], None),
        ([user, dict(reasoned, reasoning='')], None),
        ([user, dict(answer, reasoning_content=42)], None),
        ([history[0], dict(history[1], content=' 1\n '), user, reasoned], False),
        ([history[0], dict(history[1], content='1</think:opensource>tail'), user, reasoned], False),
        (history + [user], None),
        (history + [user, reasoned], None),
        (history + [user, reasoned], True),
        (history + [user, reasoned], False),
    ]


@pytest.mark.parametrize('backend', ['swift', 'jinja'])
@pytest.mark.parametrize('per_sample', [False, True])
@pytest.mark.parametrize('enabled', [None, True, False])
@pytest.mark.parametrize('messages,keep', _cases())
def test_hy4_thinking(processor, backend, per_sample, enabled, messages, keep):
    kwargs = {}
    if enabled is not None:
        kwargs['reasoning_effort'] = 'high' if enabled else 'no_think'
    if keep is not None:
        kwargs['preserved_thinking'] = keep
    generate = messages[-1]['role'] == 'user'
    expected = processor.apply_chat_template(
        messages, tokenize=True, return_dict=True, return_tensors='pt', add_generation_prompt=generate, **kwargs)
    config = TemplateConfig(
        template_backend=backend,
        enable_thinking=None if per_sample else enabled,
        preserve_thinking=None if per_sample else keep)
    template = build_template(config, processor)
    row = {'messages': messages, 'chat_template_kwargs': kwargs if per_sample else {}}
    encoded = template.encode(row, intent=INFER if generate else TRAIN)
    assert encoded['input_ids'] == expected['input_ids'][0].tolist()
    if not generate:
        target = processor.tokenizer.decode([token for token in encoded['labels'] if token != -100])
        assert '2<｜hy_end:opensource｜>' in target
        if backend == 'swift':
            assert '1+1=?' not in target
        last = messages[-1]
        reasoning = last.get('reasoning') or last.get('reasoning_content')
        if isinstance(reasoning, str) and reasoning:
            assert (reasoning in target) == (enabled is not False)
        assert ('R1' in target) == (enabled is not False and keep is True)


@pytest.mark.parametrize('effort', ['invalid', 'no_think'])
def test_hy4_rejects_invalid_or_conflicting_effort(processor, effort):
    template = build_template(TemplateConfig(enable_thinking=True), processor)
    row = {'messages': [dict(role='user', content='Hi')], 'chat_template_kwargs': {'reasoning_effort': effort}}
    with pytest.raises(ValueError, match='reasoning_effort'):
        template.encode(row, intent=INFER)
