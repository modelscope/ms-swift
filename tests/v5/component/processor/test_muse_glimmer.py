# Copyright (c) ModelScope Contributors. All rights reserved.
"""Glimmer 1.5 uses the checkpoint's recipient and reasoning protocol. No model weights needed."""
import json
import numpy as np
import pytest
import torch
from copy import deepcopy
from PIL import Image
from twinkle.template.contract import INFER, TRAIN

from swift.dev.builder import build_template, build_template_spec
from swift.dev.builder.template import build_processor_from_ref
from swift.dev.config import ModelConfig, TemplateConfig
from swift.dev.dataset.format_converter.openai import OpenAIConverter
from swift.dev.model.loader.base import match_model_type, match_model_types_by_architectures
from swift.dev.template.spec import ModelInfo, ModelRef

V1 = 'meta-models/Muse-Glimmer-30B'
V15 = 'meta-models/Muse-Glimmer-1.5-30B'
QUESTION = {'role': 'user', 'content': 'Hello!'}
ANSWER = {'role': 'assistant', 'content': 'Hi!', 'reasoning_content': 'A greeting.'}


def test_glimmer_registration():
    assert match_model_type(V1) == 'muse_glimmer'
    assert match_model_type(V15) == 'muse_glimmer_1_5'
    assert match_model_types_by_architectures(['MuseGlimmerForConditionalGeneration']) == ['muse_glimmer']
    assert match_model_type('local/Muse-Glimmer-1.5-30B') == 'muse_glimmer_1_5'
    for config in (ModelConfig(model=V15), ModelConfig(model='local/renamed', model_type='muse_glimmer_1_5')):
        spec = build_template_spec(TemplateConfig(), config)
        assert spec.template_type == 'muse_glimmer_1_5'
        assert spec.model_info.is_multimodal


def _processor(model_id):
    pytest.importorskip('transformers', minversion='5.15')
    info = ModelInfo('bfloat16', 'causal_lm', None, None, True)
    return build_processor_from_ref(ModelRef(model_id), info)


@pytest.fixture(scope='module')
def processor():
    return _processor(V15)


def _ids(processor, messages, generate=False, **kwargs):
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=generate, **kwargs)
    return processor.tokenizer.encode(text, add_special_tokens=False)


def test_glimmer_legacy_prompt():
    processor = _processor(V1)
    template = build_template(TemplateConfig(), processor)
    assert template.template_meta.template_type == 'muse_glimmer'
    assert template.encode({'messages': [QUESTION]}, intent=INFER)['input_ids'] == _ids(processor, [QUESTION], True)


@pytest.mark.parametrize('backend', ['swift', 'jinja'])
@pytest.mark.parametrize('effort', ['low', 'medium', 'high', 'xhigh'])
def test_glimmer15_reasoning_and_labels(processor, backend, effort):
    template = build_template(TemplateConfig(template_backend=backend), processor)
    options = {'current_date': '', 'reasoning_effort': effort}
    messages = [{'role': 'system', 'content': 'Be concise.'}, QUESTION, ANSWER]
    prompt = _ids(processor, messages[:-1], True, **options)
    full = _ids(processor, messages, **options)
    sample = OpenAIConverter().convert({'messages': deepcopy(messages)})
    sample['chat_template_kwargs'] = options
    row = template.encode(sample, intent=TRAIN)
    assert row['input_ids'] == full
    # V5 labels are shifted once. Train the recipient, reasoning, answer and end-of-turn.
    assert row['labels'] == [-100] * (len(prompt) - 1) + full[len(prompt):] + [-100]
    request = template.encode({'messages': messages[:-1], 'chat_template_kwargs': options}, intent=INFER)
    assert request['input_ids'] == prompt


@pytest.mark.parametrize('messages', [
    [QUESTION],
    [QUESTION, {
        'role': 'user',
        'content': 'Literal <|eot|> and <image>'
    }],
    [QUESTION, ANSWER, {
        'role': 'user',
        'content': 'Again?'
    }],
    [QUESTION, {
        'role': 'assistant',
        'recipient': 'commentary',
        'content': 'Looking.'
    }, ANSWER, QUESTION],
])
def test_glimmer15_prompt(processor, messages):
    template = build_template(TemplateConfig(), processor)
    assert template.encode({'messages': messages}, intent=INFER)['input_ids'] == _ids(processor, messages, True)


@pytest.mark.parametrize('strategy', ['default', 'last_round'])
def test_glimmer15_multiturn_mask(processor, strategy):
    first = dict(ANSWER, loss=0) if strategy == 'default' else ANSWER
    messages = [QUESTION, first, QUESTION, {'role': 'assistant', 'content': 'Again.'}]
    template = build_template(TemplateConfig(loss_scale=strategy), processor)
    row = template.encode({'messages': messages}, intent=TRAIN)
    prompt = _ids(processor, messages[:-1], True)
    full = _ids(processor, messages)
    assert row['input_ids'] == full
    assert row['labels'] == [-100] * (len(prompt) - 1) + full[len(prompt):] + [-100]


@pytest.mark.parametrize('masked', [False, True])
def test_glimmer15_all_mask(processor, masked):
    template = build_template(TemplateConfig(loss_scale='all'), processor)
    messages = [QUESTION, dict(ANSWER, loss=0) if masked else ANSWER]
    row = template.encode({'messages': messages}, intent=TRAIN)
    prompt = _ids(processor, [QUESTION], True)
    full = _ids(processor, messages)
    assert row['input_ids'] == full
    expected = prompt[1:] + [-100] * (len(full) - len(prompt)) if masked else full[1:]
    assert row['labels'] == expected + [-100]


@pytest.mark.parametrize('as_string', [False, True])
def test_glimmer15_tool_followup(processor, as_string):
    template = build_template(TemplateConfig(), processor)
    tools = [{'type': 'function', 'function': {'name': 'lookup', 'parameters': {'type': 'object'}}}]
    function = {'name': 'lookup', 'arguments': {'id': 5}}
    call = {'type': 'function', 'id': 'call_1', 'function': function}
    messages = [
        QUESTION,
        {
            'role': 'assistant',
            'content': '',
            'tool_calls': [call]
        },
        {
            'role': 'tool',
            'content': 'Found',
            'tool_call_id': 'call_1'
        },
        QUESTION,
    ]
    expected = _ids(processor, messages, True, tools=tools)
    sample = deepcopy(messages)
    if as_string:
        sample[1]['tool_calls'][0]['function']['arguments'] = json.dumps(function['arguments'])
    assert template.encode({'messages': sample, 'tools': tools}, intent=INFER)['input_ids'] == expected
    converted = OpenAIConverter().convert({'messages': sample, 'tools': tools})
    assert template.encode(converted, intent=INFER)['input_ids'] == expected
    # A tool result belongs to the prompt, even between two supervised responses.
    train_messages = messages[:-1] + [ANSWER]
    row = template.encode({'messages': train_messages, 'tools': tools}, intent=TRAIN)
    full = _ids(processor, train_messages, tools=tools)
    call_start = len(_ids(processor, messages[:1], True, tools=tools))
    call_end = len(_ids(processor, messages[:2], tools=tools))
    final_start = len(_ids(processor, messages[:3], True, tools=tools))
    assert row['input_ids'] == full
    assert [t for t in row['labels'] if t != -100] == full[call_start:call_end] + full[final_start:]


def test_glimmer15_no_prompt_supervision_on_range_failure(processor, monkeypatch):
    template = build_template(TemplateConfig(), processor)
    monkeypatch.setattr('twinkle.template.utils.jinja_assistant_ranges', lambda *args, **kwargs: None)
    with pytest.raises(ValueError, match='assistant spans'):
        template.encode({'messages': [QUESTION, ANSWER]}, intent=TRAIN)


@pytest.mark.parametrize('kind', ['image', 'video'])
def test_glimmer15_media(processor, kind):
    template = build_template(TemplateConfig(), processor)
    media = Image.new('RGB', (112, 112), 'red') if kind == 'image' else np.zeros((8, 112, 112, 3), dtype=np.uint8)
    kwargs = {kind + 's': [media]}
    parts = [{'type': kind}, {'type': 'text', 'text': 'Describe.'}]
    messages = [{'role': 'user', 'content': parts}, ANSWER]
    text = processor.apply_chat_template(messages, tokenize=False)
    expected = processor(text=[text], return_tensors='pt', add_special_tokens=False, **kwargs)
    messages[0] = {'role': 'user', 'content': f'<{kind}>Describe.'}
    row = template.encode({'messages': messages, **kwargs}, intent=TRAIN)
    assert row['input_ids'] == expected['input_ids'][0].tolist()
    key = 'pixel_values' if kind == 'image' else 'pixel_values_videos'
    torch.testing.assert_close(row[key], expected[key])
    assert 'video_metadata' not in row
    trained = processor.tokenizer.decode([token for token in row['labels'] if token != -100])
    assert trained.startswith(' to=self<|message|>')
