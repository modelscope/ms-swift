# Copyright (c) ModelScope Contributors. All rights reserved.
"""Tools-split left truncation across qwen2_5/llama3/llama4: truncation keeps exactly the tail
max_length tokens of the full render, and the system-only split prefix (inputs.messages == []) must
render without indexing messages[0]."""
import os
import pytest
import time

FAMILIES = {
    'qwen2_5': ('Qwen/Qwen2.5-0.5B-Instruct', 'qwen2'),
    'llama3': ('LLM-Research/Meta-Llama-3-8B-Instruct', None),
    'llama4': ('LLM-Research/Llama-4-Scout-17B-16E', 'llama4'),
}
MAXLEN = 64


def _templates(family):
    from swift.dev.builder import build_template
    from swift.dev.config import TemplateConfig
    from swift.model import get_model_processor
    from tests.v5.tiny import TinyModel

    model_id, model_type = FAMILIES[family]
    _, proc = get_model_processor(TinyModel.tokenizer_dir(model_id), model_type=model_type, load_model=False)
    truncated = build_template(TemplateConfig(template=family, max_length=MAXLEN, truncation_strategy='left'), proc)
    full = build_template(TemplateConfig(template=family, max_length=None), proc)
    return truncated, full


def _row():
    system = ('You are a meticulous assistant. ' * 12).strip()
    tools = [{
        'type': 'function',
        'function': {
            'name': 'get_weather',
            'description': 'Get the current weather for a city',
            'parameters': {
                'type': 'object',
                'properties': {
                    'city': {
                        'type': 'string',
                        'description': 'city name'
                    }
                },
                'required': ['city'],
            },
        },
    }]
    return {
        'messages': [
            {
                'role': 'system',
                'content': system
            },
            {
                'role': 'user',
                'content': 'What is 2+2?'
            },
            {
                'role': 'assistant',
                'content': 'It is 4.'
            },
        ],
        'tools':
        tools,
    }


@pytest.mark.parametrize('family', sorted(FAMILIES))
def test_tools_split_left_truncation_keeps_the_tail(family):
    from swift.dev.template import TRAIN

    truncated, full = _templates(family)
    row = _row()
    full_ids = list(full.encode(row, intent=TRAIN)['input_ids'])
    assert len(full_ids) > MAXLEN, 'fixture must exceed max_length so truncation actually slices'
    # The span-recovery re-encode of the system-only head has inputs.messages == []; _get_system
    # must not index messages[0] there.
    enc = truncated.encode(row, intent=TRAIN)
    ids = list(enc['input_ids'])
    assert len(ids) <= MAXLEN
    assert ids == full_ids[-MAXLEN:], f'{family}: left truncation must keep the tail of the full render'
    labels = list(enc['labels'])
    supervised = [i for i, v in enumerate(labels) if v != -100]
    assert supervised, f'{family}: truncation must keep some supervised positions'
    for i in supervised[:-1]:
        assert labels[i] == ids[i + 1], f'{family}: label shift broken at {i}'


@pytest.mark.parametrize('family', sorted(FAMILIES))
def test_reverse_old_first_message_index_crashes(family, monkeypatch, capsys):
    """Reverse control: re-imposing ``inputs.messages[0]`` indexing in _get_system must raise IndexError.

    The marker is emitted from inside the patched function and is runtime-only (pid + time_ns).
    """
    from swift.dev.template import TRAIN
    from swift.dev.template.base import Template

    truncated, _ = _templates(family)
    row = _row()
    original = Template._get_system

    def _old_index(self, inputs):
        if inputs.tools:
            print(f'F13A2_REV_MARKER pid={os.getpid()} ns={time.time_ns()}', flush=True)
            system = inputs.system if inputs.system is not None else self.template_meta.default_system
            first_message = inputs.messages[0]  # old indexing: IndexError on the system-only prefix
            return self.agent_template._format_tools(inputs.tools, system, first_message)
        return original(self, inputs)

    monkeypatch.setattr(Template, '_get_system', _old_index)
    with pytest.raises(IndexError):
        truncated.encode(row, intent=TRAIN)
    captured = capsys.readouterr()
    assert 'F13A2_REV_MARKER' in captured.out  # the patched function really ran
    # monkeypatch restores here; the green path must work again on the SAME template object.
    monkeypatch.undo()
    enc = truncated.encode(row, intent=TRAIN)
    assert len(enc['input_ids']) <= MAXLEN
