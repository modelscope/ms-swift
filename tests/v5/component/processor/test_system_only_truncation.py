# Copyright (c) ModelScope Contributors. All rights reserved.
"""A system-only prefix (zero turns at the encoder after StdTemplateInputs lifts the system) must
render under truncation span recovery: left truncation keeps the tail max_length tokens, and the
zero-turn render matches the official jinja token-for-token."""
import pytest


def _templates():
    from swift.dev.builder import build_template
    from swift.dev.config import TemplateConfig
    from swift.model import get_model_processor
    from tests.v5.tiny import TinyModel

    tok_dir = TinyModel.tokenizer_dir()
    _, proc = get_model_processor(tok_dir, model_type='qwen2', load_model=False)
    # Default template_backend is 'swift'.
    truncated = build_template(TemplateConfig(template='qwen2_5', max_length=48, truncation_strategy='left'), proc)
    full = build_template(TemplateConfig(template='qwen2_5', max_length=None), proc)
    return truncated, full, proc


def _row():
    system = ('You are a meticulous assistant. ' * 12).strip()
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
        ]
    }, system


def test_system_only_prefix_survives_left_truncation():
    from swift.dev.template import TRAIN

    truncated, full, proc = _templates()
    row, system = _row()
    full_ids = list(full.encode(row, intent=TRAIN)['input_ids'])
    assert len(full_ids) > 48, 'fixture must exceed max_length so truncation actually slices'

    enc = truncated.encode(row, intent=TRAIN)
    ids = list(enc['input_ids'])
    assert len(ids) <= 48
    assert ids == full_ids[-48:], 'left truncation must keep the tail of the untruncated render'
    labels = list(enc['labels'])
    supervised = [i for i, v in enumerate(labels) if v != -100]
    assert supervised, 'truncation must keep some supervised (assistant) positions'
    for i in supervised[:-1]:
        assert labels[i] == ids[i + 1], f'label shift broken at {i}'

    # The projected trajectory keeps a system turn whose content is a prefix of the original.
    messages = enc.get('messages')
    if messages:
        systems = [m for m in messages if m.get('role') == 'system']
        # Span recovery decodes a token slice: it may start on a leading-space token and end on
        # the template newline -- strip both edges before the prefix comparison (content contract).
        assert systems and system.startswith(systems[0]['content'].strip()), \
            f'span recovery lost the system prefix: {systems}'


def test_zero_turn_system_render_matches_official_jinja():
    from swift.dev.template import INFER

    truncated, full, proc = _templates()
    _, system = _row()
    # A system-only conversation: StdTemplateInputs lifts it, messages == [] at the encoder.
    enc = full.encode({
        'messages': [{
            'role': 'system',
            'content': system
        }],
        'add_generation_prompt': False
    },
                      intent=INFER)
    tok = getattr(proc, 'tokenizer', None) or proc
    ref = tok.apply_chat_template([{
        'role': 'system',
        'content': system
    }],
                                  add_generation_prompt=False,
                                  tokenize=True,
                                  return_dict=False)
    assert list(enc['input_ids']) == list(ref), 'zero-turn system render diverges from official jinja'


def test_reverse_old_zero_turn_assert_crashes(monkeypatch):
    """Reverse control: a ``len(messages) > 0`` guard at the encoder boundary must crash on the
    truncation span-recovery prefix."""
    from swift.dev.template import TRAIN
    from swift.dev.template.base import Template

    truncated, full, proc = _templates()
    row, _ = _row()
    original = Template._swift_encode

    def _old_guard(self, inputs):
        assert len(inputs.messages) > 0, f'inputs.messages: {inputs.messages}'
        return original(self, inputs)

    monkeypatch.setattr(Template, '_swift_encode', _old_guard)
    with pytest.raises(AssertionError, match='inputs.messages'):
        truncated.encode(row, intent=TRAIN)


# The system-only span-recovery prefix reaches Template._get_system with tools set, which passes
# user_message=None to the agent template's _format_tools (llama3/llama4 must accept it).

LLAMA_MODEL = 'LLM-Research/Meta-Llama-3-8B-Instruct'


def _llama_templates():
    from swift.dev.builder import build_template
    from swift.dev.config import TemplateConfig
    from swift.model import get_model_processor
    from tests.v5.tiny import TinyModel

    _, proc = get_model_processor(TinyModel.tokenizer_dir(LLAMA_MODEL), load_model=False)
    truncated = build_template(TemplateConfig(template='llama3', max_length=64, truncation_strategy='left'), proc)
    full = build_template(TemplateConfig(template='llama3', max_length=None), proc)
    return truncated, full


def _llama_row():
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
    }, system, tools


def test_llama_system_only_prefix_survives_left_truncation_with_tools():
    from swift.dev.template import TRAIN

    truncated, full = _llama_templates()
    row, _, _ = _llama_row()
    full_ids = list(full.encode(row, intent=TRAIN)['input_ids'])
    assert len(full_ids) > 64, 'fixture must exceed max_length so truncation actually slices'

    # The span-recovery re-encode of the system-only head passes user_message=None to
    # Llama3AgentTemplate._format_tools, which must accept it.
    enc = truncated.encode(row, intent=TRAIN)
    ids = list(enc['input_ids'])
    assert len(ids) <= 64
    assert ids == full_ids[-64:], 'left truncation must keep the tail of the untruncated render'
    labels = list(enc['labels'])
    supervised = [i for i, v in enumerate(labels) if v != -100]
    assert supervised, 'truncation must keep some supervised (assistant) positions'
    for i in supervised[:-1]:
        assert labels[i] == ids[i + 1], f'label shift broken at {i}'


@pytest.mark.parametrize('agent_name', ['llama3', 'llama4'])
def test_llama_format_tools_none_returns_system_line(agent_name):
    from swift.dev.template.agent import agent_template_map

    _, _, tools = _llama_row()
    agent = agent_template_map[agent_name]()
    assert agent._format_tools(tools, 'SYS', None) == 'Environment: ipython\nSYS'
    assert agent._format_tools(tools, None, None) == 'Environment: ipython\n'
    # The normal path is unchanged: the tool descriptions fold into the user turn.
    message = {'role': 'user', 'content': 'What is 2+2?'}
    assert agent._format_tools(tools, 'SYS', message) == 'Environment: ipython\nSYS'
    assert message['content'].endswith('What is 2+2?')
    assert 'get_weather' in message['content']


def test_reverse_old_llama_none_assert_crashes(monkeypatch):
    """Reverse control: an ``assert user_message is not None`` guard in llama _format_tools must
    crash on the tool-bearing span-recovery prefix."""
    from swift.dev.template import TRAIN
    from swift.dev.template.agent.llama import Llama3AgentTemplate

    truncated, full = _llama_templates()
    row, _, _ = _llama_row()
    original = Llama3AgentTemplate._format_tools

    def _old_guard(self, tools, system=None, user_message=None):
        assert user_message is not None
        return original(self, tools, system, user_message)

    monkeypatch.setattr(Llama3AgentTemplate, '_format_tools', _old_guard)
    with pytest.raises(AssertionError):
        truncated.encode(row, intent=TRAIN)
