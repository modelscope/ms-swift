# Copyright (c) ModelScope Contributors. All rights reserved.
import copy
import json
import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast
from types import SimpleNamespace

from swift.dev.builder.template import build_template
from swift.dev.config import TemplateConfig
from swift.dev.template import TRAIN, KTOSample, PreferenceSample
from swift.dev.template.agent import agent_template_map
from swift.dev.template.register import get_template as _get_template
from tests.v5.component.processor.test_chat_template_parity import REPRESENTATIVES, _render_official
from tests.v5.tiny import TinyModel


def get_template(processor, template_type, agent_template=None, **kwargs):
    return _get_template(
        processor,
        template_type=template_type,
        agent_template=agent_template,
        media_types=frozenset(),
        **kwargs,
    )


def _make_tokenizer(glm=False, merges=()):
    vocab = {char: i for i, char in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    for left, right in merges:
        vocab[left + right] = len(vocab)
    backend = Tokenizer(models.BPE(vocab=vocab, merges=list(merges)))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    special_tokens = ['<|im_start|>', '<think>', '</think>']
    if glm:
        special_tokens += ['[gMASK]', '<sop>', '<|system|>', '<|user|>', '<|assistant|>', '<|observation|>']
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token='<|endoftext|>' if glm else '<|im_end|>',
        pad_token='<|endoftext|>',
        additional_special_tokens=special_tokens,
    )
    tokenizer.model_info = SimpleNamespace(
        config=SimpleNamespace(), task_type='causal_lm', max_model_len=8192, model_dir='', model_type=None)
    tokenizer.model_meta = SimpleNamespace(is_multimodal=False, model_type=None)
    return tokenizer


def _supervised(tokenizer, encoded):
    return tokenizer.decode([token for token in encoded['labels'] if token != -100])


def _shipped(template_type):
    """The checkpoint's own processor: the jinja it ships is the oracle for the ids below."""
    from swift.model import get_model_processor

    model_id = REPRESENTATIVES.get(template_type)
    if model_id is None:
        pytest.skip(f'{template_type}: no tokenizer representative')
    _, processor = get_model_processor(TinyModel.tokenizer_dir(model_id), load_model=False)
    return processor


def _dev_encode(processor, template_type, messages, **config):
    config.setdefault('is_binary_loss_scale', False)
    dev = build_template(TemplateConfig(template=template_type, max_length=4096, **config), processor)
    return dev.encode({'messages': copy.deepcopy(messages)}, intent=TRAIN)


def _official_ids(processor, messages):
    ids, _ = _render_official(processor, messages, False, prefer_parts=False)
    return list(ids)


def _assert_labels_predict_the_next_token(encoded):
    ids, labels = list(encoded['input_ids']), list(encoded['labels'])
    assert len(ids) == len(labels) == len(encoded['loss_scale'])
    assert labels[-1] == -100
    for index, label in enumerate(labels[:-1]):
        if label >= 0:
            assert label == ids[index + 1]
    assert any(label >= 0 for label in labels), 'no supervised position'


def _qwen_data(n_tools=1, n_users=1):
    call = '<think>\nplan\n</think>\n\n<tool_call>\n<function=weather>\n</function>\n</tool_call>'
    answer = '<think>\nreply\n</think>\n\nfinal_answer'
    messages = [{'role': 'user', 'content': 'question'}, {'role': 'assistant', 'content': call}]
    messages += [{'role': 'tool', 'content': f'result_{i}'} for i in range(n_tools)]
    messages += [{'role': 'user', 'content': f'followup_{i}'} for i in range(n_users)]
    messages.append({'role': 'assistant', 'content': answer})
    return {'messages': messages}


@pytest.mark.parametrize('strategy', ['default', 'last_round'])
@pytest.mark.parametrize('n_tools,n_users', [(1, 0), (2, 0), (1, 1), (2, 1), (1, 2), (2, 2)])
def test_qwen_followup_boundaries_and_labels(strategy, n_tools, n_users):
    tokenizer = _make_tokenizer()
    template = get_template(
        tokenizer,
        template_type='qwen3_5',
        loss_scale=strategy,
        preserve_thinking=True,
        add_non_thinking_prefix=False,
    )
    template.set_mode('train')
    data = _qwen_data(n_tools, n_users)
    original = copy.deepcopy(data)
    encoded = template.encode(data)
    call = data['messages'][1]['content']
    answer = data['messages'][-1]['content']
    observations = '\n'.join(f'<tool_response>\nresult_{i}\n</tool_response>' for i in range(n_tools))
    turns = [('user', 'question'), ('assistant', call), ('user', observations)]
    turns += [('user', f'followup_{i}') for i in range(n_users)]
    turns.append(('assistant', answer))
    text = '\n'.join(f'<|im_start|>{role}\n{content}<|im_end|>' for role, content in turns) + '\n'
    assert tokenizer.decode(encoded['input_ids']) == text
    assert data == original

    assert len(encoded['labels']) == len(encoded['input_ids'])
    supervised = _supervised(tokenizer, encoded)
    assert answer in supervised
    assert (call in supervised) == (strategy == 'default')
    assert 'result_' not in supervised and 'followup_' not in supervised


def test_qwen_literal_placeholders_and_structured_calls():
    tokenizer = _make_tokenizer()
    template = get_template(tokenizer, template_type='qwen3_5', is_binary_loss_scale=False)
    template.set_mode('train')
    data = _qwen_data()
    data['messages'][-2]['content'] = '{{QUERY}} {{RESPONSE}} {{ROUND0}}'
    data['messages'][-1]['loss_scale'] = 0.4
    encoded = template.encode(data)
    text = tokenizer.decode(encoded['input_ids'])
    assert '<|im_start|>user\n{{QUERY}} {{RESPONSE}} {{ROUND0}}<|im_end|>' in text
    tokens = tokenizer.encode(data['messages'][-1]['content'], add_special_tokens=False)
    assert encoded['loss_scale'].count(0.4) == len(tokens)
    assert all(weight == 0 for label, weight in zip(encoded['labels'], encoded['loss_scale']) if label == -100)

    structured = _qwen_data()
    call = {'name': 'weather', 'arguments': {'city': 'Beijing'}}
    structured['messages'][1] = {
        'role': 'assistant',
        'content': '',
        'tool_calls': [{
            'id': 'call_1',
            'type': 'function',
            'function': call
        }],
    }
    structured['messages'][2]['tool_call_id'] = 'call_1'
    native = copy.deepcopy(structured)
    native['messages'][1] = {'role': 'tool_call', 'content': call}
    native['messages'][2]['role'] = 'tool_response'
    # preserve_trajectory keeps source messages verbatim, so both tool-call forms preserve their own
    # messages but must encode identically; compare every field except messages (position_ids is a tensor).
    import torch
    enc_structured = template.encode(structured)
    enc_native = template.encode(native)
    assert set(enc_structured) == set(enc_native)
    for key in enc_structured:
        if key == 'messages':
            continue
        va, vb = enc_structured[key], enc_native[key]
        if isinstance(va, torch.Tensor):
            assert isinstance(vb, torch.Tensor) and torch.equal(va, vb), key
        else:
            assert va == vb, key


def test_placeholder_literals_in_a_user_turn_survive_verbatim():
    """User text is payload: slot substitution must never rewrite literals inside it (substituting one
    slot at a time would rescan injected content and corrupt a literal '{{RESPONSE}}')."""
    tokenizer = _make_tokenizer()
    template = get_template(tokenizer, template_type='qwen3_5')
    template.set_mode('train')
    literal = '{{QUERY}} {{RESPONSE}} {{SYSTEM}} {{ROUND0}} {{ROUND1}}'
    data = {'messages': [{'role': 'user', 'content': literal}, {'role': 'assistant', 'content': 'answer'}]}
    text = tokenizer.decode(template.encode(data)['input_ids'])
    assert '<|im_start|>user\n' + literal + '<|im_end|>' in text


def test_qwen_inference_after_user_followup():
    tokenizer = _make_tokenizer()
    template = get_template(tokenizer, template_type='qwen3_5', enable_thinking=True)
    template.set_mode('transformers')
    data = _qwen_data(n_tools=2, n_users=2)
    data['messages'].pop()
    encoded = template.encode(data)
    text = tokenizer.decode(encoded['input_ids'])
    assert text.endswith('followup_1<|im_end|>\n<|im_start|>assistant\n<think>\n')
    assert text.count('<|im_start|>assistant\n') == 2
    assert 'labels' not in encoded


def test_hermes_followup_byte_match():
    tokenizer = _make_tokenizer()
    template = get_template(tokenizer, template_type='qwen2_5', agent_template='hermes')
    template.set_mode('train')
    call = '<tool_call>\n{"name": "weather", "arguments": {}}\n</tool_call>'
    data = {
        'messages': [
            {
                'role': 'system',
                'content': ''
            },
            {
                'role': 'user',
                'content': 'question'
            },
            {
                'role': 'assistant',
                'content': call
            },
            {
                'role': 'tool',
                'content': 'result_0'
            },
            {
                'role': 'user',
                'content': 'followup_0'
            },
            {
                'role': 'assistant',
                'content': 'final_answer'
            },
        ]
    }
    encoded = template.encode(data)
    turns = [
        ('user', 'question'),
        ('assistant', call),
        ('user', '<tool_response>\nresult_0\n</tool_response>'),
        ('user', 'followup_0'),
        ('assistant', 'final_answer'),
    ]
    expected = ''.join(f'<|im_start|>{role}\n{content}<|im_end|>\n' for role, content in turns)
    assert tokenizer.decode(encoded['input_ids']) == expected
    assert _supervised(tokenizer, encoded) == call + '<|im_end|>\nfinal_answer<|im_end|>\n'


GLM_TOOL_CALL = {
    'id': 'call_1',
    'type': 'function',
    'function': {
        'name': 'get_weather',
        'arguments': {
            'city': 'BJ'
        }
    },
}


def _glm_data(users=2):
    """Structured tool calls: the shape both the shipped jinja and dev render as one tool turn."""
    messages = [
        {
            'role': 'user',
            'content': 'question'
        },
        {
            'role': 'assistant',
            'content': '',
            'tool_calls': [copy.deepcopy(GLM_TOOL_CALL)]
        },
        {
            'role': 'tool',
            'content': 'result_0',
            'tool_call_id': 'call_1'
        },
    ]
    messages += [{'role': 'user', 'content': f'followup_{i}'} for i in range(users)]
    messages.append({'role': 'assistant', 'content': 'final_answer'})
    return messages


@pytest.mark.parametrize('users', [1, 2])
@pytest.mark.parametrize('strategy', ['default', 'last_round'])
@pytest.mark.parametrize('kind', ['glm4_7', 'glm5_1'])
def test_glm_tool_followup_matches_the_shipped_jinja(kind, strategy, users):
    """The ids after a tool turn and its follow-ups come from the jinja the checkpoint ships."""
    processor = _shipped(kind)
    messages = _glm_data(users)
    encoded = _dev_encode(processor, kind, messages, loss_scale=strategy)
    assert list(encoded['input_ids']) == _official_ids(processor, messages)
    _assert_labels_predict_the_next_token(encoded)
    supervised = _supervised(getattr(processor, 'tokenizer', processor), encoded)
    assert 'final_answer' in supervised
    assert 'followup_' not in supervised and 'result_0' not in supervised
    assert ('get_weather' in supervised) == (strategy == 'default')


@pytest.mark.parametrize('users', [0, 2])
def test_glm4_5_tool_followup_keeps_one_turn_opener(users):
    """GLM-4.5 ships no chat template, so this pins its documented layout: one assistant opener per
    turn (never doubled) and one observation marker before the tool response."""
    processor = _shipped('glm4_5')
    tokenizer = getattr(processor, 'tokenizer', processor)
    encoded = _dev_encode(processor, 'glm4_5', _glm_data(users))
    text = tokenizer.decode(list(encoded['input_ids']))
    assert text.count('<|assistant|>') == 2
    assert '<|assistant|><|assistant|>' not in text
    assert text.count('<|observation|>') == 1
    assert text.index('<|observation|>') < text.index('<tool_response>')
    for expected in ('result_0', 'final_answer'):
        assert text.count(expected) == 1
    for index in range(users):
        assert text.count(f'followup_{index}') == 1
    _assert_labels_predict_the_next_token(encoded)


def _hunyuan_data(count=2, users=2, style='serialized'):
    calls = [{'name': f'lookup{i}', 'arguments': {'city': '北京'}} for i in range(count)]
    call = '<tool_calls>' + '\n'.join('<tool_call>' + c['name'] + '\n```json\n{"city": "北京"}\n```</tool_call>'
                                      for c in calls) + '</tool_calls>'
    if style == 'serialized':
        assistants = [{'role': 'assistant', 'content': call}]
    elif style == 'openai':
        assistants = [{
            'role':
            'assistant',
            'content':
            '',
            'tool_calls': [{
                'id': f'call{i}',
                'type': 'function',
                'function': c
            } for i, c in enumerate(calls)],
        }]
    else:
        assistants = [{'role': 'tool_call', 'content': c} for c in calls]
    messages = [{'role': 'user', 'content': 'question'}] + assistants
    messages += [{'role': 'tool', 'content': f'result{i}', 'tool_call_id': f'call{i}'} for i in range(count)]
    messages += [{'role': 'user', 'content': f'followup{i}'} for i in range(users)]
    messages.append({'role': 'assistant', 'content': 'answer'})
    return {'messages': messages}, call


@pytest.mark.parametrize('users', [1, 2])
@pytest.mark.parametrize('strategy', ['default', 'last_round'])
@pytest.mark.parametrize('style', ['serialized', 'openai'])
def test_hunyuan_tool_followup_matches_the_shipped_jinja(style, strategy, users):
    """Every user follow-up closes its own turn: the shipped jinja writes the assistant opener
    after each user message, not once before the response."""
    processor = _shipped('hunyuan')
    data, _ = _hunyuan_data(users=users, style=style)
    encoded = _dev_encode(processor, 'hunyuan', data['messages'], loss_scale=strategy)
    assert list(encoded['input_ids']) == _official_ids(processor, data['messages'])
    _assert_labels_predict_the_next_token(encoded)
    supervised = _supervised(getattr(processor, 'tokenizer', processor), encoded)
    assert 'answer' in supervised
    assert 'followup' not in supervised and 'result' not in supervised
    assert ('lookup' in supervised) == (strategy == 'default')


@pytest.mark.parametrize('strategy', ['default', 'last_round'])
def test_hunyuan_native_tool_call_messages_render_like_the_serialized_form(strategy):
    """dev-only shorthand: the shipped jinja ignores role `tool_call`, so only dev normalizes it."""
    processor = _shipped('hunyuan')
    native, _ = _hunyuan_data(style='native')
    serialized, _ = _hunyuan_data(style='serialized')
    native_ids = list(_dev_encode(processor, 'hunyuan', native['messages'], loss_scale=strategy)['input_ids'])
    serialized_ids = list(_dev_encode(processor, 'hunyuan', serialized['messages'], loss_scale=strategy)['input_ids'])
    assert native_ids == serialized_ids


@pytest.mark.parametrize('strategy', ['default', 'last_round'])
def test_deepseek_followup_boundaries(strategy):
    tokenizer = _make_tokenizer()
    template = get_template(tokenizer, template_type='deepseek_v3_1', loss_scale=strategy, enable_thinking=False)
    template.set_mode('train')
    call = ('<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>weather<｜tool▁sep｜>{}'
            '<｜tool▁call▁end｜><｜tool▁calls▁end｜>')
    messages = [{'role': 'user', 'content': 'question'}, {'role': 'assistant', 'content': call}]
    messages += [{'role': 'tool', 'content': f'result_{i}'} for i in range(2)]
    messages += [{'role': 'user', 'content': f'followup_{i}'} for i in range(2)]
    messages.append({'role': 'assistant', 'content': 'answer'})
    encoded = template.encode({'messages': messages})
    results = ''.join(f'<｜tool▁output▁begin｜>result_{i}<｜tool▁output▁end｜>' for i in range(2))
    expected = ('<｜begin▁of▁sentence｜><｜User｜>question<｜Assistant｜></think>' + call + '<｜end▁of▁sentence｜>' + results
                + '<｜User｜>followup_0<｜User｜>followup_1<｜Assistant｜>' + '</think>answer<｜end▁of▁sentence｜>')
    assert tokenizer.decode(encoded['input_ids']) == expected
    supervised = _supervised(tokenizer, encoded)
    assert 'answer' in supervised and 'result_' not in supervised and 'followup_' not in supervised
    assert (call in supervised) == (strategy == 'default')


@pytest.mark.parametrize('strategy', ['default', 'last_round'])
def test_youtu_followup_boundaries(strategy):
    tokenizer = _make_tokenizer()
    tokenizer.add_special_tokens({'bos_token': '<|begin_of_text|>'})
    template = get_template(
        tokenizer,
        template_type='youtu_llm',
        loss_scale=strategy,
        preserve_thinking=True,
        add_non_thinking_prefix=False,
    )
    template.set_mode('train')
    call = '<tool_call>{"name":"lookup","arguments":{}}</tool_call>'
    messages = [{'role': 'user', 'content': 'question'}, {'role': 'assistant', 'content': call}]
    messages += [{'role': 'tool', 'content': f'result{i}'} for i in range(2)]
    messages += [{'role': 'user', 'content': f'followup{i}'} for i in range(2)]
    messages.append({'role': 'assistant', 'content': 'answer'})
    encoded = template.encode({'messages': messages})
    expected = '<|begin_of_text|><|User|>question<|Assistant|>' + call + '<|end_of_text|>'
    expected += '<|User|><tool_response>result0</tool_response>\n<tool_response>result1</tool_response>'
    expected += '<|User|>followup0<|User|>followup1<|Assistant|>answer<|end_of_text|>'
    assert tokenizer.decode(encoded['input_ids']) == expected
    supervised = _supervised(tokenizer, encoded)
    assert 'answer' in supervised and 'followup' not in supervised
    assert (call in supervised) == (strategy == 'default')


@pytest.mark.parametrize('agent', ['react_en', 'react_zh', 'react_grpo'])
def test_react_followup_keeps_single_observation(agent):
    tokenizer = _make_tokenizer()
    template = get_template(tokenizer, template_type='qwen2_5', agent_template=agent)
    template.set_mode('train')
    keyword = agent_template_map[agent].keyword
    action = f'{keyword.action} lookup\n{keyword.action_input} {{"q": "x"}}'
    data = {
        'messages': [
            {
                'role': 'user',
                'content': 'question'
            },
            {
                'role': 'assistant',
                'content': action
            },
            {
                'role': 'tool',
                'content': 'observation_text'
            },
            {
                'role': 'user',
                'content': 'followup_text'
            },
            {
                'role': 'assistant',
                'content': 'final_answer'
            },
        ]
    }
    encoded = template.encode(data)
    text = tokenizer.decode(encoded['input_ids'])
    assert text.count(keyword.observation) == 1
    supervised = _supervised(tokenizer, encoded)
    assert 'final_answer' in supervised
    assert 'observation_text' not in supervised and 'followup_text' not in supervised


NATIVE_FAMILIES = [
    ('minicpm5', 'minicpm5'),
    ('minimax_m2', 'minimax_m2'),
    ('minimax_m3', 'minimax'),
    ('seed_oss', 'seed_oss'),
]


def _native_call(template):
    call = template.agent_template._format_tool_calls([{
        'role':
        'tool_call',
        'content':
        json.dumps({
            'name': 'lookup',
            'arguments': {
                'q': 'x'
            }
        }),
    }])
    return ''.join(part for part in call if isinstance(part, str)) if isinstance(call, list) else call


@pytest.mark.parametrize('agent,template_type', NATIVE_FAMILIES)
@pytest.mark.parametrize('mode', ['train', 'transformers'])
def test_native_families_accept_followup(agent, template_type, mode):
    tokenizer = _make_tokenizer()
    template = get_template(tokenizer, template_type=template_type, agent_template=agent)
    template.set_mode(mode)
    data = {
        'messages': [
            {
                'role': 'user',
                'content': 'question'
            },
            {
                'role': 'assistant',
                'content': _native_call(template)
            },
            {
                'role': 'tool',
                'content': 'OBS'
            },
            {
                'role': 'user',
                'content': 'follow'
            },
            {
                'role': 'assistant',
                'content': 'answer'
            },
        ]
    }
    if mode != 'train':
        data['messages'].pop()
    encoded = template.encode(data)
    text = tokenizer.decode(encoded['input_ids'])
    assert 'OBS' in text and 'follow' in text
    if mode == 'train':
        assert 'answer' in text and 'answer' in _supervised(tokenizer, encoded)
        assert 'follow' not in _supervised(tokenizer, encoded)
    else:
        assert 'labels' not in encoded


@pytest.mark.parametrize('agent,template_type', NATIVE_FAMILIES + [('hermes', 'qwen2_5'), ('glm4_5', 'qwen2_5')])
@pytest.mark.parametrize('n_users', [1, 2])
def test_every_user_turn_is_closed(agent, template_type, n_users):
    tokenizer = _make_tokenizer()
    template = get_template(tokenizer, template_type=template_type, agent_template=agent)
    template.set_mode('train')
    messages = [
        {
            'role': 'user',
            'content': 'q1'
        },
        {
            'role': 'assistant',
            'content': _native_call(template)
        },
        {
            'role': 'tool',
            'content': 'OBS'
        },
    ]
    messages += [{'role': 'user', 'content': f'f{i}'} for i in range(n_users)]
    messages.append({'role': 'assistant', 'content': 'answer'})
    text = tokenizer.decode(template.encode({'messages': messages})['input_ids'])
    prefix, suffix = ''.join(template.template_meta.prompt).split('{{QUERY}}', 1)
    chat_sep = ''.join(template.template_meta.chat_sep or [])
    for i in range(n_users):
        terminator = suffix if i == n_users - 1 else chat_sep
        assert prefix + f'f{i}' + terminator in text


@pytest.mark.parametrize('agent,template_type', [('hermes', 'qwen2_5'), ('minicpm5', 'minicpm5'), ('glm4_5', 'glm4_5')])
def test_multiple_tool_followup_rounds(agent, template_type):
    tokenizer = _make_tokenizer(glm=agent == 'glm4_5')
    template = get_template(tokenizer, template_type=template_type, agent_template=agent)
    template.set_mode('train')
    call = _native_call(template)
    messages = []
    for i in range(2):
        messages += [
            {
                'role': 'user',
                'content': f'q{i}'
            },
            {
                'role': 'assistant',
                'content': call
            },
            {
                'role': 'tool',
                'content': f'OBS{i}'
            },
            {
                'role': 'user',
                'content': f'follow{i}'
            },
            {
                'role': 'assistant',
                'content': f'answer{i}'
            },
        ]
    encoded = template.encode({'messages': messages})
    text = tokenizer.decode(encoded['input_ids'])
    for token in ('OBS0', 'OBS1', 'follow0', 'follow1', 'answer0', 'answer1'):
        assert token in text
    supervised = _supervised(tokenizer, encoded)
    assert 'follow0' not in supervised and 'follow1' not in supervised
    assert 'answer1' in supervised


def test_non_chat_user_followup_requires_chat_template():
    tokenizer = _make_tokenizer()
    template = get_template(tokenizer, template_type='qwen3_5', agent_template='qwen3_5', use_chat_template=False)
    template.set_mode('train')
    data = _qwen_data()
    with pytest.raises(ValueError, match='use_chat_template'):
        template.encode(data)


@pytest.fixture(params=['v4', 'v5'])
def turn_template(request):
    if request.param == 'v4':
        from swift.template import get_template as factory
    else:
        factory = get_template

    def build(name, **kwargs):
        tok = _make_tokenizer(merges=[('Ġ', 't')] if name == 'mistral_nemo' else [])
        tok.bos_token = tok.eos_token
        if name == 'mistral_nemo':
            tok.add_special_tokens({'additional_special_tokens': ['</s>', '[INST]', '[/INST]']})
        if name == 'deepseek_coder':
            tok.add_special_tokens({'additional_special_tokens': ['<|EOT|>']})
        if name == 'kimi_k3':
            tok.add_special_tokens(
                {'additional_special_tokens': ['<|open|>', '<|close|>', '<|sep|>', '<|end_of_msg|>']})
        template = factory(tok, template_type=name, is_binary_loss_scale=False, **kwargs)
        template.set_mode('train')
        return template

    return build


@pytest.fixture
def rollout_chat(turn_template):
    return turn_template('qwen2_5')


def _turn(role, content):
    return {'role': role, 'content': content}


@pytest.mark.parametrize('mask', [{}, {'loss': False}, {'loss_scale': 0.0}])
def test_glm4_5_supervises_only_unmasked_turn_ends(mask):
    tokenizer = _make_tokenizer(glm=True)
    template = get_template(tokenizer, template_type='glm4_5', is_binary_loss_scale=False)
    messages = [
        _turn('user', 'first'),
        _turn('assistant', 'one'),
        _turn('user', 'second'),
        {
            **_turn('assistant', 'two'),
            **mask
        },
    ]
    encoded = template.encode({'messages': messages}, intent=TRAIN)
    stop = tokenizer.convert_tokens_to_ids('<|user|>')
    # The first user marker belongs to the prompt. Later markers also terminate the preceding answer.
    targets = [encoded['labels'][i - 1] for i, token in enumerate(encoded['input_ids']) if token == stop]
    assert targets == ([-100, stop] if mask else [-100, stop, stop])
    _assert_labels_predict_the_next_token(encoded)


@pytest.mark.parametrize('mode', ['rlhf', 'kto'])
def test_glm4_5_preference_answers_train_the_turn_terminator(mode):
    tokenizer = _make_tokenizer(glm=True)
    template = get_template(tokenizer, template_type='glm4_5')
    chosen = {'messages': [_turn('user', 'hi'), _turn('assistant', 'hello')]}
    if mode == 'rlhf':
        rejected = {'messages': [_turn('user', 'hi'), _turn('assistant', 'goodbye')]}
        pair = template.encode(PreferenceSample(chosen=chosen, rejected=rejected))
        answers = (pair['chosen'], pair['rejected'])
    else:
        pair = template.encode(KTOSample(conversation=chosen, label=True))
        assert pair['label'] is True
        answers = (pair['chosen'], )
    stop = tokenizer.convert_tokens_to_ids('<|user|>')
    for answer in answers:
        assert answer['input_ids'][-1] == answer['labels'][-2] == stop
        assert answer['labels'][-1] == -100


@pytest.mark.parametrize('next_role', ['user', 'tool'])
@pytest.mark.parametrize('end', ['', '<|im_end|>', '<|im_end|>\n'])
def test_rollout_separator(rollout_chat, next_role, end):
    """Keep sampled stops, and only fill missing separator tokens as context."""
    tok = rollout_chat.tokenizer
    first = tok.encode('call' + end, add_special_tokens=False)
    last = tok.encode('done', add_special_tokens=False)
    messages = [
        _turn('user', 'start'),
        _turn('assistant', first),
        _turn(next_role, 'result'),
        _turn('assistant', last),
    ]
    row = rollout_chat.encode({'messages': messages, 'add_eos': False})
    assert 'call<|im_end|>\n<|im_start|>user' in tok.decode(row['input_ids'])
    assert [x for x in row['labels'] if x != -100] == first + last


@pytest.mark.parametrize('sample_first', [True, False])
def test_rollout_mask_preserves_text_turn(rollout_chat, sample_first):
    tok = rollout_chat.tokenizer
    ids = tok.encode('x<|im_end|>\n', add_special_tokens=False)
    sample = {'token_ids': ids, 'loss_scale': [0.5, 0, 0]}
    history = [_turn('user', 'prompt'), _turn('assistant', 'text')]
    rollout = [_turn('user', 'prompt'), _turn('assistant', sample)]
    messages = rollout + history if sample_first else history + rollout
    row = rollout_chat.encode({'messages': messages, 'add_eos': False})
    assert _supervised(tok, row) == ('xtext' if sample_first else 'text<|im_end|>\nx')
    assert [w for w in row['loss_scale'] if w] == ([0.5] + [1.] * 4 if sample_first else [1.] * 6 + [0.5])


@pytest.mark.parametrize('mask', [{}, {'loss': False}, {'loss_scale': 0.0}])
def test_text_sft_keeps_turn_ends(rollout_chat, mask):
    messages = [_turn('user', 'one'), _turn('assistant', 'a'), _turn('user', 'two'), _turn('assistant', 'b')]
    messages[-1].update(mask)
    row = rollout_chat.encode({'messages': messages})
    assert rollout_chat.tokenizer.decode(row['input_ids']).endswith('b<|im_end|>\n')
    expected = 'a<|im_end|>\n' if mask else 'a<|im_end|>\nb<|im_end|>\n'
    assert _supervised(rollout_chat.tokenizer, row) == expected
    assert sum(row['loss_scale']) == len(rollout_chat.tokenizer.encode(expected, add_special_tokens=False))


@pytest.mark.parametrize('reply', ['', '<|im_end|>\nhidden'])
def test_supervised_prompt_does_not_restore_a_masked_stop(turn_template, reply):
    template = turn_template('qwen2_5', loss_scale='all')
    messages = [_turn('user', 'one'), dict(_turn('assistant', reply), loss=False)]
    row = template.encode({'messages': messages})
    assert template.tokenizer.decode(row['input_ids']).endswith(f'assistant\n{reply}<|im_end|>\n')
    assert _supervised(template.tokenizer, row).endswith('assistant\n')


@pytest.mark.parametrize('stop_weight', [0., 0.25, 1.])
def test_rollout_end_weight(rollout_chat, stop_weight):
    # Single-token suffix, as in Llama and DeepSeek.
    rollout_chat.template_meta.suffix = ['<|im_end|>']
    tok = rollout_chat.tokenizer
    ids = tok.encode('x<|im_end|>', add_special_tokens=False)
    sample = {'token_ids': ids, 'loss_scale': [1., stop_weight]}
    row = rollout_chat.encode({'messages': [_turn('user', 'prompt'), _turn('assistant', sample)], 'add_eos': False})
    assert list(row['input_ids'][-2:]) == ids
    assert [x for x in row['labels'] if x != -100] == (ids if stop_weight else ids[:1])
    assert [w for w in row['loss_scale'] if w] == ([1., stop_weight] if stop_weight else [1.])


def _two_turns(first):
    return [_turn('user', 'one'), _turn('assistant', first), _turn('user', 'two'), _turn('assistant', 'y')]


@pytest.mark.parametrize('eos_kwargs', [{}, {'add_eos': True}])
@pytest.mark.parametrize('weight', [1., 0.25])
def test_token_weighted_sft_keeps_history_end(rollout_chat, eos_kwargs, weight):
    tok = rollout_chat.tokenizer
    ids = tok.encode('x', add_special_tokens=False)
    first = {'token_ids': ids, 'loss_scale': [weight]}
    row = rollout_chat.encode({'messages': _two_turns(first), **eos_kwargs})
    assert _supervised(tok, row) == 'x<|im_end|>\ny<|im_end|>\n'
    assert [w for w in row['loss_scale'] if w] == [weight, 1., 1., 1., 1., 1.]


def test_kimi_text_history_keeps_message_end(turn_template):
    template = turn_template('kimi_k3')
    row = template.encode({'messages': _two_turns('x'), 'add_eos': False})
    end = '<|close|>message<|sep|><|end_of_msg|>'
    assert _supervised(template.tokenizer, row).count(end) == 1


@pytest.mark.parametrize('name', ['numina', 'openbuddy'])
def test_rollout_keeps_layout_newline(turn_template, name):
    template = turn_template(name)
    tok = template.tokenizer
    first = tok.encode('x\n', add_special_tokens=False)
    row = template.encode({'messages': _two_turns(first), 'add_eos': False})
    assert 'x\n\n' in tok.decode(row['input_ids'])


def test_rollout_token_id_separator(turn_template):
    template = turn_template('deepseek')
    tok = template.tokenizer
    first = tok.encode('x', add_special_tokens=False) + [tok.eos_token_id]
    row = template.encode({'messages': _two_turns(first), 'add_eos': False})
    assert 'x<|im_end|>User: two' in tok.decode(row['input_ids'])
    assert _supervised(tok, row) == 'x<|im_end|>y'


def test_rollout_preserves_next_query_bpe(turn_template):
    template = turn_template('mistral_nemo')
    tok = template.tokenizer
    first = tok.encode('x</s>', add_special_tokens=False)
    # The space after [INST] must merge with the next word even when </s> was sampled.
    expected = tok.encode('</s>[INST] two[/INST]', add_special_tokens=False)
    assert tok.convert_tokens_to_ids('Ġt') in expected
    # Nemo reserves the last query for its system prompt. Check an interior boundary.
    turns = _two_turns(first) + [_turn('user', 'three')]
    row = template.encode({'messages': turns + [_turn('assistant', 'z')], 'add_eos': False})
    template.set_mode('transformers')
    prompt = template.encode({'messages': turns})
    for encoded in (row, prompt):
        ids = list(encoded['input_ids'])
        start = ids.index(first[-1])
        assert ids[start:start + len(expected)] == expected
    assert _supervised(tok, row) == 'x</s>y</s>z'


@pytest.mark.parametrize('end, missing', [
    ('\n', '\n<|EOT|>\n'),
    ('<|EOT|>', '\n'),
    ('<|EOT|>\n', ''),
    ('\n<|EOT|>', '\n'),
    ('\n<|EOT|>\n', ''),
])
def test_rollout_stop_with_optional_leading_newline(turn_template, end, missing):
    template = turn_template('deepseek_coder')
    tok = template.tokenizer
    ids = tok.encode('x' + end, add_special_tokens=False)
    first = {'token_ids': ids, 'loss_scale': [1.] + [0.] * (len(ids) - 1)}
    row = template.encode({'messages': _two_turns(first), 'add_eos': False})
    template.set_mode('transformers')
    prompt = template.encode({'messages': _two_turns(first)[:-1]})
    for encoded in (row, prompt):
        assert 'x' + end + missing + '### Instruction:\ntwo' in tok.decode(encoded['input_ids'])
        assert list(encoded['input_ids']).count(tok.convert_tokens_to_ids('<|EOT|>')) == 1
    assert _supervised(tok, row) == 'xy'


def test_rollout_mask_after_trained_prompt(turn_template):
    template = turn_template('qwen2_5', loss_scale='all')
    tok = template.tokenizer
    ids = tok.encode('<|im_end|>\n', add_special_tokens=False)
    sample = {'token_ids': ids, 'loss_scale': [0., 0.]}
    row = template.encode({'messages': [_turn('user', 'one'), _turn('assistant', sample)], 'add_eos': False})
    assert list(row['input_ids'][-2:]) == ids
    assert _supervised(tok, row).endswith('<|im_start|>assistant\n')
    assert sum(row['loss_scale']) == len(row['input_ids']) - 3


def test_opsd_rollout_keeps_teacher_mask():
    import torch

    from swift.rl_core.data import GKDSample
    from swift.rlhf_trainers.gkd_helpers import encode_gkd_samples, remap_teacher_logps_to_student_frame
    from swift.rlhf_trainers.gkd_loss import TeacherOutput, gkd_loss
    from swift.template import get_template as factory

    tok = _make_tokenizer()
    template = factory(tok, template_type='qwen2_5')
    template.set_mode('train')
    ids = tok.encode('x<|im_end|>\n', add_special_tokens=False)
    sample = GKDSample(
        messages=[_turn('user', 'one'), _turn('assistant', 'x')],
        teacher_prompt='one with a hint',
        response_token_ids=[ids],
        response_loss_mask=[[1, 0, 0]],
        add_eos=False)
    student, teacher, opsd = encode_gkd_samples([sample], template)
    assert opsd
    sl, tl = [template.data_collator(rows)['labels'].roll(-1, dims=-1) for rows in (student, teacher)]
    assert sl[sl != -100].tolist() == tl[tl != -100].tolist() == ids[:1]
    output = TeacherOutput(full_logits=torch.zeros((*tl.shape, len(tok))), labels=tl)
    loss, count = gkd_loss(torch.zeros((*sl.shape, len(tok))), output, sl, beta=0.5, temperature=1.)
    assert count.item() == 1 and torch.isfinite(loss)
    remapped = remap_teacher_logps_to_student_frame(torch.ones_like(tl).float(), tl != -100, sl != -100)
    assert torch.equal(remapped, (sl != -100).float())


def test_rollout_tool_inference_matches_training(rollout_chat):
    tok = rollout_chat.tokenizer
    first = tok.encode('call<|im_end|>', add_special_tokens=False)
    turns = [_turn('user', 'start'), _turn('assistant', first), _turn('tool', 'result')]
    last = tok.encode('done', add_special_tokens=False)
    train = rollout_chat.encode({'messages': copy.deepcopy(turns) + [_turn('assistant', last)], 'add_eos': False})
    rollout_chat.set_mode('transformers')
    prompt = rollout_chat.encode({'messages': turns})
    assert 'call<|im_end|>\n<|im_start|>user' in tok.decode(prompt['input_ids'])
    assert list(prompt['input_ids']) == list(train['input_ids'][:-len(last)])


def test_rollout_mask_after_assistant_fragment(rollout_chat):
    tok = rollout_chat.tokenizer
    ids = tok.encode('<|im_end|>\n', add_special_tokens=False)
    messages = _two_turns('x')
    messages.insert(2, _turn('assistant', {'token_ids': ids, 'loss_scale': [0., 0.]}))
    row = rollout_chat.encode({'messages': messages, 'add_eos': False})
    assert 'x<|im_end|>\n<|im_start|>user' in tok.decode(row['input_ids'])
    assert _supervised(tok, row) == 'xy'
