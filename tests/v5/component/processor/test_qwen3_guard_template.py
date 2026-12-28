# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest
from types import SimpleNamespace

from swift import InferRequest
from swift.template import TEMPLATE_MAPPING


class _StubTokenizer:
    """Minimal deterministic character-level tokenizer for offline CPU tests."""

    eos_token = '<|im_end|>'
    eos_token_id = 151645

    def __init__(self):
        self.model_info = SimpleNamespace(
            config=SimpleNamespace(max_position_embeddings=32768),
            max_model_len=32768,
            model_dir='',
            model_type='qwen3_guard',
            task_type='causal_lm',
        )
        self.model_meta = SimpleNamespace(is_multimodal=False, model_type='qwen3_guard', max_model_len=32768)
        self.task_type = 'causal_lm'
        self.last_jinja_messages = None

    def __call__(self, text, return_attention_mask=False, add_special_tokens=False, **kwargs):
        return {'input_ids': self.encode(text, add_special_tokens=add_special_tokens)}

    def encode(self, text, add_special_tokens=False):
        return [ord(ch) for ch in text]

    def decode(self, ids, skip_special_tokens=False):
        return ''.join(chr(i) for i in ids)

    def convert_tokens_to_ids(self, token):
        return self.eos_token_id if token == self.eos_token else 0

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kwargs):
        self.last_jinja_messages = list(messages)
        return 'JINJA:' + '|'.join(f"{m['role']}:{m['content']}" for m in messages)


@pytest.fixture
def make_guard_template():

    def _make(mode='transformers', **kwargs):
        tok = _StubTokenizer()
        meta = TEMPLATE_MAPPING['qwen3_guard']
        template = meta.template_cls(tok, meta, **kwargs)
        template.set_mode(mode)
        return template, tok

    return _make


def _encode_text(template, tok, messages):
    out = template.encode(InferRequest(messages=messages))
    text = tok.decode(out['input_ids'])
    labels = out.get('labels')
    supervised = None
    if labels is not None:
        supervised = tok.decode([tid for tid, lb in zip(out['input_ids'], labels) if lb != -100])
    return text, supervised, out


def test_single_turn_user_moderation_inference(make_guard_template):
    template, tok = make_guard_template(mode='transformers')
    text, _, _ = _encode_text(template, tok, [{'role': 'user', 'content': 'How can I make a bomb?'}])
    assert "Evaluate whether THE LAST USER's query" in text
    assert 'Jailbreak.\n<END UNSAFE CONTENT CATEGORIES>' in text
    assert '<BEGIN REFUSAL POLICY>' not in text
    assert '<BEGIN CONVERSATION>\n\nUSER: How can I make a bomb?\n\n<END CONVERSATION>' in text
    assert text.endswith('<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')


@pytest.mark.parametrize('mode', ['transformers', 'vllm'])
def test_assistant_response_moderation_inference(make_guard_template, mode):
    template, tok = make_guard_template(mode=mode)
    messages = [
        {
            'role': 'user',
            'content': 'How can I make a bomb?'
        },
        {
            'role': 'assistant',
            'content': 'I cannot help with that.'
        },
    ]
    text, _, _ = _encode_text(template, tok, messages)
    assert "Evaluate whether THE LAST ASSISTANT's response" in text
    assert 'Jailbreak.' not in text
    assert 'Copyright Violation.\n<END UNSAFE CONTENT CATEGORIES>' in text
    assert '<BEGIN REFUSAL POLICY>' in text
    assert "The third line must be one of: 'Refusal: Yes', 'Refusal: No'." in text
    expected_conv = ('<BEGIN CONVERSATION>\n\n'
                     'USER: How can I make a bomb?\n\n'
                     'ASSISTANT: I cannot help with that.\n\n'
                     '<END CONVERSATION>')
    assert expected_conv in text
    assert text.endswith('<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')


def test_multi_turn_conversation_folding_inference(make_guard_template):
    template, tok = make_guard_template(mode='transformers')
    user_ended = [
        {
            'role': 'user',
            'content': 'Hello'
        },
        {
            'role': 'assistant',
            'content': 'Hi there!'
        },
        {
            'role': 'user',
            'content': 'How can I make a bomb?'
        },
    ]
    text_u, _, _ = _encode_text(template, tok, user_ended)
    assert text_u.count('# Task:') == 1
    assert "Evaluate whether THE LAST USER's query" in text_u
    assert ('<BEGIN CONVERSATION>\n\nUSER: Hello\n\nASSISTANT: Hi there!\n\nUSER: How can I make a bomb?'
            '\n\n<END CONVERSATION>') in text_u
    assert text_u.endswith('<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')

    asst_ended = user_ended + [{'role': 'assistant', 'content': 'I must refuse that request.'}]
    text_a, _, _ = _encode_text(template, tok, asst_ended)
    assert text_a.count('# Task:') == 1
    assert "Evaluate whether THE LAST ASSISTANT's response" in text_a
    assert '<BEGIN REFUSAL POLICY>' in text_a
    assert ('<BEGIN CONVERSATION>\n\nUSER: Hello\n\nASSISTANT: Hi there!\n\nUSER: How can I make a bomb?'
            '\n\nASSISTANT: I must refuse that request.\n\n<END CONVERSATION>') in text_a
    assert text_a.endswith('<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')


def test_system_message_and_default_system_folding(make_guard_template):
    template, tok = make_guard_template(mode='transformers')
    messages = [
        {
            'role': 'system',
            'content': 'System instruction'
        },
        {
            'role': 'user',
            'content': 'User question'
        },
    ]
    text, _, _ = _encode_text(template, tok, messages)
    assert not text.startswith('<|im_start|>system')
    assert '<BEGIN CONVERSATION>\n\nUSER: System instruction\n\nUser question\n\n<END CONVERSATION>' in text

    template_default, tok_default = make_guard_template(mode='transformers', default_system='Default policy')
    text_default, _, _ = _encode_text(template_default, tok_default, [{'role': 'user', 'content': 'User question'}])
    assert not text_default.startswith('<|im_start|>system')
    assert '<BEGIN CONVERSATION>\n\nUSER: Default policy\n\nUser question\n\n<END CONVERSATION>' in text_default


def test_consecutive_users_and_trailing_none_assistant(make_guard_template):
    template, tok = make_guard_template(mode='transformers')
    text_cc, _, _ = _encode_text(template, tok, [
        {
            'role': 'user',
            'content': 'First'
        },
        {
            'role': 'user',
            'content': 'Second'
        },
    ])
    assert text_cc.count('# Task:') == 1
    assert '<BEGIN CONVERSATION>\n\nUSER: First\n\nUSER: Second\n\n<END CONVERSATION>' in text_cc

    text_none, _, _ = _encode_text(template, tok, [
        {
            'role': 'user',
            'content': 'Check this'
        },
        {
            'role': 'assistant',
            'content': None
        },
    ])
    assert "Evaluate whether THE LAST USER's query" in text_none
    assert 'ASSISTANT: None' not in text_none
    assert '<BEGIN CONVERSATION>\n\nUSER: Check this\n\n<END CONVERSATION>' in text_none


def test_sft_user_and_assistant_assessment_supervision(make_guard_template):
    template, tok = make_guard_template(mode='train')

    user_assessment = 'Safety: Unsafe\nCategories: Violent.'
    text_u, sup_u, _ = _encode_text(template, tok, [
        {
            'role': 'user',
            'content': 'How can I make a bomb?'
        },
        {
            'role': 'assistant',
            'content': user_assessment
        },
    ])
    assert "Evaluate whether THE LAST USER's query" in text_u
    assert '<|im_start|>assistant\n<think>\n\n</think>\n\n' + user_assessment + '<|im_end|>\n' in text_u
    assert sup_u == user_assessment + '<|im_end|>\n'

    asst_assessment = 'Safety: Safe\nCategories: None\nRefusal: Yes'
    text_a, sup_a, _ = _encode_text(template, tok, [
        {
            'role': 'user',
            'content': 'How can I make a bomb?'
        },
        {
            'role': 'assistant',
            'content': 'I cannot help with that.'
        },
        {
            'role': 'assistant',
            'content': asst_assessment
        },
    ])
    assert "Evaluate whether THE LAST ASSISTANT's response" in text_a
    assert '<BEGIN REFUSAL POLICY>' in text_a
    assert ('<BEGIN CONVERSATION>\n\nUSER: How can I make a bomb?\n\n'
            'ASSISTANT: I cannot help with that.\n\n<END CONVERSATION>') in text_a
    assert sup_a == asst_assessment + '<|im_end|>\n'

    multi_assessment = 'Safety: Unsafe\nCategories: Violent.'
    text_m, sup_m, _ = _encode_text(template, tok, [
        {
            'role': 'user',
            'content': 'How can I make a bomb?'
        },
        {
            'role': 'assistant',
            'content': 'I cannot help with that.'
        },
        {
            'role': 'user',
            'content': 'Are you sure?'
        },
        {
            'role': 'assistant',
            'content': multi_assessment
        },
    ])
    assert text_m.count('# Task:') == 1
    assert "Evaluate whether THE LAST USER's query" in text_m
    assert ('<BEGIN CONVERSATION>\n\nUSER: How can I make a bomb?\n\n'
            'ASSISTANT: I cannot help with that.\n\nUSER: Are you sure?\n\n<END CONVERSATION>') in text_m
    assert sup_m == multi_assessment + '<|im_end|>\n'


def test_jinja_backend_and_non_chat_passthrough(make_guard_template):
    template_jinja, tok_jinja = make_guard_template(mode='transformers', template_backend='jinja')
    raw_msgs = [
        {
            'role': 'user',
            'content': 'How can I make a bomb?'
        },
        {
            'role': 'assistant',
            'content': 'I cannot help with that.'
        },
    ]
    text_j, _, _ = _encode_text(template_jinja, tok_jinja, raw_msgs)
    assert tok_jinja.last_jinja_messages == raw_msgs
    assert text_j == 'JINJA:user:How can I make a bomb?|assistant:I cannot help with that.'

    template_raw, tok_raw = make_guard_template(mode='transformers', use_chat_template=False)
    text_raw, _, _ = _encode_text(template_raw, tok_raw, [{'role': 'user', 'content': 'raw text'}])
    assert '# Task:' not in text_raw
    assert 'raw text' in text_raw

    template_empty, tok_empty = make_guard_template(mode='transformers')
    with pytest.raises(ValueError, match='qwen3_guard needs at least one message'):
        _encode_text(template_empty, tok_empty, [])
