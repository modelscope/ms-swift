# Copyright (c) ModelScope Contributors. All rights reserved.
from types import SimpleNamespace

from swift.template.constant import MLLMTemplateType
from swift.template.register import TEMPLATE_MAPPING
from swift.template.template_inputs import StdTemplateInputs
from swift.template.templates.qwen4_moe import IM_END, THINK_C, THINK_O, Qwen4MoeTemplate


class _DummyTokenizer:
    _SPECIAL = {
        THINK_O: 101,
        THINK_C: 102,
        IM_END: 103,
    }

    def convert_tokens_to_ids(self, token: str) -> int:
        return self._SPECIAL[token]

    def tokenize_segment(self, text: str, allow_special: bool = False):
        return [200 + i for i, _ in enumerate(text.split())]


def _make_template(loss_scale: str = 'default+ignore_empty_think') -> Qwen4MoeTemplate:
    tmpl = object.__new__(Qwen4MoeTemplate)
    tmpl.processor = SimpleNamespace(tokenizer=_DummyTokenizer())
    tmpl._loss_scale = loss_scale
    tmpl._loss_scale_cache = {}
    tmpl.template_meta = TEMPLATE_MAPPING[MLLMTemplateType.qwen4_moe]
    tmpl.mode = 'train'
    tmpl.preserve_thinking = True
    tmpl.enable_thinking = None
    tmpl.chat_template_kwargs = {}
    return tmpl


def _encode_messages(messages, chat_template_kwargs=None, loss_scale: str = 'default+ignore_empty_think'):
    tmpl = _make_template(loss_scale)
    inputs = StdTemplateInputs(messages=messages, chat_template_kwargs=chat_template_kwargs or {})
    tmpl._swift_prepare_inputs(inputs)
    context_list, loss_scale_list, _ = tmpl._swift_encode(inputs)
    return context_list, loss_scale_list


def test_qwen4_moe_non_empty_thinking_keeps_think_close_loss():
    messages = [
        {
            'role': 'user',
            'content': 'solve x'
        },
        {
            'role': 'assistant',
            'content': f'{THINK_O}\nstep 1\n{THINK_C}\nanswer'
        },
    ]
    contexts, weights = _encode_messages(messages)

    think_c_id = _DummyTokenizer._SPECIAL[THINK_C]
    matched = [(ctx, w) for ctx, w in zip(contexts, weights) if isinstance(ctx, list) and think_c_id in ctx]
    assert len(matched) == 1
    assert matched[0][0][-1] == think_c_id
    assert matched[0][1] == 1.0


def test_qwen4_moe_reasoning_content_keeps_think_close_loss():
    messages = [
        {
            'role': 'user',
            'content': 'solve x'
        },
        {
            'role': 'assistant',
            'reasoning_content': 'step 1',
            'content': 'answer'
        },
    ]
    contexts, weights = _encode_messages(messages)

    think_c_id = _DummyTokenizer._SPECIAL[THINK_C]
    matched = [(ctx, w) for ctx, w in zip(contexts, weights) if isinstance(ctx, list) and think_c_id in ctx]
    assert len(matched) == 1
    assert matched[0][0][-1] == think_c_id
    assert matched[0][1] == 1.0


def test_qwen4_moe_empty_thinking_still_masked_by_ignore_empty_think():
    messages = [
        {
            'role': 'user',
            'content': 'hi'
        },
        {
            'role': 'assistant',
            'content': 'hello'
        },
    ]
    contexts, weights = _encode_messages(messages)

    matched = [(ctx, w) for ctx, w in zip(contexts, weights) if ctx == THINK_C]
    assert matched == [(THINK_C, 0.0)]


def test_qwen4_moe_thinking_off_keeps_think_close_untrained():
    messages = [
        {
            'role': 'user',
            'content': 'hi'
        },
        {
            'role': 'assistant',
            'content': 'hello'
        },
    ]
    contexts, weights = _encode_messages(messages, chat_template_kwargs={'reasoning_effort': 'off'})

    matched = [(ctx, w) for ctx, w in zip(contexts, weights) if ctx == THINK_C]
    assert matched == [(THINK_C, 0.0)]


def test_qwen4_moe_explicit_zero_loss_masks_think_close():
    messages = [
        {
            'role': 'user',
            'content': 'solve x'
        },
        {
            'role': 'assistant',
            'content': f'{THINK_O}\nstep 1\n{THINK_C}\nanswer',
            'loss': 0.0
        },
    ]
    contexts, weights = _encode_messages(messages)

    think_c_id = _DummyTokenizer._SPECIAL[THINK_C]
    matched = [(ctx, w) for ctx, w in zip(contexts, weights) if isinstance(ctx, list) and think_c_id in ctx]
    assert len(matched) == 1
    assert matched[0][1] == 0.0
