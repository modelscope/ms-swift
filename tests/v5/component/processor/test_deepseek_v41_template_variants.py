# Copyright (c) ModelScope Contributors. All rights reserved.
"""DeepSeek-V4.1 base/1017 vs 1214 template token-boundary behavior."""
import json
from types import SimpleNamespace

from swift.dev.model.loader.base import resolve_loader_cls
from swift.dev.template.register import TEMPLATE_MAPPING, _ensure_registered

_ensure_registered()

_SPECIAL = {
    '<｜begin▁of▁sentence｜>': 0,
    '<｜end▁of▁sentence｜>': 1,
    '<｜System｜>': 2,
    '<｜User｜>': 3,
    '<｜Assistant｜>': 4,
    '<think>': 5,
    '</think>': 6,
    '｜DSML｜': 7,
    '<｜deepseek_image｜>': 8,
}


class _PlainBackend:

    def __init__(self, data):
        self.data = data

    def to_str(self):
        return json.dumps(self.data, ensure_ascii=False)

    @classmethod
    def from_str(cls, text):
        return cls(json.loads(text))

    def encode(self, text, add_special_tokens=False):
        return SimpleNamespace(ids=[100 + ord(char) for char in text])


class _Tokenizer:

    eos_token = '<｜end▁of▁sentence｜>'
    eos_token_id = 1
    pad_token = '<｜end▁of▁sentence｜>'
    pad_token_id = 1
    bos_token = None
    padding_side = 'right'
    model_max_length = 8192

    def __init__(self):
        self.backend_tokenizer = _PlainBackend({'added_tokens': [{'content': token} for token in _SPECIAL]})

    def convert_tokens_to_ids(self, token):
        return _SPECIAL[token]

    def _encode(self, text):
        ids = []
        index = 0
        keys = sorted(_SPECIAL, key=len, reverse=True)
        while index < len(text):
            for key in keys:
                if text.startswith(key, index):
                    ids.append(_SPECIAL[key])
                    index += len(key)
                    break
            else:
                ids.append(100 + ord(text[index]))
                index += 1
        return ids

    def encode(self, text, **kwargs):
        return self._encode(text)

    def __call__(self, text, **kwargs):
        return {'input_ids': self._encode(text)}


def _encode_user_text(template_type, content):
    tokenizer = _Tokenizer()
    tokenizer.model_info = SimpleNamespace(
        config=SimpleNamespace(image_token_id=8, vision_config=SimpleNamespace()),
        task_type='causal_lm',
        max_model_len=8192,
        model_dir='',
        model_type='deepseek_v41')
    tokenizer.model_meta = SimpleNamespace(is_multimodal=False, model_type='deepseek_v41')
    template = TEMPLATE_MAPPING[template_type].template_cls(
        tokenizer, TEMPLATE_MAPPING[template_type], media_types=frozenset(), enable_thinking=False)
    template.set_mode('train')
    return template.encode({'messages': [{'role': 'user', 'content': content}]})['input_ids']


def test_deepseek_v41_loader_split_routes_1017_and_1214():
    assert resolve_loader_cls(None, 'deepseek-ai/DeepSeek-V4.1-Flash').template == 'deepseek_v41_1017'
    assert resolve_loader_cls(None, 'deepseek-ai/DeepSeek-V4.1-Flash-1017').template == 'deepseek_v41_1017'
    assert resolve_loader_cls(None, 'deepseek-ai/DeepSeek-V4.1-Flash-1214').template == 'deepseek_v41'
    assert resolve_loader_cls('deepseek_v41_1017', '/tmp/custom-local-dir').template == 'deepseek_v41_1017'


def test_1017_tokenizes_user_control_tokens_but_1214_keeps_them_literal():
    # 1017's official path tokenizer.encode() recognizes added tokens anywhere in the prompt.
    assert 5 in _encode_user_text('deepseek_v41_1017', 'use <think> literally')
    # 1214's tokenize_prompt() only marks template-generated spans, so the same user text is literal.
    assert 5 not in _encode_user_text('deepseek_v41', 'use <think> literally')
