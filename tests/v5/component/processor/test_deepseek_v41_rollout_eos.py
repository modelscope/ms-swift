# Copyright (c) ModelScope Contributors. All rights reserved.
"""DeepSeek-V4.1 token-backed rollout supervision, without a model download."""
import copy
import pytest
from types import SimpleNamespace

from swift.dev.template.families.deepseek import DeepseekV41Template
from swift.dev.template.register import TEMPLATE_MAPPING, _ensure_registered

_ensure_registered()

_TOKENS = {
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
_EOS = 1


class _FakeTokenizer:

    eos_token = '<｜end▁of▁sentence｜>'
    eos_token_id = _EOS
    pad_token = '<｜end▁of▁sentence｜>'
    pad_token_id = _EOS
    bos_token = None
    padding_side = 'right'
    model_max_length = 8192
    backend_tokenizer = None

    def __init__(self):
        self._vocab = dict(_TOKENS)
        self._rev = {index: token for token, index in _TOKENS.items()}
        self._next = 100

    def convert_tokens_to_ids(self, token):
        if token not in self._vocab:
            self._vocab[token] = self._next
            self._rev[self._next] = token
            self._next += 1
        return self._vocab[token]

    def _encode(self, text):
        ids, index = [], 0
        keys = sorted(self._vocab, key=len, reverse=True)
        while index < len(text):
            for key in keys:
                if text.startswith(key, index):
                    ids.append(self._vocab[key])
                    index += len(key)
                    break
            else:
                ids.append(self.convert_tokens_to_ids(f'lit:{text[index]}'))
                index += 1
        return ids

    def encode(self, text, **kwargs):
        return self._encode(text)

    def __call__(self, text, **kwargs):
        return {'input_ids': self._encode(text)}

    def decode(self, ids, **kwargs):
        return ''.join(self._rev.get(token, '?') for token in ids)


def _make_template(thinking=False):
    tokenizer = _FakeTokenizer()
    tokenizer.model_info = SimpleNamespace(
        config=SimpleNamespace(image_token_id=8, vision_config=SimpleNamespace()),
        task_type='causal_lm',
        max_model_len=8192,
        model_dir='',
        model_type='deepseek_v41')
    tokenizer.model_meta = SimpleNamespace(is_multimodal=False, model_type='deepseek_v41')
    template = DeepseekV41Template(
        tokenizer, TEMPLATE_MAPPING['deepseek_v41'], media_types=frozenset(), enable_thinking=thinking)
    template.set_mode('train')
    return template


@pytest.mark.parametrize('thinking', [False, True])
@pytest.mark.parametrize('content,add_eos,expected', [
    ({
        'token_ids': [101, 102],
        'loss_scale': [1, 1]
    }, False, [101, 102]),
    ({
        'token_ids': [101, 102, _EOS],
        'loss_scale': [1, 1, 0]
    }, False, [101, 102]),
    ({
        'token_ids': [101, 102, _EOS],
        'loss_scale': [1, 1, 1]
    }, False, [101, 102, _EOS]),
    ({
        'token_ids': [101, 102, _EOS],
        'loss_scale': [1, 1, 0]
    }, True, [101, 102]),
    ([101, 102], False, [101, 102]),
])
def test_token_backed_response_preserves_eos_mask(thinking, content, add_eos, expected):
    template = _make_template(thinking)
    row = {
        'messages': [{
            'role': 'user',
            'content': 'q'
        }, {
            'role': 'assistant',
            'content': copy.deepcopy(content)
        }],
        'add_eos': add_eos,
    }
    encoded = template.encode(row)
    assert [token for token in encoded['labels'] if token != -100] == expected
    response_ids = content if isinstance(content, list) else content['token_ids']
    assert encoded['input_ids'].count(_EOS) == int(_EOS in expected or _EOS in response_ids)
    marker = 5 if thinking else 6
    marker_positions = [i for i, token in enumerate(encoded['input_ids']) if token == marker]
    assert marker_positions
    # Labels are shifted left: labels[p - 1] supervises input_ids[p].
    assert all(encoded['labels'][position - 1] == -100 for position in marker_positions if position > 0)


def test_text_multiturn_keeps_intermediate_eos_supervision():
    template = _make_template(False)
    row = {
        'messages': [
            {
                'role': 'user',
                'content': 'q1'
            },
            {
                'role': 'assistant',
                'content': 'r1'
            },
            {
                'role': 'user',
                'content': 'q2'
            },
            {
                'role': 'assistant',
                'content': 'r2'
            },
        ],
        'add_eos':
        True,
    }
    encoded = template.encode(row)
    eos_positions = [i for i, token in enumerate(encoded['input_ids']) if token == _EOS]
    assert len(eos_positions) == 2
    assert [encoded['labels'][position - 1] for position in eos_positions] == [_EOS, _EOS]
