# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest
import torch
from types import SimpleNamespace

from swift.model.model_meta import ModelInfo
from swift.template import TEMPLATE_MAPPING


class _StubQwen4Tokenizer:
    """Minimal CPU-only tokenizer stub with Qwen4 control token IDs."""

    def __init__(self):
        self.vocab = {
            'hello': 14556,
            '  hello  ': 14557,
            '\n': 198,
            '<|im_start|>': 248045,
            '<|im_end|>': 248046,
            '<think>': 248068,
            '</think>': 248069,
        }
        self._next_id = 300000
        self.eos_token = '<|im_end|>'
        self.eos_token_id = 248046
        self.pad_token = '<|im_end|>'
        self.pad_token_id = 248046
        self.bos_token = None
        self.bos_token_id = None
        self.all_special_tokens = ['<|im_start|>', '<|im_end|>', '<think>', '</think>']
        self.all_special_ids = [248045, 248046, 248068, 248069]
        self.model_max_length = 32768
        self.chat_template = None
        self.name_or_path = 'Qwen/Qwen4-35B-A3B'
        self.model_info = ModelInfo(
            model_type='qwen4_moe',
            model_dir='Qwen/Qwen4-35B-A3B',
            torch_dtype=torch.bfloat16,
            max_model_len=32768,
            quant_method=None,
            quant_bits=None,
            task_type='causal_lm',
        )
        self.model_meta = SimpleNamespace(template='qwen4_moe', is_multimodal=True)

    def _encode_text(self, text: str):
        if not text:
            return []
        if text in self.vocab:
            return [self.vocab[text]]
        ids = []
        i = 0
        specials = ('<|im_start|>', '<|im_end|>', '<think>', '</think>')
        while i < len(text):
            matched = False
            for sp in specials:
                if text.startswith(sp, i):
                    ids.append(self.vocab[sp])
                    i += len(sp)
                    matched = True
                    break
            if matched:
                continue
            if text.startswith('hello', i):
                ids.append(14556)
                i += 5
                continue
            if text[i] == '\n':
                ids.append(198)
                i += 1
                continue
            j = i + 1
            while j < len(text) and not any(text.startswith(sp, j) for sp in specials) and text[j] != '\n':
                j += 1
            chunk = text[i:j]
            if chunk not in self.vocab:
                self.vocab[chunk] = self._next_id
                self._next_id += 1
            ids.append(self.vocab[chunk])
            i = j
        return ids

    def encode(self, text: str, add_special_tokens: bool = True, **kwargs):
        return self._encode_text(text)

    def __call__(self, text, add_special_tokens: bool = True, **kwargs):
        if isinstance(text, list):
            return {'input_ids': [self._encode_text(t) for t in text]}
        return {'input_ids': self._encode_text(text)}

    def convert_tokens_to_ids(self, token):
        return self.vocab.get(token, -1)

    def decode(self, ids, **kwargs):
        inv = {v: k for k, v in self.vocab.items()}
        return ''.join(inv.get(i, f'<{i}>') for i in ids)


def _build_template(use_chat_template: bool, **kwargs):
    tok = _StubQwen4Tokenizer()
    meta = TEMPLATE_MAPPING['qwen4_moe']
    return meta.template_cls(tok, meta, use_chat_template=use_chat_template, **kwargs), tok


@pytest.mark.parametrize('add_non_thinking_prefix', [True, False])
def test_qwen4_moe_non_chat_train_encodes_raw_tokens(add_non_thinking_prefix):
    tmpl, tok = _build_template(
        use_chat_template=False, loss_scale='all', add_non_thinking_prefix=add_non_thinking_prefix)
    tmpl.set_mode('train')

    enc = tmpl.encode({'messages': [{'role': 'assistant', 'content': 'hello'}]})
    assert enc['input_ids'] == [14556, tok.eos_token_id]
    assert enc['labels'] == [-100, tok.eos_token_id]
    assert 248045 not in enc['input_ids']
    assert 248068 not in enc['input_ids']

    enc_no_eos = tmpl.encode({'messages': [{'role': 'assistant', 'content': 'hello\nhello'}], 'add_eos': False})
    assert enc_no_eos['input_ids'] == [14556, 198, 14556]
    assert enc_no_eos['labels'] == [-100, 198, 14556]


def test_qwen4_moe_non_chat_preserves_whitespace_and_inference_mode():
    tmpl, _ = _build_template(use_chat_template=False)
    tmpl.set_mode('transformers')
    enc = tmpl.encode({'messages': [{'role': 'assistant', 'content': '  hello  '}]})
    assert enc['input_ids'] == [14557]


def test_qwen4_moe_non_chat_decode_does_not_prepend_think():
    tmpl, _ = _build_template(use_chat_template=False, enable_thinking=True)
    decoded = tmpl.decode_generate_ids([14556], first_token=True)
    assert decoded == 'hello'


def test_qwen4_moe_chat_template_still_emits_protocol_wrapper():
    tmpl, tok = _build_template(use_chat_template=True)
    tmpl.set_mode('train')
    enc = tmpl.encode({'messages': [{'role': 'user', 'content': 'hello'}, {'role': 'assistant', 'content': 'hello'}]})
    decoded = tok.decode(enc['input_ids'])
    assert '<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n' in decoded
    assert '<|im_start|>assistant\n<think>' in decoded
