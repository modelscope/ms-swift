# Copyright (c) ModelScope Contributors. All rights reserved.
import unittest
from types import SimpleNamespace

from swift.loss_scale import get_loss_scale
from swift.template import ContextType, get_template


class _FakeQwen4Tokenizer:

    def __init__(self):
        self.special = {
            '<|im_start|>': 248045,
            '<|im_end|>': 248046,
            '<think>': 248068,
            '</think>': 248069,
            '<tool_call>': 248058,
            '</tool_call>': 248059,
        }
        self._next_id = 1000
        self._vocab = dict(self.special)
        self.eos_token = '<|im_end|>'
        self.eos_token_id = 248046
        self.pad_token = '<|endoftext|>'
        self.pad_token_id = 248044
        self.bos_token = None
        self.bos_token_id = None
        self.padding_side = 'right'
        self.model_max_length = 8192

    def _tok_id(self, s: str) -> int:
        if s not in self._vocab:
            self._vocab[s] = self._next_id
            self._next_id += 1
        return self._vocab[s]

    def convert_tokens_to_ids(self, token: str):
        return self.special.get(token)

    def tokenize_segment(self, text: str, allow_special: bool = False):
        if not text:
            return []
        if allow_special:
            return self.encode(text, add_special_tokens=False)
        return [self._tok_id(f'data:{tok}') for tok in text.split()]

    def encode(self, text: str, add_special_tokens: bool = False):
        if not text:
            return []
        ids = []
        i = 0
        while i < len(text):
            matched = False
            for sp, sp_id in self.special.items():
                if text.startswith(sp, i):
                    ids.append(sp_id)
                    i += len(sp)
                    matched = True
                    break
            if not matched:
                j = i + 1
                while j < len(text) and not any(text.startswith(sp, j) for sp in self.special):
                    j += 1
                chunk = text[i:j]
                ids.append(self._tok_id(f'lit:{chunk}'))
                i = j
        return ids

    def __call__(self, text, add_special_tokens: bool = False, split_special_tokens: bool = False, **kwargs):
        if split_special_tokens:
            return {'input_ids': self.tokenize_segment(text, allow_special=False)}
        return {'input_ids': self.encode(text, add_special_tokens=add_special_tokens)}


class _FakeProcessor:

    def __init__(self):
        self.tokenizer = _FakeQwen4Tokenizer()
        self.model_info = SimpleNamespace(
            config=SimpleNamespace(),
            task_type='causal_lm',
            max_model_len=8192,
            is_moe_model=True,
            model_type='qwen4_moe',
        )
        self.model_meta = SimpleNamespace(
            template='qwen4_moe',
            is_multimodal=True,
            model_type='qwen4_moe',
        )


class TestIgnoreEmptyThinkMultiSegment(unittest.TestCase):

    def test_multisegment_preserves_non_empty_think_close(self):
        loss_scale = get_loss_scale('default+ignore_empty_think')
        body = [[101, 102], '</think>', [103], '<|im_end|>']
        contexts = ['<|im_start|>assistant\n', '<think>', body, '\n']
        types = [ContextType.OTHER, ContextType.OTHER, ContextType.RESPONSE, ContextType.OTHER]
        messages = [{'role': 'user', 'content': 'hi'}, {'role': 'assistant', 'content': body}]

        out_ctx, out_scale = loss_scale(contexts, types, messages)
        idx = out_ctx.index('</think>')
        self.assertEqual(out_scale[idx], 1.0)
        self.assertEqual(out_scale[out_ctx.index([101, 102])], 1.0)
        self.assertEqual(out_scale[out_ctx.index([103])], 1.0)
        self.assertEqual(out_scale[out_ctx.index('<|im_end|>')], 1.0)

    def test_multisegment_masks_empty_think_close(self):
        loss_scale = get_loss_scale('default+ignore_empty_think')
        body = ['</think>', [103], '<|im_end|>']
        contexts = ['<|im_start|>assistant\n', '<think>', body, '\n']
        types = [ContextType.OTHER, ContextType.OTHER, ContextType.RESPONSE, ContextType.OTHER]
        messages = [{'role': 'user', 'content': 'hi'}, {'role': 'assistant', 'content': body}]

        out_ctx, out_scale = loss_scale(contexts, types, messages)
        idx = out_ctx.index('</think>')
        self.assertEqual(out_scale[idx], 0.0)
        self.assertEqual(out_scale[out_ctx.index([103])], 1.0)
        self.assertEqual(out_scale[out_ctx.index('<|im_end|>')], 1.0)

    def test_leading_empty_segment_still_masks_empty_think(self):
        loss_scale = get_loss_scale('default+ignore_empty_think')
        for empty_prefix in ([], ''):
            body = [empty_prefix, '</think>', [103]]
            contexts = ['<think>', body]
            types = [ContextType.OTHER, ContextType.RESPONSE]
            messages = [{'role': 'user', 'content': 'hi'}, {'role': 'assistant', 'content': body}]
            out_ctx, out_scale = loss_scale(contexts, types, messages)
            idx = out_ctx.index('</think>')
            self.assertEqual(out_scale[idx], 0.0)

    def test_concat_loss_scale_respects_start_anchor(self):
        loss_scale = get_loss_scale('hermes+ignore_empty_think')

        # Mid-response </think> after a tool call must NOT match ^</think>
        out_ctx, out_scale = loss_scale.get_loss_scale('<tool_call>foo</tool_call></think>')
        self.assertEqual(out_ctx, ['<tool_call>foo</tool_call>', '</think>'])
        self.assertEqual(out_scale, [2.0, 1.0])

        # Leading </think> MUST still be masked to 0.0 while tool_call keeps 2.0
        out_ctx, out_scale = loss_scale.get_loss_scale('</think><tool_call>foo</tool_call>')
        self.assertEqual(out_ctx, ['</think>', '<tool_call>foo</tool_call>'])
        self.assertEqual(out_scale, [0.0, 2.0])

        # Multi-segment response with hermes+ignore_empty_think
        body = [[101], '</think>', '<tool_call>foo</tool_call>']
        contexts = ['<think>', body]
        types = [ContextType.OTHER, ContextType.RESPONSE]
        messages = [{'role': 'user', 'content': 'hi'}, {'role': 'assistant', 'content': body}]
        out_ctx, out_scale = loss_scale(contexts, types, messages)
        self.assertEqual(out_scale[out_ctx.index('</think>')], 1.0)
        self.assertEqual(out_scale[out_ctx.index('<tool_call>foo</tool_call>')], 2.0)

    def test_ignore_think_prefix_multisegment(self):
        loss_scale = get_loss_scale('ignore_think_prefix')

        body_later = [[101], '<think>\n', [102]]
        out_ctx, out_scale = loss_scale([body_later], [ContextType.RESPONSE], [{
            'role': 'user',
            'content': 'hi'
        }, {
            'role': 'assistant',
            'content': body_later
        }])
        self.assertEqual(out_scale[out_ctx.index('<think>\n')], 1.0)

        body_start = ['<think>\n', [102]]
        out_ctx, out_scale = loss_scale([body_start], [ContextType.RESPONSE], [{
            'role': 'user',
            'content': 'hi'
        }, {
            'role': 'assistant',
            'content': body_start
        }])
        self.assertEqual(out_scale[out_ctx.index('<think>\n')], 0.0)

    def test_qwen4_moe_template_non_empty_and_empty_think(self):
        processor = _FakeProcessor()
        think_c_id = processor.tokenizer.convert_tokens_to_ids('</think>')
        template = get_template(
            processor,
            template_type='qwen4_moe',
            loss_scale='default+ignore_empty_think',
        )
        template.set_mode('train')

        inputs = {
            'messages': [
                {
                    'role': 'user',
                    'content': 'q1'
                },
                {
                    'role': 'assistant',
                    'content': '<think>step one reasoning</think>calling tool',
                },
                {
                    'role': 'tool_call',
                    'content': {
                        'name': 'ls',
                        'arguments': {
                            'path': '.'
                        }
                    },
                },
                {
                    'role': 'tool',
                    'content': 'ok'
                },
                {
                    'role': 'assistant',
                    'reasoning_content': '',
                    'content': 'empty think answer',
                },
                {
                    'role': 'user',
                    'content': 'q2'
                },
                {
                    'role': 'assistant',
                    'reasoning_content': 'final reasoning',
                    'content': 'final answer',
                },
            ],
        }
        encoded = template.encode(inputs)
        input_ids = encoded['input_ids']
        labels = encoded['labels']
        think_c_labels = [lab for tid, lab in zip(input_ids, labels) if tid == think_c_id]
        # Turn 1 (non-empty): trained; Turn 2 (empty): masked (-100); Turn 3 (non-empty): trained
        self.assertEqual(think_c_labels, [think_c_id, -100, think_c_id])

    def test_qwen4_moe_template_reasoning_effort_off(self):
        processor = _FakeProcessor()
        think_c_id = processor.tokenizer.convert_tokens_to_ids('</think>')
        im_end_id = processor.tokenizer.convert_tokens_to_ids('<|im_end|>')
        template = get_template(
            processor,
            template_type='qwen4_moe',
            loss_scale='default+ignore_empty_think',
            enable_thinking=False,
        )
        template.set_mode('train')

        inputs = {
            'messages': [
                {
                    'role': 'user',
                    'content': 'q1'
                },
                {
                    'role': 'assistant',
                    'reasoning_content': '',
                    'content': 'direct answer'
                },
            ],
        }
        encoded = template.encode(inputs)
        input_ids = encoded['input_ids']
        labels = encoded['labels']
        think_c_labels = [lab for tid, lab in zip(input_ids, labels) if tid == think_c_id]
        self.assertEqual(think_c_labels, [-100])
        self.assertEqual(labels[input_ids.index(im_end_id, input_ids.index(think_c_id))], im_end_id)


if __name__ == '__main__':
    unittest.main()
