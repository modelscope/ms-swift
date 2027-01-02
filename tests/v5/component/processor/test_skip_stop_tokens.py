# Copyright (c) ModelScope Contributors. All rights reserved.
"""Regression tests for multi-token and boundary-merged template suffix_stop stripping (#10879)."""

import pytest
import torch
from copy import deepcopy
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import GenerationConfig, LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
from transformers.modeling_outputs import CausalLMOutputWithPast
from types import SimpleNamespace

from swift.infer_engine import InferRequest, RequestConfig, TransformersEngine
from swift.infer_engine.utils import InferStreamer


def _build_bpe_tokenizer(*,
                         merge_dot_lt: bool = False,
                         merge_pipe_gt_nl: bool = False,
                         single_im_end: bool = False) -> PreTrainedTokenizerFast:
    """Build a minimal real ByteLevel BPE tokenizer without network access."""
    chars = list('abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .<>|_:/[]\n')
    vocab = {'<unk>': 0, '<s>': 1, '</s>': 2, '<pad>': 3}
    for ch in chars:
        token = 'Ċ' if ch == '\n' else ('Ġ' if ch == ' ' else ch)
        if token not in vocab:
            vocab[token] = len(vocab)

    merges = [
        ('I', 't'),
        ('Ġ', 'i'),
        ('Ġi', 's'),
        ('Ġ', 'P'),
        ('ĠP', 'a'),
        ('ĠPa', 'r'),
        ('ĠPar', 'i'),
        ('ĠPari', 's'),
        ('H', 'e'),
        ('He', 'l'),
        ('Hel', 'l'),
        ('Hell', 'o'),
        ('i', 'm'),
        ('e', 'n'),
        ('en', 'd'),
        ('|', '>'),
        ('[', 'S'),
        ('[S', 'E'),
        ('[SE', 'P'),
        ('[SEP', ']'),
        ('d', 'i'),
        ('di', 'v'),
        ('div', '>'),
    ]
    if merge_dot_lt:
        merges.append(('.', '<'))
        merges.append(('Ċ', '<'))
    if merge_pipe_gt_nl:
        merges.append(('|>', 'Ċ'))

    for a, b in merges:
        ab = a + b
        if ab not in vocab:
            vocab[ab] = len(vocab)

    backend = Tokenizer(models.BPE(vocab=vocab, merges=merges, unk_token='<unk>'))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    backend.decoder = decoders.ByteLevel()
    extra = ['<|im_end|>'] if single_im_end else []
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token='<unk>',
        bos_token='<s>',
        eos_token='</s>',
        pad_token='<pad>',
        additional_special_tokens=extra,
    )
    return tokenizer


def _build_template(version: str,
                    tokenizer,
                    *,
                    template_name: str = 'yi_coder',
                    suffix=None,
                    suffix_stop=None,
                    thinking_prefix: str = ''):
    if not hasattr(tokenizer, 'model_info'):
        tokenizer.model_info = SimpleNamespace(
            config=SimpleNamespace(),
            task_type='causal_lm',
            max_model_len=2048,
            model_name='dummy-yi-coder',
            model_type='yi',
            model_dir='',
        )
    if not hasattr(tokenizer, 'model_meta'):
        tokenizer.model_meta = SimpleNamespace(is_multimodal=False)

    if version == 'v4':
        from swift.template import TEMPLATE_MAPPING, Template
        meta = deepcopy(TEMPLATE_MAPPING[template_name])
        if suffix is not None:
            meta.suffix = list(suffix)
        if thinking_prefix:
            meta.thinking_prefix = thinking_prefix
            meta.is_thinking = True
        template = Template(tokenizer, meta, enable_thinking=True if thinking_prefix else None)
    else:
        from swift.dev.template.base import Template
        from swift.dev.template.register import TEMPLATE_MAPPING, _ensure_registered
        _ensure_registered()
        meta = deepcopy(TEMPLATE_MAPPING[template_name])
        if suffix is not None:
            meta.suffix = list(suffix)
        if thinking_prefix:
            meta.thinking_prefix = thinking_prefix
            meta.is_thinking = True
        template = Template(tokenizer, meta, media_types=frozenset(), enable_thinking=True if thinking_prefix else None)

    if suffix_stop is not None:
        template.template_meta.suffix_stop = suffix_stop
    return template


class _ScriptedCausalLM(LlamaForCausalLM):
    """Tiny CPU LlamaForCausalLM whose forward returns scripted logits for deterministic generation."""

    def __init__(self, config: LlamaConfig, scripted_ids):
        super().__init__(config)
        self._scripted_ids = list(scripted_ids)
        self._step = 0

    def reset_script(self, scripted_ids):
        self._scripted_ids = list(scripted_ids)
        self._step = 0

    def forward(self, input_ids=None, **kwargs):
        batch, seq_len = input_ids.shape
        logits = torch.full((batch, seq_len, self.config.vocab_size), -1e4, device=input_ids.device)
        idx = min(self._step, len(self._scripted_ids) - 1)
        logits[:, -1, self._scripted_ids[idx]] = 1e4
        self._step += 1
        return CausalLMOutputWithPast(logits=logits, past_key_values=None)


@pytest.mark.parametrize('version', ['v4', 'v5'])
@pytest.mark.parametrize('merge_dot_lt', [False, True], ids=['separate_tokens', 'boundary_merged_dot_lt'])
def test_multitoken_suffix_stop_stripped_preserving_boundary(version, merge_dot_lt):
    tokenizer = _build_bpe_tokenizer(merge_dot_lt=merge_dot_lt)
    template = _build_template(version, tokenizer, template_name='yi_coder')

    # Verify the tokenizer actually splits <|im_end|> into 6 tokens (like Yi-Coder base)
    # and merges '.<' when requested (like TinyLlama).
    assert tokenizer.tokenize('<|im_end|>') == ['<', '|', 'im', '_', 'end', '|>']
    ids = tokenizer.encode('It is Paris.<|im_end|>', add_special_tokens=False)
    if merge_dot_lt:
        assert '.<' in tokenizer.tokenize('It is Paris.<|im_end|>')

    assert template.decode_generate_ids(ids, is_finished=True) == 'It is Paris.'
    # Trailing eos_token_id after the multi-token suffix must also decode cleanly.
    assert template.decode_generate_ids(ids + [tokenizer.eos_token_id], is_finished=True) == 'It is Paris.'
    if version == 'v5':
        from twinkle.template.contract import DecodeContext

        from swift.dev.template.output import OutputCodec
        decoded = OutputCodec().decode(template, ids, DecodeContext(is_finished=True))
        assert decoded.content == 'It is Paris.'


@pytest.mark.parametrize('version', ['v4', 'v5'])
def test_multitoken_suffix_stop_merged_trailing_newline(version):
    tokenizer = _build_bpe_tokenizer(merge_dot_lt=True, merge_pipe_gt_nl=True)
    template = _build_template(version, tokenizer, template_name='yi_coder')

    tokens = tokenizer.tokenize('It is Paris.<|im_end|>\n')
    assert '|>Ċ' in tokens
    ids = tokenizer.encode('It is Paris.<|im_end|>\n', add_special_tokens=False)
    assert template.decode_generate_ids(ids, is_finished=True) == 'It is Paris.'

    # Even when suffix has no trailing newline, a final token merging '|>' + '\n' still stops
    # StopWordsCriteria and must be stripped cleanly.
    template_no_nl = _build_template(version, tokenizer, template_name='yi_coder', suffix=['<|im_end|>'])
    assert template_no_nl.decode_generate_ids(ids, is_finished=True) == 'It is Paris.'


@pytest.mark.parametrize('version', ['v4', 'v5'])
def test_multitoken_suffix_stop_ending_with_eos_token(version):
    tokenizer = _build_bpe_tokenizer()
    template = _build_template(version, tokenizer, template_name='yi_coder', suffix=['[SEP]</s>'])

    ids = tokenizer.encode('It is Paris.[SEP]', add_special_tokens=False) + [tokenizer.eos_token_id]
    assert template.decode_generate_ids(ids, is_finished=True) == 'It is Paris.'
    # Without '[SEP]', a bare eos_token_id must not strip anything from the answer.
    bare_ids = tokenizer.encode('It is Paris.', add_special_tokens=False) + [tokenizer.eos_token_id]
    assert template.decode_generate_ids(bare_ids, is_finished=True) == 'It is Paris.'


@pytest.mark.parametrize('version', ['v4', 'v5'])
def test_multitoken_suffix_stop_does_not_corrupt_truncated_pipe_or_prefix(version):
    tokenizer = _build_bpe_tokenizer()
    template = _build_template(version, tokenizer, template_name='yi_coder')

    # Old [-1:] blindly stripped '|>' even when '<|im_end|>' was never generated.
    pipe_ids = tokenizer.encode('x |>', add_special_tokens=False)
    assert template.decode_generate_ids(pipe_ids, is_finished=True) == 'x |>'

    # Truncated at max_tokens ending in a partial prefix '<|im_end' must keep the text intact.
    partial_ids = tokenizer.encode('2 <', add_special_tokens=False)
    assert template.decode_generate_ids(partial_ids, is_finished=True) == '2 <'


@pytest.mark.parametrize('version', ['v4', 'v5'])
def test_single_token_stop_and_no_double_strip(version):
    tokenizer = _build_bpe_tokenizer(single_im_end=True)
    im_end_id = tokenizer.convert_tokens_to_ids('<|im_end|>')
    template = _build_template(version, tokenizer, template_name='yi_coder')

    # Single-token stop marker stripped at token level.
    answer_ids = tokenizer.encode('It is Paris.', add_special_tokens=False)
    assert template.skip_stop_tokens(answer_ids + [im_end_id], is_finished=True) == answer_ids
    assert template.decode_generate_ids(answer_ids + [im_end_id], is_finished=True) == 'It is Paris.'

    # Literal BPE '<|im_end|>' followed by the real special stop token must NOT be double-stripped.
    literal_ids = (
        tokenizer.encode('It is ', add_special_tokens=False)
        + [tokenizer.convert_tokens_to_ids(t) for t in ['<', '|', 'im', '_', 'end', '|>']])
    assert template.decode_generate_ids(literal_ids + [im_end_id], is_finished=True) == 'It is <|im_end|>'

    # Same guarantee when eos_token itself IS '<|im_end|>' (e.g. Qwen / SmolLM2).
    tokenizer.eos_token = '<|im_end|>'
    assert template.decode_generate_ids(literal_ids + [im_end_id], is_finished=True) == 'It is <|im_end|>'


@pytest.mark.parametrize('version', ['v4', 'v5'])
def test_sentencepiece_dummy_space_prefix_single_stop_token(version):
    """Preserve the Mini-InternVL-Chat-4B-V1-5 behavior where encode('<|end|>') returns [29871, 32007]."""

    class _SentencePieceLikeTokenizer:
        eos_token = '</s>'
        eos_token_id = 2
        unk_token = '<unk>'
        unk_token_id = 0

        def convert_tokens_to_ids(self, token):
            return {'<|end|>': 32007, '</s>': 2, '<unk>': 0}.get(token, 0)

        def encode(self, text, add_special_tokens=False):
            if text == '<|end|>':
                return [29871, 32007]
            return [10]

        def decode(self, ids, **kwargs):
            mapping = {10: 'It is Paris.', 29871: ' ', 32007: '<|end|>', 2: '</s>'}
            return ''.join(mapping[i] for i in ids)

    tokenizer = _SentencePieceLikeTokenizer()
    template = _build_template(version, tokenizer, template_name='phi3', suffix=['<|end|>\n'])

    assert template.skip_stop_tokens([10, 32007], is_finished=True) == [10]
    assert template.decode_generate_ids([10, 32007], is_finished=True) == 'It is Paris.'


@pytest.mark.parametrize('version', ['v4', 'v5'])
def test_list_int_and_empty_suffix_stop(version):
    tokenizer = _build_bpe_tokenizer()
    answer_ids = tokenizer.encode('It is Paris.', add_special_tokens=False)

    template_list = _build_template(version, tokenizer, template_name='yi_coder', suffix=[[50, 51]])
    assert template_list.skip_stop_tokens(answer_ids + [50, 51], is_finished=True) == answer_ids
    assert template_list.skip_stop_tokens(answer_ids + [50], is_finished=False) == answer_ids

    template_empty = _build_template(version, tokenizer, template_name='yi_coder', suffix=[])
    assert template_empty.decode_generate_ids(answer_ids, is_finished=True) == 'It is Paris.'


@pytest.mark.parametrize('version', ['v4', 'v5'])
def test_response_prefix_preserved_with_multitoken_suffix(version):
    tokenizer = _build_bpe_tokenizer(merge_dot_lt=True)
    template = _build_template(version, tokenizer, template_name='yi_coder', thinking_prefix='<think>\n')
    ids = tokenizer.encode('It is Paris.<|im_end|>', add_special_tokens=False)
    assert template.decode_generate_ids(ids, is_finished=True, first_token=True) == '<think>\nIt is Paris.'


@pytest.mark.parametrize('version', ['v4', 'v5'])
@pytest.mark.parametrize('text,expected', [
    ('It is Paris.<|im_end|>', 'It is Paris.'),
    ('Hello\n<|im_end|>', 'Hello\n'),
    ('It is <3 Paris.<|im_end|>', 'It is <3 Paris.'),
    ('Hello\n<div><|im_end|>', 'Hello\n<div>'),
])
def test_infer_streamer_multitoken_suffix_and_boundary_merge(version, text, expected):
    tokenizer = _build_bpe_tokenizer(merge_dot_lt=True)
    template = _build_template(version, tokenizer, template_name='yi_coder')
    if '\n<' in text:
        assert 'Ċ<' in tokenizer.tokenize(text)
    ids = tokenizer.encode(text, add_special_tokens=False)

    streamer = InferStreamer(template)
    chunks = [streamer.get_printable_text([], False)]
    for step in range(1, len(ids) + 1):
        is_finished = step == len(ids)
        chunks.append(streamer.get_printable_text(ids[:step], is_finished))

    assert ''.join(chunks) == expected
    assert '<|im_end' not in ''.join(chunks)


@pytest.mark.parametrize('version', ['v4', 'v5'])
@pytest.mark.parametrize('text,expected', [
    ('Hello\n<|im_end|>\n[SEP]', 'Hello\n'),
    ('Hello\n<|im_end|>\nWorld<|im_end|>\n[SEP]', 'Hello\n<|im_end|>\nWorld'),
])
def test_infer_streamer_newline_ending_held_back_stop_prefix(version, text, expected):
    """Compound suffixes containing '\\n' (e.g. internlm2_reward / v5 phi3) must not flush cache_idx early."""
    tokenizer = _build_bpe_tokenizer()
    template = _build_template(version, tokenizer, template_name='yi_coder', suffix=['<|im_end|>\n[SEP]'])
    ids = tokenizer.encode(text, add_special_tokens=False)

    streamer = InferStreamer(template)
    chunks = [streamer.get_printable_text([], False)]
    for step in range(1, len(ids) + 1):
        chunks.append(streamer.get_printable_text(ids[:step], step == len(ids)))

    assert ''.join(chunks) == expected


@pytest.mark.parametrize('version', ['v4', 'v5'])
def test_infer_streamer_list_int_newline_stop_prefix(version):
    tokenizer = _build_bpe_tokenizer()
    nl_id = tokenizer.encode('\n', add_special_tokens=False)[0]
    sep_id = tokenizer.encode('[SEP]', add_special_tokens=False)[0]
    template = _build_template(version, tokenizer, template_name='yi_coder', suffix=[[nl_id, sep_id]])

    for raw_ids, expected in [
        (tokenizer.encode('Hello\n', add_special_tokens=False) + [nl_id, sep_id], 'Hello\n'),
        (tokenizer.encode('Hello\n\nWorld', add_special_tokens=False), 'Hello\n\nWorld'),
    ]:
        streamer = InferStreamer(template)
        chunks = [streamer.get_printable_text([], False)]
        for step in range(1, len(raw_ids) + 1):
            chunks.append(streamer.get_printable_text(raw_ids[:step], step == len(raw_ids)))
        assert ''.join(chunks) == expected


@pytest.mark.parametrize('version', ['v4', 'v5'])
def test_multibyte_utf8_stop_marker_midstream_no_ufffd_leak(version):
    """Split multi-byte UTF-8 stop markers (e.g. hy_v3_preview '<｜hy_eos｜>') must not leak U+FFFD mid-stream."""
    byte_alphabet = pre_tokenizers.ByteLevel.alphabet()
    vocab = {'<unk>': 0, '<s>': 1, '</s>': 2, '<pad>': 3}
    for ch in byte_alphabet:
        if ch not in vocab:
            vocab[ch] = len(vocab)
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token='<unk>'))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token='<unk>',
        bos_token='<s>',
        eos_token='</s>',
        pad_token='<pad>',
    )
    template = _build_template(version, tokenizer, template_name='yi_coder', suffix=['<｜hy_eos｜>'])

    answer = 'It is Paris.'
    ids = tokenizer.encode(answer + '<｜hy_eos｜>', add_special_tokens=False)
    answer_len = len(tokenizer.encode(answer, add_special_tokens=False))
    # Verify individual byte tokens actually produce U+FFFD mid-character before the stop completes.
    assert '\ufffd' in tokenizer.decode(ids[:answer_len + 2])

    for step in range(answer_len, len(ids)):
        mid = template.decode_generate_ids(ids[:step], is_finished=False)
        assert mid == answer
        assert '\ufffd' not in mid
        if version == 'v5':
            from twinkle.template.contract import DecodeContext

            from swift.dev.template.output import OutputCodec
            assert OutputCodec().decode(template, ids[:step], DecodeContext(is_finished=False)).content == answer

    assert template.decode_generate_ids(ids, is_finished=True) == answer

    # Streaming via InferStreamer must emit the exact answer without leaking partial markers,
    # and false-alarm non-ASCII text after '<' (e.g. '<巴') must survive intact.
    for text, expected in [
        (answer + '<｜hy_eos｜>', answer),
        ('It is <巴.<｜hy_eos｜>', 'It is <巴.'),
    ]:
        seq_ids = tokenizer.encode(text, add_special_tokens=False)
        streamer = InferStreamer(template)
        chunks = [streamer.get_printable_text([], False)]
        for step in range(1, len(seq_ids) + 1):
            chunks.append(streamer.get_printable_text(seq_ids[:step], step == len(seq_ids)))
        assert ''.join(chunks) == expected


@pytest.mark.parametrize('version', ['v4', 'v5'])
def test_direct_skip_stop_tokens_unmerged_multitoken_and_sp_space_guard(version):
    # Direct skip_stop_tokens strips exact unmerged multi-token suffix_stop when finished.
    tokenizer = _build_bpe_tokenizer(merge_dot_lt=False)
    template = _build_template(version, tokenizer, template_name='yi_coder')
    answer_ids = tokenizer.encode('It is Paris.', add_special_tokens=False)
    stop_ids = tokenizer.encode('<|im_end|>', add_special_tokens=False)
    assert len(stop_ids) == 6
    assert template.skip_stop_tokens(answer_ids + stop_ids, is_finished=True) == answer_ids

    # SentencePiece-like tokenizer where encode('<|im_end|>') prepends dummy space token 29871:
    # must NOT strip a real preceding space token in 'It is Paris <|im_end|>'.
    class _SentencePieceMultiTokTokenizer:
        eos_token = '</s>'
        eos_token_id = 2
        unk_token = '<unk>'
        unk_token_id = 0

        def convert_tokens_to_ids(self, token):
            return {'</s>': 2, '<unk>': 0}.get(token, 0)

        def encode(self, text, add_special_tokens=False):
            if text == '<|im_end|>':
                return [29871, 7, 8, 9, 13, 11, 12]
            return [10]

        def decode(self, ids, **kwargs):
            mapping = {10: 'It is Paris', 29871: ' ', 7: '<', 8: '|', 9: 'im', 13: '_', 11: 'end', 12: '|>', 2: '</s>'}
            return ''.join(mapping[i] for i in ids)

    sp_tok = _SentencePieceMultiTokTokenizer()
    sp_template = _build_template(version, sp_tok, template_name='yi_coder')
    sp_ids = [10, 29871, 7, 8, 9, 13, 11, 12]
    assert sp_template.skip_stop_tokens(sp_ids, is_finished=True) == sp_ids
    assert sp_template.decode_generate_ids(sp_ids, is_finished=True) == 'It is Paris '


@pytest.mark.parametrize('merge_dot_lt', [False, True], ids=['yi_coder_6tok', 'tinyllama_merged_dot_lt'])
@pytest.mark.parametrize('stream', [False, True], ids=['full', 'stream'])
def test_transformers_engine_multitoken_suffix_e2e(merge_dot_lt, stream):
    tokenizer = _build_bpe_tokenizer(merge_dot_lt=merge_dot_lt)
    template = _build_template('v4', tokenizer, template_name='yi_coder')
    target_ids = tokenizer.encode('It is Paris.<|im_end|>', add_special_tokens=False)

    config = LlamaConfig(
        vocab_size=len(tokenizer),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        eos_token_id=tokenizer.eos_token_id,
        bos_token_id=tokenizer.bos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    model = _ScriptedCausalLM(config, target_ids + [tokenizer.eos_token_id])
    model.generation_config = GenerationConfig(
        eos_token_id=tokenizer.eos_token_id,
        bos_token_id=tokenizer.bos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    model.model_info = SimpleNamespace(model_name='scripted-yi-coder', task_type='causal_lm', is_multimodal=False)
    model.model_meta = SimpleNamespace(is_multimodal=False)
    template.model_meta = model.model_meta

    engine = TransformersEngine(model, template=template)
    request = InferRequest(messages=[{'role': 'user', 'content': 'capital of France?'}])
    request_config = RequestConfig(max_tokens=24, temperature=0, stream=stream)

    if not stream:
        resp = engine.infer([request], request_config, use_tqdm=False)[0].choices[0]
        assert resp.message.content == 'It is Paris.'
        assert resp.finish_reason == 'stop'
    else:
        gen = engine.infer([request], request_config, use_tqdm=False)[0]
        content = ''
        finish_reason = None
        for chunk in gen:
            if chunk is None:
                continue
            choice = chunk.choices[0]
            if choice.delta.content:
                content += choice.delta.content
            if choice.finish_reason is not None:
                finish_reason = choice.finish_reason
        assert content == 'It is Paris.'
        assert finish_reason == 'stop'
