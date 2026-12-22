# Copyright (c) ModelScope Contributors. All rights reserved.
"""Phase 1 unit tests for v5 native decision packing (padding_free):
G1: Declarative fail-closed gates (config validation + template/runtime fallbacks).
G2: Dual collate metadata contract (DecisionBatchMixin._post_collate & Template._decision_data_collator).
G3: RecordLayout primitives and zero-unpack parity / cross-record isolation for Phase 1 heads.
"""
from __future__ import annotations

import pytest
import torch
from types import SimpleNamespace

from swift.dev.config import DatasetConfig, ModelConfig, TemplateConfig
from swift.dev.config.validate import _check_decision_packing
from swift.dev.metric.decision import DecisionEvalLossMetric
from swift.dev.model.decision_head import (ClefJointSchemaHead, JevVerbalizerHead, KevPointerHead, RecordLayout,
                                           StartLuxInstantHead, StartLuxLetterHead)
from swift.dev.model.loader import MODEL_MAPPING
from swift.dev.model.loader.decision import KevLoader, ScoringLoader
from swift.dev.template.families.decision import (ClefTemplate, D3Template, GenericDecisionTemplate, H2OTemplate,
                                                  JevTemplate, KevTemplate, LayaTemplate, OmniJevTemplate,
                                                  StartLuxTemplate, Thx02Template)
from swift.dev.template.inputs import StdTemplateInputs
from swift.dev.template.meta import TemplateMeta

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 2
    unk_token_id = 1
    bos_token_id = None
    pad_token = '<|pad|>'
    eos_token = '<|endoftext|>'
    unk_token = '<|unk|>'
    bos_token = None
    padding_side = 'right'
    model_max_length = 4096
    chat_template = None
    added_tokens_decoder = {}

    def __init__(self, *, is_multimodal: bool = False):
        self.model_info = SimpleNamespace(
            config=SimpleNamespace(), task_type='decision', max_model_len=4096, model_dir=None)
        self.model_meta = SimpleNamespace(is_multimodal=is_multimodal)

    def __call__(self, text, **kwargs):
        return {'input_ids': [10, 11, 12]}

    def encode(self, text, add_special_tokens=False):
        return [10, 11]

    def convert_tokens_to_ids(self, token):
        return 10


def _make_template(template_cls, *, padding_free: bool = False, padding_side: str = 'right', is_training: bool = True):
    meta = TemplateMeta(
        template_type='test_decision',
        prefix=[],
        prompt=['{{QUERY}}'],
        chat_sep=None,
        template_cls=template_cls,
        default_system=None,
    )
    is_mm = issubclass(template_cls,
                       (JevTemplate, ClefTemplate, OmniJevTemplate, Thx02Template, StartLuxTemplate, D3Template))
    tok = _FakeTokenizer(is_multimodal=is_mm)
    tpl = template_cls(
        processor=tok,
        template_meta=meta,
        padding_side=padding_side,
        padding_free=padding_free,
        task_type='decision',
        media_types=frozenset(),
    )
    tpl.set_mode('train' if is_training else 'transformers')
    return tpl


def _build_padded_tensor(records: list[torch.Tensor], *, left_padding: bool, pad_value: float = 0.0) -> torch.Tensor:
    max_len = max(r.shape[0] for r in records)
    tail_shape = records[0].shape[1:]
    out = torch.full((len(records), max_len, *tail_shape), pad_value, dtype=records[0].dtype)
    for i, rec in enumerate(records):
        length = rec.shape[0]
        if left_padding:
            out[i, max_len - length:] = rec
        else:
            out[i, :length] = rec
    return out


def _build_packed_tensor(records: list[torch.Tensor], *, trailing_pad: int = 0, pad_value: float = 0.0) -> torch.Tensor:
    cat = torch.cat(records, dim=0)
    if trailing_pad > 0:
        pad = torch.full((trailing_pad, *cat.shape[1:]), pad_value, dtype=cat.dtype)
        cat = torch.cat([cat, pad], dim=0)
    return cat.unsqueeze(0)


# ---------------------------------------------------------------------------
# G1: Declarative fail-closed gates
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('model_type', ['omnijev', 'laya', 'thx02', 'h2o', 'd3', 'startlux_instant'])
@pytest.mark.parametrize('flag', ['packing', 'padding_free'])
def test_g1_unsupported_families_rejected_at_config_validation(model_type, flag):
    model_cfg = ModelConfig(model='dummy', model_type=model_type, task_type='decision', attn_impl='flash_attention_2')
    tpl_cfg = TemplateConfig(padding_free=(flag == 'padding_free'))
    ds_cfg = DatasetConfig(dataset=['d'], packing=(flag == 'packing'))
    with pytest.raises(ValueError):
        _check_decision_packing(model_cfg, tpl_cfg, ds_cfg, is_megatron=False)


def test_g1_template_override_cannot_enable_omnijev_packing():
    model = ModelConfig(model='dummy', model_type='omnijev', task_type='decision', attn_impl='flash_attention_2')
    with pytest.raises(ValueError, match='omnijev.*does not support packing'):
        _check_decision_packing(model, TemplateConfig(template='jev'), DatasetConfig(packing=True), is_megatron=False)


@pytest.mark.parametrize('model_type', ['generic_decision', 'jev', 'startlux', 'clef', 'kev'])
def test_g1_phase1_allowed_families_pass_config_validation(model_type, monkeypatch):
    monkeypatch.setenv('KEV_BRANCH', '0')
    model_cfg = ModelConfig(model='dummy', model_type=model_type, task_type='decision', attn_impl='flash_attention_2')
    tpl_cfg = TemplateConfig(padding_free=True)
    ds_cfg = DatasetConfig(dataset=['d'], packing=True)
    _check_decision_packing(model_cfg, tpl_cfg, ds_cfg, is_megatron=False)


def test_g1_kev_branch_conflict_config_and_runtime(monkeypatch):
    monkeypatch.setenv('KEV_BRANCH', '1')
    model_cfg = ModelConfig(model='dummy', model_type='kev', task_type='decision', attn_impl='flash_attention_2')
    tpl_cfg = TemplateConfig(padding_free=True)
    ds_cfg = DatasetConfig(dataset=['d'], packing=True)
    with pytest.raises(ValueError, match='KEV_BRANCH'):
        _check_decision_packing(model_cfg, tpl_cfg, ds_cfg, is_megatron=False)

    head = KevPointerHead(hidden_size=16, pointer_dim=8)
    meta = {
        'n_options': [2],
        'kinds': [0],
        'counts': [1],
        'record_index': [0],
        'decide_idx': [4],
        'opt_idx': [[1, 3]],
        'packed_lengths': [5],
    }
    with pytest.raises(ValueError, match='KEV_BRANCH'):
        KevLoader._kev_forward(
            None,
            head=head,
            origin_forward=lambda *a, **k: None,
            backbone_model=None,
            input_ids=torch.ones((1, 5), dtype=torch.long),
            decision_meta=meta,
        )


def test_g1_decision_packing_rejects_megatron_and_sequence_parallel():
    model_cfg = ModelConfig(model='dummy', model_type='jev', task_type='decision', attn_impl='flash_attention_2')
    ds_cfg = DatasetConfig(dataset=['d'], packing=True)
    with pytest.raises(ValueError, match='Megatron'):
        _check_decision_packing(model_cfg, TemplateConfig(padding_free=True), ds_cfg, is_megatron=True)
    with pytest.raises(ValueError, match='sequence_parallel_size'):
        _check_decision_packing(
            model_cfg, TemplateConfig(padding_free=True, sequence_parallel_size=2), ds_cfg, is_megatron=False)


def test_g1_dynamic_external_scoring_loader_declarative_hooks(monkeypatch):
    called = []

    class _ExternalBidirLoader(ScoringLoader):
        model_type = 'ext_bidir_test'
        template = 'startlux'
        packing_attn_impls = ('flash_attention_2', )

        @classmethod
        def validate_packing_config(cls, model_config, template_config, dataset_config) -> None:
            called.append(model_config.attn_impl)
            if template_config.max_length == 13:
                raise ValueError('custom external packing rejection')

    monkeypatch.setitem(MODEL_MAPPING, 'ext_bidir_test', _ExternalBidirLoader)
    ds_cfg = DatasetConfig(dataset=['d'], packing=True)

    for bad_attn in (None, 'sdpa', 'flash_attention_3'):
        with pytest.raises(ValueError, match='flash_attention_2'):
            _check_decision_packing(
                ModelConfig(model='dummy', model_type='ext_bidir_test', task_type='decision', attn_impl=bad_attn),
                TemplateConfig(padding_free=True),
                ds_cfg,
                is_megatron=False,
            )

    for ok_attn in ('flash_attention_2', 'flash_attn'):
        _check_decision_packing(
            ModelConfig(model='dummy', model_type='ext_bidir_test', task_type='decision', attn_impl=ok_attn),
            TemplateConfig(padding_free=True),
            ds_cfg,
            is_megatron=False,
        )
    assert called == ['flash_attention_2', 'flash_attn']

    with pytest.raises(ValueError, match='custom external packing rejection'):
        _check_decision_packing(
            ModelConfig(
                model='dummy', model_type='ext_bidir_test', task_type='decision', attn_impl='flash_attention_2'),
            TemplateConfig(padding_free=True, max_length=13),
            ds_cfg,
            is_megatron=False,
        )


def test_g1_packing_resolves_loader_source_and_checkpoint(tmp_path):
    plugin = tmp_path / 'decision_plugin.py'
    plugin.write_text(
        'from swift.dev.model.loader.decision import ScoringLoader\n'
        'class ExternalLoader(ScoringLoader):\n'
        '    packing_attn_impls = ("flash_attention_2",)\n',
        encoding='utf-8')
    config = ModelConfig(model='dummy', model_type=str(plugin), task_type='decision', attn_impl='flash_attention_3')
    with pytest.raises(ValueError, match='flash_attention_2'):
        _check_decision_packing(config, TemplateConfig(padding_free=True), DatasetConfig(), False)

    (tmp_path / 'args.json').write_text('{"model_type": "startlux_instant"}', encoding='utf-8')
    config = ModelConfig(model=str(tmp_path), task_type='decision', attn_impl='flash_attention_2')
    with pytest.raises(ValueError, match='StartLux Instant'):
        _check_decision_packing(config, TemplateConfig(padding_free=True), DatasetConfig(), False)


def test_g1_non_decision_task_untouched_by_decision_packing_check():
    model_cfg = ModelConfig(model='dummy', task_type='causal_lm', attn_impl='sdpa')
    _check_decision_packing(
        model_cfg, TemplateConfig(padding_free=True), DatasetConfig(dataset=['d'], packing=True), is_megatron=True)


@pytest.mark.parametrize('template_cls', [OmniJevTemplate, LayaTemplate, Thx02Template, H2OTemplate, D3Template])
def test_g1_decision_template_fail_closed_init_and_runtime(template_cls):
    assert template_cls.support_padding_free is False
    with pytest.raises(NotImplementedError):
        _make_template(template_cls, padding_free=True)

    # Even if mutated post-init (e.g. PackingDataset), _preprocess_inputs and _post_collate still fail closed.
    tpl = _make_template(template_cls, padding_free=False)
    tpl.padding_free = True
    inputs = StdTemplateInputs(messages=[{'role': 'user', 'content': 'hello'}])
    with pytest.raises(NotImplementedError):
        tpl._preprocess_inputs(inputs)
    with pytest.raises(NotImplementedError):
        tpl._post_collate({'decision_metas': [{'n_options': [2], 'kinds': [0]}], 'decision_seq_lens': [4]})


def test_g1_startlux_instant_head_runtime_rejects_packed():
    head = StartLuxInstantHead(
        bias=[0.0] * 26,
        verbalizer_ids=list(range(10, 36)),
        ranges={
            'noul': (0, 2),
            'score': (0, 10),
            'choice': (0, 26)
        },
        temperatures={
            'noul': 1.0,
            'score': 1.0,
            'choice': 1.0
        },
        head_temperature=1.0,
    )
    lm_logits = torch.randn(1, 5, 64)
    meta = {
        'record_index': [0],
        'n_options': [2],
        'kinds': [0],
        'counts': [1],
        'max_opt': 2,
        'packed_lengths': [5],
    }
    with pytest.raises(ValueError, match='StartLux Instant'):
        head(None, lm_logits, meta)


@pytest.mark.parametrize('template_cls', [
    GenericDecisionTemplate,
    JevTemplate,
    StartLuxTemplate,
    ClefTemplate,
    KevTemplate,
])
def test_g1_phase1_templates_opt_in_text_only_and_reject_multimodal_packing(template_cls, tmp_path):
    assert template_cls.support_padding_free is True
    assert template_cls.support_multimodal_padding_free is False
    tpl = _make_template(template_cls, padding_free=True)

    mm_inputs = StdTemplateInputs(messages=[{'role': 'user', 'content': 'hello'}], images=['dummy.png'])
    with pytest.raises(ValueError, match='multimodal'):
        tpl._preprocess_inputs(mm_inputs)

    if tpl.model_meta.is_multimodal:
        from PIL import Image

        img_file = tmp_path / 'inline.png'
        Image.new('RGB', (4, 4)).save(img_file)
        tag_inputs = StdTemplateInputs(messages=[{'role': 'user', 'content': f'<img>{img_file}</img> hi'}])
        with pytest.raises(ValueError, match='multimodal'):
            tpl._preprocess_inputs(tag_inputs)


# ---------------------------------------------------------------------------
# G2: Dual collate contract
# ---------------------------------------------------------------------------


def _sample_rows():
    return [
        {
            'input_ids': [10, 11, 12, 13, 14],
            'length': 5,
            'decision_meta': {
                'n_options': [2, 3],
                'kinds': [0, 1],
                'question_spans': [(0, 2), (2, 3)],
                'option_spans': [[(3, 4), (4, 5)], [(1, 2), (2, 3), (3, 4)]],
            },
            'target_probs': [[0.2, 0.8], [0.1, 0.3, 0.6]],
        },
        {
            'input_ids': [20, 21, 22],
            'length': 3,
            'decision_meta': {
                'n_options': [],
                'kinds': [],
                'question_spans': [],
                'option_spans': [],
            },
            'target_probs': [],
        },
        {
            'input_ids': [30, 31, 32, 33, 34, 35, 36],
            'length': 7,
            'decision_meta': {
                'n_options': [2],
                'kinds': [2],
                'question_spans': [(1, 3)],
                'option_spans': [[(3, 5), (5, 7)]],
            },
            'target_probs': [[0.7, 0.3]],
        },
    ]


@pytest.mark.parametrize('legacy', [False, True])
def test_g1_pre_encoded_media_rejected_before_packing(legacy):
    tpl = _make_template(StartLuxTemplate, padding_free=True)
    rows = _sample_rows()
    rows[-1].update(pixel_values=torch.ones(4, 8), image_grid_thw=torch.tensor([[1, 2, 2]]))
    with pytest.raises(ValueError, match='multimodal'):
        if legacy:
            tpl.data_collator(rows)
        else:
            tpl.collate_media([tpl.pop_media(row) for row in rows])


@pytest.mark.parametrize('padding_free', [True, False])
@pytest.mark.parametrize('padding_side', ['right', 'left'])
def test_g2_dual_collate_paths_contract(padding_free, padding_side):
    tpl = _make_template(GenericDecisionTemplate, padding_free=padding_free, padding_side=padding_side)

    # Path 1: DecisionBatchMixin._post_collate (simulating InputProcessor)
    rows1 = _sample_rows()
    medias = []
    for row in rows1:
        media = {'decision_meta': row.pop('decision_meta'), 'target_probs': row.pop('target_probs')}
        tpl._prepare_media_row(row, media)
        medias.append(media)
    collated_media = tpl.collate_media(medias)
    if padding_free:
        collated_media['input_ids'] = torch.tensor([[t for r in rows1 for t in r['input_ids']]], dtype=torch.long)
        # Deliberately attach a 2D all-ones mask to prove _post_collate ignores it under padding_free.
        collated_media['attention_mask'] = torch.ones_like(collated_media['input_ids'])
    else:
        max_l = max(len(r['input_ids']) for r in rows1)
        mask = torch.zeros((len(rows1), max_l), dtype=torch.long)
        for i, r in enumerate(rows1):
            if padding_side == 'left':
                mask[i, max_l - len(r['input_ids']):] = 1
            else:
                mask[i, :len(r['input_ids'])] = 1
        collated_media['attention_mask'] = mask
    out_mixin = tpl._post_collate(collated_media)

    # Path 2: Template._decision_data_collator
    rows2 = _sample_rows()
    out_legacy = tpl._decision_data_collator(rows2)

    for out in (out_mixin, out_legacy):
        meta = out['decision_meta']
        assert meta['counts'] == [2, 0, 1]
        assert meta['record_index'] == [0, 0, 2]
        assert meta['n_options'] == [2, 3, 2]
        assert meta['kinds'] == [0, 1, 2]
        assert meta['max_opt'] == 3
        assert meta['seq_lens'] == [5, 3, 7]
        assert torch.allclose(
            out['labels'],
            torch.tensor([[0.2, 0.8, 0.0], [0.1, 0.3, 0.6], [0.7, 0.3, 0.0]], dtype=torch.float32),
        )
        if padding_free:
            assert meta['packed_lengths'] == [5, 3, 7]
            assert meta['left_padding'] is False
        else:
            assert 'packed_lengths' not in meta
            assert meta['left_padding'] is (padding_side == 'left')

    if padding_free:
        assert tuple(out_legacy['input_ids'].shape) == (1, 15)
        assert out_legacy['position_ids'].flatten().tolist() == [0, 1, 2, 3, 4, 0, 1, 2, 0, 1, 2, 3, 4, 5, 6]

        if padding_side == 'left':
            with pytest.raises(ValueError, match='right padding'):
                tpl._decision_data_collator(_sample_rows(), padding_to=20)

        # Qwen3.5 decision templates emit list-form mm_token_type_ids after normalize_token_fields;
        # packing_row must coerce list inputs to int64 tensors before torch.cat (including empty lists).
        rows_mm = _sample_rows()
        rows_mm[0]['mm_token_type_ids'] = [0] * rows_mm[0]['length']
        rows_mm[1]['mm_token_type_ids'] = []
        rows_mm[2]['mm_token_type_ids'] = [0] * rows_mm[2]['length']
        out_mm = tpl._decision_data_collator(rows_mm)
        assert out_mm['mm_token_type_ids'].dtype == torch.long
        assert torch.equal(out_mm['mm_token_type_ids'], torch.zeros_like(out_mm['input_ids']))


def test_g2_packed_tensor_rows():
    tpl = _make_template(GenericDecisionTemplate, padding_free=True)
    rows = _sample_rows()
    for row in rows:
        row['input_ids'] = torch.tensor(row['input_ids'])
        row['position_ids'] = torch.arange(row['length'])
    result = tpl.data_collator(rows)
    assert result['input_ids'].tolist() == [[10, 11, 12, 13, 14, 20, 21, 22, 30, 31, 32, 33, 34, 35, 36]]
    assert result['position_ids'].tolist() == [[0, 1, 2, 3, 4, 0, 1, 2, 0, 1, 2, 3, 4, 5, 6]]


# ---------------------------------------------------------------------------
# G3: RecordLayout & Head zero-unpack parity / isolation
# ---------------------------------------------------------------------------


def test_g3_record_layout_primitives_and_bounds():
    device = torch.device('cpu')
    # Packed with trailing alignment padding (sum=15, seq_len=18).
    layout = RecordLayout.from_meta({'packed_lengths': [5, 3, 7]}, batch_size=1, seq_len=18, device=device)
    assert layout.is_packed is True
    assert layout.num_records == 3
    assert layout.offsets == (0, 5, 8)
    rows, cols = layout.last_positions([0, 2])
    assert rows.tolist() == [0, 0]
    assert cols.tolist() == [4, 14]
    flat = layout.flat_relative_indices([0, 1, 2], [4, 0, 6])
    assert flat.tolist() == [4, 5, 14]

    # Boundary violations must fail loudly.
    with pytest.raises(ValueError):
        RecordLayout.from_meta({'packed_lengths': [5, 3]}, batch_size=2, seq_len=8, device=device)
    with pytest.raises(ValueError):
        RecordLayout.from_meta({'packed_lengths': [5, 4]}, batch_size=1, seq_len=8, device=device)
    with pytest.raises(ValueError):
        RecordLayout.from_meta({'packed_lengths': [5, 0]}, batch_size=1, seq_len=8, device=device)
    with pytest.raises(ValueError, match='left_padding'):
        RecordLayout.from_meta({'packed_lengths': [5, 3], 'left_padding': True}, batch_size=1, seq_len=8, device=device)
    with pytest.raises(ValueError, match='positive'):
        RecordLayout.from_meta({}, batch_size=1, seq_len=0, device=device)
    with pytest.raises(ValueError, match='does not match layout'):
        list(layout.iter_record_slices(torch.zeros(18)))
    with pytest.raises(ValueError):
        layout.relative_positions([0], [5])  # 5 would bleed into record 1
    with pytest.raises(ValueError):
        layout.relative_positions([1], [-1])
    with pytest.raises(ValueError):
        layout.last_positions([3])


@pytest.mark.parametrize('head_cls', [JevVerbalizerHead, StartLuxLetterHead])
def test_g3_verbalizer_heads_packed_vs_padded_parity(head_cls):
    torch.manual_seed(0)
    vocab = 64
    if head_cls is JevVerbalizerHead:
        head = JevVerbalizerHead(
            bias=[0.1 * i for i in range(24)],
            verbalizer_ids=list(range(10, 34)),
            ranges={
                'noul': (0, 2),
                'score': (2, 8),
                'choice': (8, 24)
            },
            temperatures={
                'noul': 1.2,
                'score': 0.9,
                'choice': 1.1
            },
            head_temperature=1.05,
        )
    else:
        head = StartLuxLetterHead(
            bias=[0.05 * i for i in range(26)],
            verbalizer_ids=list(range(10, 36)),
            ranges={
                'noul': (0, 2),
                'score': (0, 10),
                'choice': (0, 26)
            },
            temperatures={
                'noul': 1.1,
                'score': 0.8,
                'choice': 1.3
            },
            head_temperature=1.0,
        )
    head.eval()

    lengths = [5, 3, 7]
    rec_logits = [torch.randn(seq_len, vocab) for seq_len in lengths]
    base_meta = {
        'record_index': [0, 2],
        'n_options': [2, 4],
        'kinds': [0, 1],
        'counts': [1, 0, 1],
        'max_opt': 4,
    }

    packed_out = head(
        None,
        _build_packed_tensor(rec_logits, trailing_pad=3),
        {
            **base_meta, 'packed_lengths': lengths,
            'seq_lens': lengths,
            'left_padding': False
        },
    )
    for left_padding in (False, True):
        padded_out = head(
            None,
            _build_padded_tensor(rec_logits, left_padding=left_padding),
            {
                **base_meta, 'seq_lens': lengths,
                'left_padding': left_padding
            },
        )
        assert torch.equal(packed_out.option_mask, padded_out.option_mask)
        assert torch.equal(packed_out.kinds, padded_out.kinds)
        assert torch.equal(packed_out.counts, padded_out.counts)
        valid = packed_out.option_mask
        assert torch.allclose(packed_out.logits[valid], padded_out.logits[valid], atol=1e-5)


@pytest.mark.parametrize('clef_batched', ['0', '1'])
def test_g3_clef_head_packed_parity_isolation_and_bounds(monkeypatch, clef_batched):
    monkeypatch.setenv('SWIFT_CLEF_BATCHED', clef_batched)
    torch.manual_seed(1)
    hidden_size, vocab = 32, 64
    head = ClefJointSchemaHead(hidden_size=hidden_size, width=16, routing_layers=1, layers=1, heads=2, feedforward=32)
    head.set_output_embeddings(torch.nn.Embedding(vocab, hidden_size))
    head.eval()

    lengths = [9, 4, 11]
    rec_hidden = [torch.randn(seq_len, hidden_size) for seq_len in lengths]
    rec_ids = [torch.randint(0, vocab, (seq_len, ), dtype=torch.long) for seq_len in lengths]
    base_meta = {
        'record_index': [0, 0, 2],
        'n_options': [2, 3, 2],
        'kinds': [0, 1, 2],
        'counts': [2, 0, 1],
        'max_opt': 3,
        'question_spans': [(1, 3), (3, 5), (1, 4)],
        'option_spans': [[(5, 7), (7, 9)], [(5, 6), (6, 7), (7, 8)], [(4, 7), (7, 10)]],
    }

    packed_hidden = _build_packed_tensor(rec_hidden, trailing_pad=2)
    packed_ids = _build_packed_tensor(rec_ids, trailing_pad=2, pad_value=0)
    packed_meta = {
        **base_meta,
        'packed_lengths': lengths,
        'seq_lens': lengths,
        'left_padding': False,
        'input_ids': packed_ids,
    }
    packed_out = head(packed_hidden, None, packed_meta)

    for left_padding in (False, True):
        padded_hidden = _build_padded_tensor(rec_hidden, left_padding=left_padding)
        padded_ids = _build_padded_tensor(rec_ids, left_padding=left_padding, pad_value=0)
        padded_out = head(
            padded_hidden,
            None,
            {
                **base_meta, 'seq_lens': lengths,
                'left_padding': left_padding,
                'input_ids': padded_ids
            },
        )
        assert torch.equal(packed_out.option_mask, padded_out.option_mask)
        valid = packed_out.option_mask
        assert torch.allclose(packed_out.logits[valid], padded_out.logits[valid], atol=1e-5)

    # Replace record 0 with a signal that survives LayerNorm.
    perturbed_hidden = packed_hidden.clone()
    perturbed_hidden[0, :lengths[0]] = torch.randn_like(rec_hidden[0])
    perturbed_out = head(perturbed_hidden, None, packed_meta)
    assert not torch.allclose(packed_out.logits[:2], perturbed_out.logits[:2])
    assert torch.equal(packed_out.logits[2], perturbed_out.logits[2])

    # Span crossing record boundary must fail loudly (question and option spans).
    bad_meta = {**packed_meta, 'question_spans': [(1, 10), (3, 5), (1, 4)]}
    with pytest.raises(ValueError, match='out of range'):
        head(packed_hidden, None, bad_meta)
    bad_opt_meta = {**packed_meta, 'option_spans': [[(5, 7), (7, 10)], [(5, 6), (6, 7), (7, 8)], [(4, 7), (7, 10)]]}
    with pytest.raises(ValueError, match='out of range'):
        head(packed_hidden, None, bad_opt_meta)

    # 1D packed input_ids tensor is normalized; truncated input_ids fails loudly instead of NaN.
    out_1d_ids = head(packed_hidden, None, {**packed_meta, 'input_ids': packed_ids[0]})
    assert torch.allclose(
        out_1d_ids.logits[packed_out.option_mask], packed_out.logits[packed_out.option_mask], atol=1e-5)
    with pytest.raises(ValueError, match='does not match layout'):
        head(packed_hidden, None, {**packed_meta, 'input_ids': packed_ids[:, :-4]})


def test_g3_clef_head_batched_guard_dense_records(monkeypatch):
    """Dense records (every record has >=1 question) hit _forward_batched on padded inputs,
    and must still bypass _forward_batched under packing (reverse-verifying `not layout.is_packed`)."""
    monkeypatch.setenv('SWIFT_CLEF_BATCHED', '1')
    torch.manual_seed(11)
    hidden_size, vocab = 32, 64
    head = ClefJointSchemaHead(hidden_size=hidden_size, width=16, routing_layers=1, layers=1, heads=2, feedforward=32)
    head.set_output_embeddings(torch.nn.Embedding(vocab, hidden_size))
    head.eval()

    lengths = [9, 8, 11]
    rec_hidden = [torch.randn(seq_len, hidden_size) for seq_len in lengths]
    rec_ids = [torch.randint(0, vocab, (seq_len, ), dtype=torch.long) for seq_len in lengths]
    base_meta = {
        'record_index': [0, 0, 1, 2],
        'n_options': [2, 2, 2, 2],
        'kinds': [0, 1, 0, 2],
        'counts': [2, 1, 1],
        'max_opt': 2,
        'question_spans': [(1, 3), (3, 5), (1, 3), (1, 4)],
        'option_spans': [[(5, 7), (7, 9)], [(5, 7), (7, 9)], [(3, 5), (5, 7)], [(4, 7), (7, 10)]],
    }

    batched_calls = 0
    orig_batched = head._forward_batched

    def _spy_batched(*args, **kwargs):
        nonlocal batched_calls
        batched_calls += 1
        return orig_batched(*args, **kwargs)

    monkeypatch.setattr(head, '_forward_batched', _spy_batched)

    packed_hidden = _build_packed_tensor(rec_hidden, trailing_pad=2)
    packed_ids = _build_packed_tensor(rec_ids, trailing_pad=2, pad_value=0)
    packed_meta = {
        **base_meta,
        'packed_lengths': lengths,
        'seq_lens': lengths,
        'left_padding': False,
        'input_ids': packed_ids,
    }
    packed_out = head(packed_hidden, None, packed_meta)
    assert batched_calls == 0

    padded_hidden = _build_padded_tensor(rec_hidden, left_padding=False)
    padded_ids = _build_padded_tensor(rec_ids, left_padding=False, pad_value=0)
    padded_out = head(
        padded_hidden,
        None,
        {
            **base_meta, 'seq_lens': lengths,
            'left_padding': False,
            'input_ids': padded_ids
        },
    )
    assert batched_calls == 1
    assert torch.allclose(
        packed_out.logits[packed_out.option_mask], padded_out.logits[padded_out.option_mask], atol=1e-5)


@pytest.mark.parametrize('kev_batched', ['0', '1'])
def test_g3_kev_head_packed_parity_and_bounds(monkeypatch, kev_batched):
    monkeypatch.setenv('SWIFT_KEV_BATCHED', kev_batched)
    torch.manual_seed(2)
    hidden_size = 24
    head = KevPointerHead(hidden_size=hidden_size, pointer_dim=12, temperature=1.25)
    head.eval()

    lengths = [6, 4, 8]
    rec_hidden = [torch.randn(seq_len, hidden_size) for seq_len in lengths]
    base_meta = {
        'record_index': [0, 2],
        'n_options': [2, 3],
        'kinds': [0, 1],
        'counts': [1, 0, 1],
        'max_opt': 3,
        'decide_idx': [5, 7],
        'opt_idx': [[2, 4], [1, 3, 6]],
    }

    packed_hidden = _build_packed_tensor(rec_hidden, trailing_pad=3)
    packed_meta = {**base_meta, 'packed_lengths': lengths, 'seq_lens': lengths, 'left_padding': False}
    packed_out = head(packed_hidden, None, packed_meta)

    for left_padding in (False, True):
        padded_hidden = _build_padded_tensor(rec_hidden, left_padding=left_padding)
        padded_out = head(
            padded_hidden,
            None,
            {
                **base_meta, 'seq_lens': lengths,
                'left_padding': left_padding
            },
        )
        assert torch.equal(packed_out.option_mask, padded_out.option_mask)
        valid = packed_out.option_mask
        assert torch.allclose(packed_out.logits[valid], padded_out.logits[valid], atol=1e-5)

    # Index bleeding into next record must fail loudly in both batched and loop paths.
    with pytest.raises(ValueError, match='out of range'):
        head(packed_hidden, None, {**packed_meta, 'decide_idx': [6, 7]})
    with pytest.raises(ValueError, match='out of range'):
        head(packed_hidden, None, {**packed_meta, 'opt_idx': [[2, 6], [1, 3, 6]]})


def test_eval_loss_weights_only_labeled_questions():
    metric = DecisionEvalLossMetric(device_mesh=None, process_group=None)
    metric.accumulate({'labels': torch.tensor([[1., 0.], [0., 0.]])}, {'loss': torch.tensor(3.)})
    metric.accumulate({'labels': torch.tensor([[1., 0.], [0., 1.], [0.5, 0.5]])}, {'loss': torch.tensor(1.)})
    assert float(metric.calculate()['loss']) == pytest.approx(1.5)


def test_g3_temperature_calibration_flattens_packed_eval_batches():
    from swift.dev.callback import TemperatureCalibrationCallback
    from swift.dev.recipe.sft.run_sft import _bind_temperature_calibration

    tpl = _make_template(GenericDecisionTemplate, padding_free=True)
    rows = _sample_rows()
    packed_batches = [[[rows[0], rows[2]]]]  # one packed group of 2 rows

    class _FakeModel:

        def forward_only(self, inputs, micro_batch_size=None, return_logits=True):
            assert micro_batch_size is None
            return {
                'logits': torch.tensor([[0.1, 0.9, float('-inf')], [0.2, 0.3, 0.5], [0.6, 0.4, float('-inf')]]),
                'option_mask': torch.tensor([[True, True, False], [True, True, True], [True, True, False]]),
                'kinds': torch.tensor([0, 1, 2]),
                'counts': torch.tensor([2, 1]),
            }

        def calculate_metric(self, is_training=False):
            raise NotImplementedError

    cb = TemperatureCalibrationCallback()
    handler = SimpleNamespace(callbacks=[cb])
    _bind_temperature_calibration(
        handler,
        tpl,
        _FakeModel(),
        packed_batches,
        lambda batch, micro_batch_size=None: {
            'inputs': batch,
            'micro_batch_size': micro_batch_size
        },
        eval_iters=0)

    collected = list(cb._eval_batches())
    assert len(collected) == 1
    inputs, _ = collected[0]
    assert inputs['decision_meta']['packed_lengths'] == [5, 7]
    assert inputs['decision_meta']['counts'] == [2, 1]
    assert inputs['labels'].shape == (3, 3)
