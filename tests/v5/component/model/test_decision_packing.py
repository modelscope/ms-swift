# Copyright (c) ModelScope Contributors. All rights reserved.
"""Unit tests for v5 native decision packing (padding_free):
G1: Declarative fail-closed gates (config validation + template/runtime fallbacks).
G2: Dual collate metadata contract (DecisionBatchMixin._post_collate & Template._decision_data_collator).
G3: RecordLayout primitives and zero-unpack parity / cross-record isolation for decision heads.
"""
from __future__ import annotations

import pytest
import torch
from transformers import PretrainedConfig
from types import SimpleNamespace

from swift.dev.config import DatasetConfig, ModelConfig, TemplateConfig
from swift.dev.config.validate import _check_decision_packing
from swift.dev.metric.decision import DecisionLossMetric, DecisionScoringMetric
from swift.dev.model.decision_head import (ClefJointSchemaHead, D3ReadoutHead, H2OReadoutHead, JevVerbalizerHead,
                                           KevPointerHead, RecordLayout, StartLuxLetterHead, Thx02ReadoutHead)
from swift.dev.model.loader import MODEL_MAPPING
from swift.dev.model.loader.decision import (D3Loader, KevLoader, ScoringLoader, StartLuxLoader, Thx02Loader,
                                             enable_noncausal_full_attention, noncausal_full_attention_mask)
from swift.dev.processor import InputProcessor
from swift.dev.template.base import MaxLengthError
from swift.dev.template.families.decision import (ClefTemplate, D3Template, GenericDecisionTemplate, H2OTemplate,
                                                  JevTemplate, KevTemplate, LayaTemplate, OmniJevTemplate,
                                                  StartLuxTemplate, Thx02Template)
from swift.dev.template.inputs import StdTemplateInputs, TemplateInputs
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


@pytest.mark.parametrize('model_type', ['omnijev', 'laya'])
@pytest.mark.parametrize('flag', ['packing', 'padding_free'])
def test_g1_unsupported_families_rejected_at_config_validation(model_type, flag):
    model_cfg = ModelConfig(model='dummy', model_type=model_type, task_type='decision', attn_impl='flash_attention_2')
    tpl_cfg = TemplateConfig(padding_free=(flag == 'padding_free'))
    ds_cfg = DatasetConfig(dataset=['d'], packing=(flag == 'packing'))
    with pytest.raises(ValueError):
        _check_decision_packing(model_cfg, tpl_cfg, ds_cfg, is_megatron=False)


def test_g1_template_override_cannot_enable_omnijev_checkpoint_packing(tmp_path):
    (tmp_path / 'args.json').write_text('{"model_type": "omnijev"}', encoding='utf-8')
    model = ModelConfig(model=str(tmp_path), task_type='decision', attn_impl='flash_attention_2')
    with pytest.raises(ValueError, match='omnijev.*does not support packing'):
        _check_decision_packing(model, TemplateConfig(template='jev'), DatasetConfig(packing=True), is_megatron=False)


@pytest.mark.parametrize('model_type,template_cls', [
    ('generic_decision', GenericDecisionTemplate),
    ('jev', JevTemplate),
    ('startlux', StartLuxTemplate),
    ('clef', ClefTemplate),
    ('kev', KevTemplate),
    ('startlux_instant', StartLuxTemplate),
    ('thx02', Thx02Template),
    ('h2o', H2OTemplate),
    ('d3', D3Template),
])
def test_g1_allowed_families_pass_config_validation(model_type, template_cls, monkeypatch):
    monkeypatch.setenv('KEV_BRANCH', '0')
    model_cfg = ModelConfig(model='dummy', model_type=model_type, task_type='decision', attn_impl='flash_attention_3')
    tpl_cfg = TemplateConfig(padding_free=True)
    ds_cfg = DatasetConfig(dataset=['d'], packing=True)
    _check_decision_packing(model_cfg, tpl_cfg, ds_cfg, is_megatron=False)
    assert template_cls.support_multimodal_padding_free is False
    _make_template(template_cls, padding_free=True)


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

    model = ModelConfig(model='dummy', model_type='ext_bidir_test', task_type='decision', attn_impl='flash_attention_3')
    with pytest.raises(ValueError, match='flash_attention_2'):
        _check_decision_packing(model, TemplateConfig(padding_free=True), ds_cfg, is_megatron=False)

    model.attn_impl = 'flash_attn'
    _check_decision_packing(model, TemplateConfig(padding_free=True), ds_cfg, is_megatron=False)
    assert called == ['flash_attn']

    with pytest.raises(ValueError, match='custom external packing rejection'):
        _check_decision_packing(
            ModelConfig(
                model='dummy', model_type='ext_bidir_test', task_type='decision', attn_impl='flash_attention_2'),
            TemplateConfig(padding_free=True, max_length=13),
            ds_cfg,
            is_megatron=False,
        )


def test_g1_packing_resolves_loader_source(tmp_path):
    plugin = tmp_path / 'decision_plugin.py'
    plugin.write_text(
        'from swift.dev.model.loader.decision import ScoringLoader\n'
        'class ExternalLoader(ScoringLoader):\n'
        '    packing_attn_impls = ("flash_attention_2",)\n',
        encoding='utf-8')
    config = ModelConfig(model='dummy', model_type=str(plugin), task_type='decision', attn_impl='flash_attention_3')
    with pytest.raises(ValueError, match='flash_attention_2'):
        _check_decision_packing(config, TemplateConfig(padding_free=True), DatasetConfig(), False)


def test_g1_non_decision_task_untouched_by_decision_packing_check():
    model_cfg = ModelConfig(model='dummy', task_type='causal_lm', attn_impl='sdpa')
    _check_decision_packing(
        model_cfg, TemplateConfig(padding_free=True), DatasetConfig(dataset=['d'], packing=True), is_megatron=True)


@pytest.mark.parametrize('template_cls', [OmniJevTemplate, LayaTemplate])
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


@pytest.mark.parametrize('forward', [Thx02Loader._readout_forward, D3Loader._d3_forward])
def test_g1_packed_forward_requires_kernel_boundaries(forward):
    model = SimpleNamespace(config=SimpleNamespace(_attn_implementation='flash_attention_2'))
    with pytest.raises(ValueError, match='cu_seq_lens'):
        forward(model, head=None, input_ids=torch.arange(5)[None], decision_meta={'packed_lengths': [2, 3]})


def test_g1_startlux_packed_gdn_boundaries():
    template = _make_template(StartLuxTemplate, padding_free=True)
    processor = InputProcessor(template=template, padding_free=True)
    batch = dict(position_ids=torch.tensor([[0, 1, 0, 1, 2]]), decision_meta={'packed_lengths': [2, 3]})
    config = SimpleNamespace(_attn_implementation='flash_attention_2')
    inputs, = processor.prepare_gdn_padding_free_args([batch], gdn_padding_free_enabled=True, hf_config=config)
    assert inputs['cu_seq_lens_q'].tolist() == [0, 2, 5]
    unsegmented = dict(position_ids=batch['position_ids'], decision_meta=batch['decision_meta'])
    processor.prepare_gdn_padding_free_args([unsegmented], gdn_padding_free_enabled=False, hf_config=config)
    with pytest.raises(ValueError, match='cu_seq_lens'):
        StartLuxLoader._startlux_forward(SimpleNamespace(config=config), origin_forward=None, **unsegmented)


def test_npu_padded_attention_masks():
    padding = torch.tensor([[0, 1, 1], [1, 1, 1]])
    mask = noncausal_full_attention_mask(padding, 3, 'npu')
    assert mask.is_contiguous()
    torch.testing.assert_close(mask, padding[:, None, None, :].bool().repeat(1, 1, 3, 1))
    torch.testing.assert_close(noncausal_full_attention_mask(padding, 3, 'npu', flash_attention=True), padding)


def test_g1_d3_packed_attention_preserves_segments():
    pytest.importorskip('transformers', minversion='5.13.1')
    config = PretrainedConfig()
    D3Loader.postprocess_load_config(config, attn_impl='flash_attention_3')
    assert config._attn_implementation == 'flash_attention_3'
    attention = SimpleNamespace(is_causal=True)
    backbone = torch.nn.Module()
    backbone.config = config
    backbone.layers = [SimpleNamespace(self_attn=attention)]
    backbone.forward = lambda **kwargs: SimpleNamespace(last_hidden_state=kwargs)
    enable_noncausal_full_attention(backbone)
    cu = torch.tensor([0, 2, 5], dtype=torch.int32)
    positions = torch.tensor([[0, 1, 0, 1, 2]])
    inputs = D3Loader._d3_forward(
        SimpleNamespace(model=backbone, config=config),
        head=lambda hidden, *_: hidden,
        decision_meta={'packed_lengths': [2, 3]},
        input_ids=torch.arange(5)[None],
        position_ids=positions,
        attention_mask=torch.ones_like(positions),
        cu_seq_lens_q=cu,
        cu_seq_lens_k=cu,
        max_length_q=3,
        max_length_k=3)
    assert not attention.is_causal
    assert inputs['attention_mask'] == {'full_attention': None, 'linear_attention': None}
    assert torch.equal(inputs['position_ids'], positions)
    for key in ('cu_seq_lens_q', 'cu_seq_lens_k'):
        torch.testing.assert_close(inputs[key], cu)


def test_g1_reject_multimodal_packing(tmp_path):
    tpl = _make_template(StartLuxTemplate, padding_free=True)
    mm_inputs = StdTemplateInputs(messages=[{'role': 'user', 'content': 'hello'}], images=['dummy.png'])
    with pytest.raises(ValueError, match='multimodal'):
        tpl._preprocess_inputs(mm_inputs)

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


@pytest.mark.parametrize('padding_free,padding_side', [(False, 'right'), (False, 'left'), (True, 'left')])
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
        tensor_rows = _sample_rows()
        for row in tensor_rows:
            row['input_ids'] = torch.tensor(row['input_ids'])
            row['position_ids'] = torch.arange(row['length'])
        tensor_out = tpl.data_collator(tensor_rows)
        for out in (out_legacy, tensor_out):
            torch.testing.assert_close(out['input_ids'], collated_media['input_ids'])
            assert out['position_ids'].flatten().tolist() == [0, 1, 2, 3, 4, 0, 1, 2, 0, 1, 2, 3, 4, 5, 6]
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
    with pytest.raises(ValueError, match='batch_size'):
        RecordLayout.from_meta({'seq_lens': [4]}, batch_size=2, seq_len=6, device=device)
    with pytest.raises(ValueError, match='seq_lens'):
        RecordLayout.from_meta({'seq_lens': [0]}, batch_size=1, seq_len=6, device=device)
    with pytest.raises(ValueError, match='does not match layout'):
        list(layout.iter_record_slices(torch.zeros(18)))
    with pytest.raises(ValueError):
        layout.relative_positions([0], [5])  # 5 would bleed into record 1
    with pytest.raises(ValueError):
        layout.relative_positions([1], [-1])
    with pytest.raises(ValueError):
        layout.last_positions([3])


@pytest.mark.parametrize('head_cls', [Thx02ReadoutHead, H2OReadoutHead, D3ReadoutHead])
def test_g3_packed_readout_coordinates(head_cls):
    if head_cls is D3ReadoutHead:
        config = dict(
            format_version=1,
            format_id='d3-code-readout-v1',
            prompt='d3',
            attention_mode='noncausal_full_attention',
            pooling='last',
            readout_dtype='float32',
            codes=[str(i) for i in range(255)],
            token_ids=list(range(255)),
            temperature=1.)
        head = head_cls(1, config)
    else:
        head = head_cls(1)
    weight = head.label_rows if head_cls is H2OReadoutHead else head.readout.weight
    with torch.no_grad():
        weight.fill_(1.)
    if head_cls is Thx02ReadoutHead:
        expected = [2., 4., 5., 8.]
        meta = dict(record_index=[0, 1, 1, 2], readout_positions=[1, 0, 1, 2], counts=[1, 2, 1])
    else:
        expected = [3., 5., 9.] if head_cls is D3ReadoutHead else [2., 4., 8.]
        meta = dict(record_index=[0, 1, 2], readout_positions=[1, 0, 2], counts=[1, 1, 1])
    meta.update(n_options=[2] * len(expected), kinds=[0] * len(expected), max_opt=3)
    lengths = [3, 2, 4]
    records = torch.arange(1., 10.).view(-1, 1).split(lengths)
    packed = head(_build_packed_tensor(records, trailing_pad=2), None, dict(meta, packed_lengths=lengths))
    padded = head(
        _build_padded_tensor(records, left_padding=True), None, dict(meta, seq_lens=lengths, left_padding=True))
    for result in (packed, padded):
        torch.testing.assert_close(result.logits[:, 0], torch.tensor(expected))
        assert result.option_mask.tolist() == [[True, True, False]] * len(expected)
        assert result.counts.tolist() == meta['counts']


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
        head = head_cls(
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


def test_g3_clef_head_packed_parity_isolation_and_bounds(monkeypatch):
    monkeypatch.setenv('SWIFT_CLEF_BATCHED', '1')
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


def test_g3_clef_dense_packed_matches_batched_padding(monkeypatch):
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


def test_decision_whole_pack_schedule_and_labeled_gradient():
    from swift.dev.loss.decision import ScoringLoss
    from swift.dev.recipe.sft.run_sft import _supervised_micro_kwargs

    # Cached rows can be encoded before packing is enabled.
    tpl = _make_template(GenericDecisionTemplate)

    def encode(target):
        fields = dict(kinds=['choice'], questions=['pick'], options=[['a', 'b']], target_probs=[target])
        row = StdTemplateInputs(messages=[{'role': 'user', 'content': 'state'}], extra_kwargs=fields)
        return tpl._decision_encode(TemplateInputs(chosen=row))

    packs = [[encode([1., 0.]), encode([0., 0.])], [encode([0., 1.]), encode([0., 1.])]]
    assert encode(None)['decision_meta']['num_labeled_questions'] == 0
    kwargs = _supervised_micro_kwargs('decision', packed_decision=True)(packs, micro_batch_size=2)
    assert kwargs['micro_batch_size'] == 1
    loss = ScoringLoss()
    plan_inputs = [[{'decision_meta': r['decision_meta']} for r in pack] for pack in packs]
    logits = torch.tensor([[1., 0.], [2., 1.], [0., 1.], [1., 2.]], requires_grad=True)
    for i, pack in enumerate(packs):
        targets = torch.tensor([q for row in pack for q in row['target_probs']])
        scores = logits[2 * i:2 * i + 2]
        outputs = dict(logits=scores, option_mask=torch.ones_like(scores, dtype=torch.bool))
        (loss(dict(labels=targets), outputs)['loss'] * loss.micro_batch_scale(plan_inputs, [i])).backward()
    reference = torch.nn.functional.cross_entropy(logits[[0, 2, 3]], torch.tensor([0, 1, 1]))
    torch.testing.assert_close(logits.grad, torch.autograd.grad(reference, logits)[0])


@pytest.mark.parametrize('template_cls,strategy', [
    (JevTemplate, 'left'),
    (GenericDecisionTemplate, 'right'),
    (JevTemplate, 'split'),
])
def test_decision_preserves_complete_record(template_cls, strategy):
    tpl = _make_template(template_cls)
    tpl.truncation_strategy = strategy

    def encode():
        fields = dict(kinds=['choice'], questions=['pick'], options=[['a', 'b']], target_probs=[[1, 0]])
        row = StdTemplateInputs(messages=[{'role': 'user', 'content': 'state'}], extra_kwargs=fields)
        return tpl._decision_encode(TemplateInputs(chosen=row))

    length = len(encode()['input_ids'])
    tpl.max_length = length
    assert encode()['target_probs'] == [[1, 0]]
    tpl.max_length = length - 1
    with pytest.raises(MaxLengthError):
        encode()


def test_scoring_metrics_skip_unlabeled_questions_and_empty_records():
    metric = DecisionScoringMetric(device_mesh=None, process_group=None)
    # The first record is partially correct, the second unlabeled and the third correct.
    labels = torch.tensor([[0., 1.], [1., 0.], [0., 0.], [0., 0.], [0., 1.]])
    logits = torch.tensor([[0.25, 0.75]] * 5).log()
    outputs = dict(logits=logits, option_mask=torch.ones_like(logits, dtype=torch.bool), counts=[3, 1, 1])
    metric.accumulate({'labels': labels}, outputs)
    assert metric.calculate() == {'acc': '0.6667', 'record_acc': '0.5000', 'ece': '0.0833'}


def test_eval_loss_weights_only_labeled_questions():
    metric = DecisionLossMetric(device_mesh=None, process_group=None)
    metric.accumulate({'labels': torch.tensor([[1., 0.], [0., 0.]])}, {'loss': torch.tensor(3.)})
    metric.accumulate({'labels': torch.tensor([[1., 0.], [0., 1.], [0.5, 0.5]])}, {'loss': torch.tensor(1.)})
    assert float(metric.calculate()['loss']) == pytest.approx(1.5)


def _pack_loader(packs, width, *, mode='ray', is_val=True, shuffle=False, **dataset_kwargs):
    from twinkle import DeviceMesh

    from swift.dev.builder.dataset import _build_split_dataloader
    from swift.dev.config import DistributedConfig, TrainConfig

    return _build_split_dataloader(
        packs,
        DatasetConfig(packing=True, dataloader_num_workers=0, train_dataloader_shuffle=shuffle, **dataset_kwargs),
        TrainConfig(per_device_train_batch_size=2, per_device_eval_batch_size=2),
        DistributedConfig(mode=mode),
        is_val=is_val,
        packed_decision=True,
        device_mesh=DeviceMesh.from_sizes(world_size=width, dp_size=width))


@pytest.mark.parametrize('size,tail_width', [(5, 1), (7, 2)])
@pytest.mark.parametrize('is_val', [False, True])
def test_packed_local_tail_and_resume(monkeypatch, size, tail_width, is_val):
    import twinkle
    from twinkle import Platform

    twinkle.initialize(mode='local')
    packs = [[dict(_sample_rows()[2], index=i)] for i in range(size)]
    seen = []
    for rank in range(2):
        monkeypatch.setattr(Platform, 'get_rank', lambda: rank)
        loader = _pack_loader(packs, 2, mode='local', is_val=is_val, shuffle=not is_val)
        iterator = iter(loader)
        first = next(iterator)
        state = loader.get_state()
        tail, = iterator
        expected = 1 if is_val and rank == 1 else tail_width
        assert len(first) == 2 and len(tail) == expected
        seen.extend(row['index'] for pack in first + tail for row in pack if row['target_probs'][0] is not None)
        resumed = _pack_loader(packs, 2, mode='local', is_val=is_val, shuffle=not is_val)
        resumed.load_state(state)
        assert list(resumed) == [tail]
    assert sorted(seen) == list(range(size))


@pytest.mark.parametrize('drop_last', [True, False])
def test_packed_stream_tail_before_sharding(monkeypatch, drop_last):
    import twinkle
    from twinkle import Platform

    from swift.dev.dataset.packing import IterablePackingDataset

    twinkle.initialize(mode='local')
    rows = [dict(_sample_rows()[2], index=i) for i in range(7 if drop_last else 5)]
    for rank in range(2):
        monkeypatch.setattr(Platform, 'get_rank', lambda: rank)
        packs = IterablePackingDataset(SimpleNamespace(), rows, packing_length=7, packing_strategy='sequential')
        loader = _pack_loader(packs, 2, mode='local', streaming=True, dataloader_drop_last=drop_last)
        batch, *tail = loader
        assert [pack[0]['index'] for pack in batch] == [2 * rank, 2 * rank + 1]
        if drop_last:
            assert not tail
        else:
            [[[row]]] = tail
            assert row['index'] == 4
            assert row['target_probs'] == ([None] if rank else rows[4]['target_probs'])


def test_packed_eval_aligns_option_masks_across_ranks():
    from twinkle import DeviceMesh
    from twinkle.infra.collectors import tensor_dict

    from swift.dev.recipe.batching import eval_batches

    tpl = _make_template(GenericDecisionTemplate, padding_free=True)
    rows = _sample_rows()
    mesh = DeviceMesh.from_sizes(world_size=2, dp_size=2)
    group, = eval_batches(_pack_loader([[rows[2]], [rows[2]], [rows[0]]], 2), eval_iters=1)
    head = StartLuxLetterHead([0.] * 26, list(range(26)), StartLuxLetterHead.DEFAULT_RANGES,
                              StartLuxLetterHead.DEFAULT_TEMPERATURES)
    outputs = []
    for rank in range(2):
        packs = group[mesh.get_slice(len(group), rank)]
        inputs = tpl.data_collator([dict(r) for pack in packs for r in pack])
        meta = inputs['decision_meta']
        result = head(None, torch.zeros(1, sum(meta['packed_lengths']), 32), meta)
        outputs.append(dict(option_mask=result.option_mask))
    merged = tensor_dict(outputs, mesh)
    assert merged['option_mask'].tolist() == [[True, True, False]] * 3 + [[True] * 3]


@pytest.mark.parametrize('width,size', [(2, 4), (2, 3), (3, 1)])
def test_packed_eval_tail_keeps_each_label_once(width, size):
    from swift.dev.callback import TemperatureCalibrationCallback
    from swift.dev.loss.decision import ScoringLoss
    from swift.dev.recipe.sft.run_sft import _bind_temperature_calibration, _supervised_micro_kwargs

    tpl = _make_template(GenericDecisionTemplate, padding_free=True)
    row = _sample_rows()[2]
    batch = [[dict(row, target_probs=[[float(i == 0), float(i != 0)]])] for i in range(size)]
    metric = DecisionScoringMetric(device_mesh=None, process_group=None)
    loss_metric = DecisionLossMetric(device_mesh=None, process_group=None)

    class Model:

        def forward_only(self, inputs, **kwargs):
            assert len(inputs) == max(width, size)
            assert 'micro_batch_size' not in kwargs
            features = tpl.data_collator([dict(r) for pack in inputs for r in pack])
            logits = torch.tensor([[.75, .25]]).log().repeat(len(inputs), 1)
            outputs = dict(logits=logits, option_mask=torch.ones_like(logits, dtype=torch.bool))
            metric.accumulate(features, outputs)
            loss_metric.accumulate(features, ScoringLoss()(features, outputs))
            return dict(**outputs, kinds=torch.full((len(inputs), ), 2), counts=[1] * len(inputs))

        def calculate_metric(self, is_training=False):
            pass

    cb = TemperatureCalibrationCallback()
    _bind_temperature_calibration(
        SimpleNamespace(callbacks=[cb]), tpl, Model(), _pack_loader(batch, width),
        _supervised_micro_kwargs('decision', packed_decision=True), 1)
    collected = cb._collect_logits_and_targets({2: 1.})[2]
    torch.testing.assert_close(collected['target'], torch.tensor([[1., 0.]] + [[0., 1.]] * (size - 1)))
    assert batch[-1][0]['target_probs'] == [[float(size == 1), float(size != 1)]]
    accuracy = f'{1 / size:.4f}'
    assert metric.calculate() == dict(acc=accuracy, record_acc=accuracy, ece=f'{abs(.75 - 1 / size):.4f}')
    expected = -torch.tensor([.75] + [.25] * (size - 1)).log().mean().item()
    assert float(loss_metric.calculate()['loss']) == pytest.approx(expected, abs=1e-4)


def test_g3_temperature_calibration_flattens_packed_eval_batches():
    from swift.dev.callback import TemperatureCalibrationCallback
    from swift.dev.recipe.sft.run_sft import _bind_temperature_calibration

    tpl = _make_template(GenericDecisionTemplate, padding_free=True)
    rows = _sample_rows()
    packed_batches = [[[rows[0], rows[2]], [rows[2], rows[0]]], [[rows[2]]]]

    class _FakeModel:

        def forward_only(self, inputs, micro_batch_size=None, return_logits=True):
            assert micro_batch_size is None
            return [row['length'] for pack in inputs for row in pack]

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
        eval_iters=1)

    (inputs, forwarded), = cb._eval_batches()
    assert forwarded == inputs['decision_meta']['packed_lengths'] == [5, 7, 7, 5]
    assert inputs['decision_meta']['counts'] == [2, 1, 1, 2]
    labels = torch.tensor([[0.2, 0.8, 0.0], [0.1, 0.3, 0.6], [0.7, 0.3, 0.0]])
    torch.testing.assert_close(inputs['labels'], labels[[0, 1, 2, 2, 0, 1]])
