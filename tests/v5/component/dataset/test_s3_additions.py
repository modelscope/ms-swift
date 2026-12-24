# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import json
import os
import pytest
from datasets import Dataset as HfDataset


def test_arrow_store_honours_streaming(tmp_path):
    """A save_to_disk store loaded with streaming=True must come back as an IterableDataset."""
    from datasets import IterableDataset
    from types import SimpleNamespace

    from swift.dev.dataset.loader.base import DatasetInfo, DatasetLoader

    store = tmp_path / 'store'
    HfDataset.from_list([{
        'messages': [{
            'role': 'user',
            'content': f'q{i}'
        }]
    } for i in range(3)]).save_to_disk(str(store))

    class _StoreOnly(DatasetLoader):

        def load_from_hub(self, *args, **kwargs):
            raise AssertionError('a save_to_disk directory is read through the storage layer')

    loader = _StoreOnly(DatasetInfo(dataset=str(store), source='path'))
    subset = SimpleNamespace(subset='main')

    streamed = loader.load_split(subset, 'train', streaming=True)
    assert isinstance(streamed, IterableDataset)
    assert [row['messages'][0]['content'] for row in streamed] == ['q0', 'q1', 'q2']
    # without the flag the same store is still a table
    assert isinstance(loader.load_split(subset, 'train'), HfDataset)


# --- import_cls lazy 'module:attr' spec -------------------------------------------------------


def test_import_cls_resolves_a_module_attr_spec():
    from swift.dev.dataset.format_converter import OpenAIConverter
    from swift.dev.dataset.loader.base import DatasetLoader

    assert DatasetLoader.import_cls('swift.dev.dataset.format_converter:OpenAIConverter') \
        is OpenAIConverter
    # a module never imported until now resolves just the same -- the spec is fully lazy
    assert DatasetLoader.import_cls('json:loads') is json.loads


def test_import_cls_names_the_missing_piece():
    from swift.dev.dataset.loader.base import DatasetLoader

    with pytest.raises(ModuleNotFoundError):
        DatasetLoader.import_cls('no_such_module_xyz:Thing')
    with pytest.raises(AttributeError):
        DatasetLoader.import_cls('json:no_such_attr_xyz')
    with pytest.raises(ModuleNotFoundError):
        # no ':' in the spec: partition puts the whole string in the module half
        DatasetLoader.import_cls('jsonloads')


# --- SwiftDataset getitem bounds --------------------------------------------------------------


class _PassthroughTemplate:
    """The smallest template that can stand in: encode returns a fixed row, measure never runs."""

    def encode(self, row, **kwargs):
        return {'input_ids': [1], 'length': 1}


def test_swiftdataset_getitem_bounds():
    from swift.dev.dataset import SwiftDataset

    ds = SwiftDataset(
        HfDataset.from_list([{
            'messages': [{
                'role': 'user',
                'content': 'a'
            }]
        }, {
            'messages': [{
                'role': 'user',
                'content': 'b'
            }]
        }]), _PassthroughTemplate())
    assert ds[0]['input_ids'] == [1] and ds[1]['input_ids'] == [1]
    # negative index keeps the underlying HF Dataset's python semantics: the LAST row
    assert ds[-1]['input_ids'] == [1]
    # out of range propagates: the reader must not serve another row for a bad index
    with pytest.raises(IndexError):
        ds[2]
    with pytest.raises(IndexError):
        ds[-3]


# --- conversion is idempotent on standard rows -------------------------------------------------


def test_standard_rows_convert_to_themselves():
    """A standard row must convert to itself, asserted against a preset literal. Rows are
    key-homogeneous: from_list drops keys the other rows lack at the input, before conversion."""
    from swift.dev.dataset import Preprocessor

    standard = [{
        'messages': [
            {
                'role': 'system',
                'content': 'sys'
            },
            {
                'role': 'user',
                'content': 'q'
            },
            {
                'role': 'assistant',
                'content': 'a'
            },
        ],
        'images': [{
            'bytes': None,
            'path': 'http://x/a.png'
        }],
    }, {
        'messages': [{
            'role': 'user',
            'content': 'q2'
        }],
        'images': [{
            'bytes': None,
            'path': 'http://x/b.png'
        }],
    }]
    rows = [dict(r) for r in Preprocessor()(HfDataset.from_list(standard), load_from_cache_file=False)]
    assert rows == standard


def test_converted_rows_are_stable_on_a_second_pass():
    """alpaca -> standard, then standard -> standard: the second pass changes nothing (the
    converter must not re-interpret its own output, e.g. promote an aliased column again)."""
    from swift.dev.dataset import Preprocessor

    alpaca = [{'instruction': 'q', 'input': 'ctx', 'output': 'a'}]
    first = [dict(r) for r in Preprocessor()(HfDataset.from_list(alpaca), load_from_cache_file=False)]
    expected = [{'messages': [{'role': 'user', 'content': 'q\nctx'}, {'role': 'assistant', 'content': 'a'}]}]
    assert first == expected
    second = [dict(r) for r in Preprocessor()(HfDataset.from_list(first), load_from_cache_file=False)]
    assert second == expected


# --- store edges, large fields, type fidelity --------------------------------------------------


@pytest.mark.parametrize('backend', ['arrow', 'jsonl'])
def test_store_empty_and_single_row_roundtrips(tmp_path, backend):
    """Zero-row and one-row stores both round-trip; jsonl takes a suffixed path -- the suffix is
    the caller's, the writer never renames."""
    from swift.dev.dataset.storage import load_dataset_store, write_dataset_store

    suffix = '.jsonl' if backend == 'jsonl' else ''
    empty = write_dataset_store([], str(tmp_path / 'empty') + suffix, backend=backend)
    assert len(load_dataset_store(empty)) == 0

    one = write_dataset_store([{
        'input_ids': [1, 2],
        'labels': [-100, 2],
        'lengths': [2]
    }],
                              str(tmp_path / 'one') + suffix,
                              backend=backend)
    loaded = load_dataset_store(one)
    assert len(loaded) == 1
    assert loaded[0]['input_ids'] == [1, 2] and loaded[0]['lengths'] == [2]


def test_store_large_field_roundtrips_untruncated(tmp_path):
    """A multi-megabyte text field must survive the jsonl write byte-for-byte: a truncated or
    re-encoded field would silently corrupt training rows."""
    from swift.dev.dataset.storage import load_dataset_store, write_dataset_store

    payload = ('swift' * 1_000_000)  # 5 MB
    path = write_dataset_store([{
        'input_ids': list(range(64)),
        'text': payload
    }],
                               str(tmp_path / 'big') + '.jsonl',
                               backend='jsonl')
    loaded = load_dataset_store(path)
    assert len(loaded) == 1 and loaded[0]['text'] == payload


def test_store_numeric_and_nested_columns_keep_their_values(tmp_path):
    """Type fidelity: the float keeps its exact value, the int stays an int, and a nested
    list-of-struct column comes back structurally identical in both arrow and jsonl."""
    from swift.dev.dataset.storage import load_dataset_store, write_dataset_store

    rows = [{
        'input_ids': [7, 11],
        'lengths': [2],
        'score': 0.125,
        'counts': 3,
        'tags': [{
            'name': 'a',
            'weight': 0.5
        }, {
            'name': 'b',
            'weight': 1.5
        }],
    }]
    path = write_dataset_store(rows, str(tmp_path / 'types'), backend='arrow')
    row = load_dataset_store(path)[0]
    assert row['score'] == 0.125 and row['counts'] == 3 and isinstance(row['counts'], int)
    assert row['tags'] == rows[0]['tags']
    assert row['input_ids'] == [7, 11]

    jsonl_path = write_dataset_store(rows, str(tmp_path / 'types2') + '.jsonl', backend='jsonl')
    row = load_dataset_store(jsonl_path)[0]
    assert row['score'] == 0.125 and row['counts'] == 3
    assert row['tags'] == rows[0]['tags']


# --- note_row_error's traceback budget ----------------------------------------------------------


class _Owner:
    traceback_limit = 2

    def __init__(self):
        self._traceback_counter = 0


def test_note_row_error_counts_and_respects_the_budget():
    from swift.dev.dataset._diagnostics import note_row_error

    owner = _Owner()
    for _ in range(5):
        try:
            raise ValueError('row is bad')
        except ValueError:
            note_row_error(owner, 'dropped')
    # the budget caps LOGGING, not the knowledge: the counter stops at the limit
    assert owner._traceback_counter == 2

    owner = _Owner()
    owner.traceback_limit = None  # None disables the budget entirely
    for _ in range(3):
        try:
            raise ValueError('row is bad')
        except ValueError:
            note_row_error(owner, 'dropped')
    assert owner._traceback_counter == 3


def test_malformed_rows_are_dropped_and_counted_not_silent():
    """strict=False drops rejected rows and counts them (num_proc<=1 keeps the counter in-process);
    strict=True re-raises the original check error."""
    from swift.dev.dataset import Preprocessor

    rows = [  # key-homogeneous: from_list infers columns per row set and drops stragglers
        {
            'messages': [{
                'role': 'user',
                'content': 'good'
            }]
        },  # converts
        {
            'messages': [{
                'role': 'bogus_role',
                'content': 'x'
            }]
        },  # rejected by the message check
        {
            'messages': [{
                'role': 'user',
                'content': 'good2'
            }]
        },  # converts
    ]
    pre = Preprocessor(traceback_limit=5)
    out = pre(HfDataset.from_list(rows), load_from_cache_file=False)
    kept = [dict(r) for r in out]
    assert len(kept) == 2
    assert kept[0]['messages'] == [{'role': 'user', 'content': 'good'}]
    assert kept[1]['messages'] == [{'role': 'user', 'content': 'good2'}]
    assert pre._traceback_counter == 1, 'the dropped row must be counted, not silently swallowed'

    with pytest.raises(AssertionError, match='bogus_role'):
        Preprocessor(strict=True)(HfDataset.from_list(rows), load_from_cache_file=False)


# --- streaming split semantics ------------------------------------------------------------------


class _CountingStream:
    """A minimal stand-in stream: ``take``/``skip`` are the only ops ``split_streaming`` uses, so
    generator wrappers are enough to pin the split arithmetic (they chain: take(N).skip(k))."""

    def __init__(self, n):
        self.n = n

    def __iter__(self):
        return iter([{'i': i} for i in range(self.n)])

    def take(self, k):
        return _Sliced(self, take=k)

    def skip(self, k):
        return _Sliced(self, skip=k)


class _Sliced:

    def __init__(self, src, *, take=None, skip=None):
        self._src = src
        self._take = take
        self._skip = skip

    def take(self, k):
        return _Sliced(self, take=k)

    def skip(self, k):
        return _Sliced(self, skip=k)

    def __iter__(self):
        rows = list(self._src)[self._skip or 0:]
        return iter(rows[:self._take] if self._take is not None else rows)


@pytest.mark.parametrize('budget', [0, 2, 5])
def test_streaming_validation_only_respects_row_budget(budget):
    from swift.dev.dataset.loader.base import DatasetInfo, DatasetLoader

    loader = DatasetLoader(DatasetInfo(dataset='example', source='path', sample_count=budget))
    stream = HfDataset.from_dict({'i': [0, 1, 2]}).to_iterable_dataset()
    train, val = loader.post_process(stream, split_dataset_ratio=1.0)
    assert train is None
    assert [row['i'] for row in val] == [0, 1, 2][:budget]


def test_streaming_split_semantics():
    """A fractional ratio needs a ``#N`` budget (refused without one); with ``#N`` the first
    N*ratio rows become validation; the degenerate ratios 0/1 answer without a budget."""
    from swift.dev.dataset.loader.base import DatasetLoader

    # no budget: the degenerate ratios have an answer, a fraction does not
    stream = _CountingStream(100)
    train, val = DatasetLoader.split_streaming(stream, None, 0.0)
    assert train is stream and val is None
    train, val = DatasetLoader.split_streaming(stream, None, 1.0)
    assert train is None and val is stream
    with pytest.raises(ValueError, match='#N'):
        DatasetLoader.split_streaming(stream, None, 0.2)

    # with a #N budget of 100 and ratio 0.2: first 20 rows are val, the rest train
    train, val = DatasetLoader.split_streaming(_CountingStream(100), 100, 0.2)
    assert [r['i'] for r in val] == list(range(20))
    assert [r['i'] for r in train] == list(range(20, 100))

    # a budget whose ratio floors to zero rows: no val split at all
    train, val = DatasetLoader.split_streaming(_CountingStream(100), 10, 0.05)
    assert val is None and len(list(train)) == 10


# --- a streaming SFT run, end to end -----------------------------------------------------------


@pytest.mark.slow
@pytest.mark.accel(1)
def test_streaming_sft_end_to_end(tmp_path):
    """A streaming dataset trains end to end: iterable load (steps come from max_steps),
    on-the-fly encode, and the loop stops at max_steps with finite losses."""
    from swift.dev.config import (CheckpointConfig, DatasetConfig, DistributedConfig, ModelConfig, TemplateConfig,
                                  TrainConfig)
    from swift.dev.recipe.sft.run_sft import run_sft
    from tests.v5.tiny import TinyData, TinyModel

    model_dir = TinyModel.build(tmp_path / 'tiny')
    data_path = TinyData.sft(tmp_path / 'sft.jsonl', n=16)
    history = run_sft(
        ModelConfig(model=model_dir, model_type='qwen2'),
        TemplateConfig(template='qwen2_5', max_length=512),
        DatasetConfig(dataset=[data_path], streaming=True, dataset_shuffle=True, data_seed=42),
        TrainConfig(
            learning_rate=1e-4,
            optim='adamw',
            lr_scheduler='cosine',
            warmup_ratio=0.0,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=1,
            max_steps=2,
            max_grad_norm=1.0),
        # In-process single-card run (accel(1), TinyModel): ray is the default, so local mode
        # must be named explicitly.
        DistributedConfig(mode='local'),
        CheckpointConfig(),
        output_dir=str(tmp_path / 'out'),
        _save_final=False,
    )
    assert len(history) == 2, f'expected the 2 max_steps, got {len(history)}'
    losses = [r['loss'] for r in history]
    assert all(abs(loss) != float('inf') for loss in losses), f'non-finite loss: {losses}'


def test_streaming_megatron_keeps_the_exact_batch_invariant():
    """Megatron drops the trailing partial batch even on a stream, and the loader batch is the
    per-device size scaled by the DP width."""
    from swift.dev.builder.dataset import _drop_last, _twinkle_loader_layout
    from swift.dev.config import DistributedConfig

    megatron = DistributedConfig(backend='megatron', mode='local', parallel_spec='dp2')
    assert _drop_last(megatron) is True, 'a streaming megatron run must drop the partial tail batch'
    global_batch, _ = _twinkle_loader_layout(megatron, 4)
    assert global_batch == 8, 'the loader batch is the per-device size scaled by the DP width'


# --- cached_dataset x fresh-encode mixing -------------------------------------------------------


def _hf(rows):
    return HfDataset.from_list(rows)


def test_concat_with_cached_refuses_lazy_and_stream_mixing():
    """A lazy/stream wrapper cannot concatenate with a map-style cached_dataset -- the refusal
    names the fix; a cache alone in those modes is fine."""
    from swift.dev.builder.dataset import _concat_with_cached

    cached = [_hf([{'messages': [{'role': 'user', 'content': 'cached'}]}])]
    for mode in ('lazy', 'stream'):
        with pytest.raises(ValueError, match='cached_dataset cannot be combined'):
            _concat_with_cached(object(), cached, encode_mode=mode)
    # cache-only is legal in any mode (nothing to concatenate against)
    merged = _concat_with_cached(None, cached, encode_mode='lazy')
    assert merged[0]['messages'] == [{'role': 'user', 'content': 'cached'}]


def test_concat_with_cached_puts_fresh_rows_before_cached_rows():
    """The fresh split comes first, the cache after -- order is observable training data."""
    from swift.dev.builder.dataset import _concat_with_cached

    fresh = _hf([{'messages': [{'role': 'user', 'content': f'fresh{i}'}]} for i in range(2)])
    cached = [_hf([{'messages': [{'role': 'user', 'content': f'cached{i}'}]} for i in range(3)])]
    merged = _concat_with_cached(fresh, cached, encode_mode='eager')
    contents = [row['messages'][0]['content'] for row in merged]
    assert contents == ['fresh0', 'fresh1', 'cached0', 'cached1', 'cached2']


def test_concat_with_cached_aligns_schemas_onto_the_cache():
    """Concatenation casts the fresh side onto the cache's arrow schema (types may differ);
    a column-set mismatch is refused by name."""
    from swift.dev.builder.dataset import _concat_with_cached

    fresh = _hf([{'messages': [{'role': 'user', 'content': 'f'}]}])
    # a cache whose messages column is json-typed (as an incremental jsonl round-trip produces)
    from datasets.features import Json
    from datasets.features import List as ListFeature

    cache_feats = fresh.features.copy()
    cache_feats['messages'] = ListFeature(Json())
    cached = [fresh.cast(cache_feats)]

    merged = _concat_with_cached(fresh, cached, encode_mode='eager')
    assert len(merged) == 2
    assert [row['messages'][0]['content'] for row in merged] == ['f', 'f']

    other = _hf([{'other_column': [1]}])
    with pytest.raises(ValueError, match='do not match the training split'):
        _concat_with_cached(fresh, [other], encode_mode='eager')


# --- max_pixels bounds the measured image grid ---------------------------------------------------

MM_MODEL = os.environ.get('SWIFT_TEST_MODEL', '/mnt/workspace/yzhao/tastelikefeet/Qwen3.5-4B-CM-v2')
MM_MODEL_TYPE = os.environ.get('SWIFT_TEST_MODEL_TYPE', 'qwen3_5')


@pytest.mark.skipif(not os.path.isdir(MM_MODEL), reason=f'no local multimodal model at {MM_MODEL}')
def test_max_pixels_bounds_the_measured_image_grid(tmp_path):
    """max_pixels caps image resolution before length measurement, so the measured grid (and
    the image placeholder token count) shrinks with it."""
    import torch

    from swift.model import get_model_processor
    from swift.template import get_template
    from tests.v5.component.dataset.test_multimodal_e2e import make_image, mm_row

    processor = get_model_processor(MM_MODEL, load_model=False, model_type=MM_MODEL_TYPE)[1]
    row = mm_row('what is this', [make_image(tmp_path / 'img.png', size=448)])

    grids = {}
    for max_pixels in (None, 32 * 28 * 4):  # full resolution, then a tiny budget
        template = get_template(processor, template_type=MM_MODEL_TYPE, max_length=2048)
        if max_pixels is not None:
            template.max_pixels = max_pixels
        with torch.device('meta'):
            template.model = get_model_processor(MM_MODEL, model_type=MM_MODEL_TYPE, return_dummy_model=True)[0]
        template.set_mode('train')
        encoded = template.encode(row)
        grids[max_pixels] = encoded['image_grid_thw']
    assert grids[None] is not None and len(grids[None]) > 0
    assert grids[32 * 28 * 4].sum() < grids[None].sum(), \
        f'max_pixels did not shrink the grid: {grids}'


# --- the message-repair preprocessor --------------------------------------------------------------


def test_messages_repair_preprocessor_fixes_and_drops(tmp_path):
    """A repair preprocessor fixes broken dialogue before conversion; a repair yielding None
    drops the row."""
    from swift.dev.dataset import Preprocessor
    from swift.dev.dataset.preprocessor.base import MessagesRepairPreprocessor

    class SingleQuoteRepair(MessagesRepairPreprocessor):

        def repair(self, messages):
            if not messages:
                return None
            return messages.replace("'", '"')

    rows = [
        {
            'messages': "[{'role': 'user', 'content': 'q'}, {'role': 'assistant', 'content': 'a'}]"
        },
        {
            'messages': ''
        },  # nothing to repair -> dropped
    ]
    out = SingleQuoteRepair()(HfDataset.from_list(rows), load_from_cache_file=False)
    kept = [dict(r) for r in out]
    assert kept == [{'messages': [{'role': 'user', 'content': 'q'}, {'role': 'assistant', 'content': 'a'}]}]


def test_messages_repair_base_is_abstract():
    """The base repair is an explicit override point: forgetting it fails loudly, not silently."""
    from swift.dev.dataset.preprocessor.base import MessagesRepairPreprocessor

    with pytest.raises(NotImplementedError):
        MessagesRepairPreprocessor().repair([])


# --- resolve_subsets first-view-per-subset dedup ---------------------------------------------------


def test_resolve_subsets_takes_first_view_of_each_subset():
    """Two views of the same hub subset: bulk selection takes only the primary (first) view;
    naming the second view explicitly still selects it."""
    from swift.dev.dataset.loader.base import DatasetLoader, SubsetMeta

    class TwoViews(DatasetLoader):
        subsets = [SubsetMeta(subset='s', name='primary'), SubsetMeta(subset='s', name='variant')]

    assert [s.name for s in TwoViews.resolve_subsets([])] == ['primary']
    assert [s.name for s in TwoViews.resolve_subsets(['all'])] == ['primary']
    # weakness/dedup only governs bulk selection: an explicit name still reaches the second view
    assert [s.name for s in TwoViews.resolve_subsets(['variant'])] == ['variant']


# --- load_from_hub streaming conversion applies to ALL hub results ---------------------------------


def test_load_from_hub_streams_a_plain_hf_dataset(monkeypatch):
    """streaming=True must convert a plain HfDataset hub result (no ``_hf_ds`` wrapper) into a
    stream too."""
    from datasets import IterableDataset

    from swift.dev.dataset.loader.base import DatasetLoader
    from swift.dev.utils import get_hub

    table = HfDataset.from_dict({'x': [1, 2, 3]})

    class _Hub:

        def load_dataset(self, *args, **kwargs):
            return table  # plain HfDataset, NOT wrapped in ._hf_ds

    monkeypatch.setattr('swift.dev.utils.get_hub', lambda use_hf: _Hub())
    streamed = DatasetLoader.load_from_hub('id', 'sub', 'train', use_hf=False, streaming=True)
    assert isinstance(streamed, IterableDataset)
    assert [row['x'] for row in streamed] == [1, 2, 3]
    # without the flag the same hub result stays a table
    plain = DatasetLoader.load_from_hub('id', 'sub', 'train', use_hf=False)
    assert isinstance(plain, HfDataset)
    assert get_hub is not None  # the real helper is untouched outside the monkeypatch
