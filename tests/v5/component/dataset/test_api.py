# Copyright (c) ModelScope Contributors. All rights reserved.
"""Tests for dev dataset/dataloader APIs."""
import numpy as np
import pytest
import sys
import torch
from datasets import Dataset as HfDataset
from torch.utils.data import DataLoader, Dataset, IterableDataset
from unittest.mock import MagicMock, patch


def make_mock_template(max_length=2048, truncation_strategy='delete'):
    template = MagicMock()
    template.max_length = max_length
    template.truncation_strategy = truncation_strategy
    template.encode = MagicMock(return_value={'input_ids': [1, 2, 3], 'labels': [1, 2, 3], 'lengths': 3})
    return template


def make_mock_dataset(num_samples=100):
    return HfDataset.from_dict({'messages': [f'msg_{i}' for i in range(num_samples)]})


def make_encoded_dataset(num_samples=50, max_len=100):
    return HfDataset.from_dict({
        'input_ids': [[1, 2, 3]] * num_samples,
        'labels': [[1, 2, 3]] * num_samples,
        'lengths': [np.random.randint(10, max_len) for _ in range(num_samples)],
    })


class SimpleMapDataset(Dataset):

    def __init__(self, size=100):
        self.data = list(range(size))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return {'input_ids': torch.tensor([idx])}


class NeverEncodeTemplate:
    """A picklable template stand-in: the packer plans in worker processes and picks ``spawn``
    whenever CUDA is initialized, which a MagicMock cannot cross. ``encode`` stays a tripwire:
    an already-encoded row must never reach it.
    """
    max_length = 4096
    truncation_strategy = 'delete'

    def encode(self, *args, **kwargs):
        raise AssertionError('an already-encoded row must not be encoded again')


class SimpleIterableDataset(IterableDataset):

    def __init__(self, size=100):
        self.size = size

    def __iter__(self):
        for i in range(self.size):
            yield {'input_ids': torch.tensor([i])}


# === TestEncode (build_dataloaders's private encode helper: mode routing + split guard) ===


class TestEncode:

    @patch('swift.dev.dataset.LazyLLMDataset')
    def test_lazy_mode_returns_lazy_dataset(self, MockLazy):
        from swift.dev.builder.dataset import _encode
        dataset = make_mock_dataset(10)
        template = make_mock_template()
        result = _encode(dataset, template, mode='lazy', num_proc=1, strict=False)
        MockLazy.assert_called_once()
        assert result == MockLazy.return_value

    @patch('swift.dev.dataset.EncodePreprocessor')
    def test_eager_mode_encodes_once(self, MockEncode):
        """Eager encoding materializes tokens once instead of measuring and re-encoding later."""
        from swift.dev.builder.dataset import _encode
        mock_instance = MagicMock()
        mock_instance.return_value = make_mock_dataset(5)
        MockEncode.return_value = mock_instance
        dataset = make_mock_dataset(10)
        template = make_mock_template()
        _encode(dataset, template, mode='eager', num_proc=1, strict=False)
        MockEncode.assert_called_once_with(template)

    @patch('swift.dev.dataset.EncodePreprocessor')
    def test_stream_mode_encodes_once(self, MockEncode):
        from swift.dev.builder.dataset import _encode
        mock_instance = MagicMock()
        mock_result = MagicMock()
        mock_instance.return_value = mock_result
        MockEncode.return_value = mock_instance
        dataset = MagicMock()
        template = make_mock_template()
        result = _encode(dataset, template, mode='stream', num_proc=1, strict=False)
        MockEncode.assert_called_once_with(template)
        assert result == mock_result

    def test_split_strategy_requires_eager(self):
        from swift.dev.builder.dataset import _encode
        dataset = make_mock_dataset(10)
        template = make_mock_template(truncation_strategy='split')
        with pytest.raises(ValueError, match="truncation_strategy='split' requires mode='eager'"):
            _encode(dataset, template, mode='lazy', num_proc=1, strict=False)
        with pytest.raises(ValueError, match="truncation_strategy='split' requires mode='eager'"):
            _encode(dataset, template, mode='stream', num_proc=1, strict=False)

    @patch('swift.dev.dataset.EncodePreprocessor')
    def test_split_strategy_with_eager_uses_full_encode(self, MockPreprocessor):
        """'split' expands one input into many samples, so it must fully encode (EncodePreprocessor)."""
        from swift.dev.builder.dataset import _encode
        mock_instance = MagicMock()
        mock_instance.return_value = make_mock_dataset(5)
        MockPreprocessor.return_value = mock_instance
        dataset = make_mock_dataset(10)
        template = make_mock_template(truncation_strategy='split')
        _encode(dataset, template, mode='eager', num_proc=1, strict=False)
        MockPreprocessor.assert_called_once_with(template)

    @patch('swift.dev.dataset.MeasurePreprocessor')
    def test_measure_only_keeps_raw_rows_for_cache(self, MockMeasure):
        """The raw cached-dataset store opts into measuring lengths without materializing tokens."""
        from swift.dev.builder.dataset import _encode
        mock_instance = MagicMock()
        mock_instance.return_value = make_mock_dataset(5)
        MockMeasure.return_value = mock_instance
        dataset = make_mock_dataset(10)
        template = make_mock_template()
        _encode(dataset, template, mode='eager', num_proc=1, strict=False, measure_only=True)
        MockMeasure.assert_called_once_with(template)

    @patch('swift.dev.dataset.EncodePreprocessor')
    def test_measure_only_still_encodes_split(self, MockEncode):
        from swift.dev.builder.dataset import _encode
        mock_instance = MagicMock()
        mock_instance.return_value = make_mock_dataset(5)
        MockEncode.return_value = mock_instance
        dataset = make_mock_dataset(10)
        template = make_mock_template(truncation_strategy='split')
        _encode(dataset, template, mode='eager', num_proc=1, strict=False, measure_only=True)
        MockEncode.assert_called_once_with(template)


# === TestPack (build_dataloaders's private pack helper) ===


class TestPack:

    # Patch the class where the router binds it: _pack routes through packing_dataset_class, whose
    # globals live in swift.dev.dataset.packing -- patching the package re-export would not intercept.
    @patch('swift.dev.dataset.packing.EncodedPackingDataset')
    def test_static_packing(self, MockPacking):
        """Rows that are already encoded are packed by ``EncodedPackingDataset`` -- the plain
        ``PackingDataset`` would re-encode them, find no ``messages`` and pack nothing."""
        from swift.dev.builder.dataset import _pack
        mock_instance = MagicMock()
        MockPacking.return_value = mock_instance
        dataset = make_encoded_dataset(20)
        template = make_mock_template(max_length=512)
        result = _pack(
            dataset,
            template,
            streaming=False,
            packing_length=256,
            packing_strategy='binpack',
            num_proc=1,
            strict=False)
        MockPacking.assert_called_once()
        assert MockPacking.call_args[1]['packing_length'] == 256
        assert result == mock_instance

    def test_static_packing_keeps_every_pre_encoded_row(self):
        """A cached / split dataset reaches packing already encoded (no ``messages``);
        ``EncodedPackingDataset`` must conserve every row and serve it as stored."""
        from swift.dev.dataset import EncodedPackingDataset

        dataset = make_encoded_dataset(3, max_len=100)
        template = NeverEncodeTemplate()
        packed = EncodedPackingDataset(
            template, dataset, num_proc=1, packing_length=4096, packing_strategy='binpack', strict=False)
        members = [idx for pack in packed.packed_idx for idx in pack]
        assert sorted(members) == [0, 1, 2]  # row count is conserved: nothing dropped, nothing duplicated
        assert len(packed) >= 1
        lengths = [int(n) for n in dataset['lengths']]
        for i, plan in enumerate(packed.packed_idx):
            served = packed[i]
            assert [row['input_ids'] for row in served] == [[1, 2, 3]] * len(plan)  # served as stored
            assert packed.packed_length[i] == sum(lengths[j] for j in plan)  # pack length = sum of members

    def test_streaming_packer_passes_pre_encoded_rows_through(self):
        """``IterablePackingDataset``'s worker serves an already-encoded row as stored; only
        ``messages`` rows reach ``template.encode``."""
        import queue as _queue

        from swift.dev.dataset import IterablePackingDataset

        encoded = {'input_ids': [1, 2, 3], 'labels': [1, 2, 3], 'lengths': 3}
        plain = {'messages': [{'role': 'user', 'content': 'hi'}]}
        worker = IterablePackingDataset.__new__(IterablePackingDataset)  # the loop reads only these four
        worker.template = MagicMock()
        worker.template.max_length = 64
        worker.template.encode.side_effect = [{
            'input_ids': [4, 5],
            'labels': [4, 5],
            'length': 2
        }, RuntimeError('stop the worker loop')]
        worker.strict = True
        worker._in_queue, worker._out_queue = _queue.Queue(), _queue.Queue()
        for i, row in enumerate((encoded, plain, plain)):
            worker._in_queue.put((i, row))
        with pytest.raises(RuntimeError, match='stop the worker loop'):
            worker._processor()
        # Two plain rows are fed: the first encodes, the second raises to stop the loop -- so encode is
        # called exactly twice, and EVERY call must carry a messages row (never the pre-encoded one).
        assert worker.template.encode.call_count == 2
        assert all(call.args[0] == plain for call in worker.template.encode.call_args_list)
        served = [worker._out_queue.get() for _ in range(2)]
        assert (0, encoded) in served
        assert (1, {'input_ids': [4, 5], 'labels': [4, 5], 'length': 2}) in served

    @patch('swift.dev.dataset.IterablePackingDataset')
    def test_streaming_packing(self, MockIterPacking):
        from swift.dev.builder.dataset import _pack
        mock_instance = MagicMock()
        MockIterPacking.return_value = mock_instance
        dataset = make_encoded_dataset(20)
        template = make_mock_template(max_length=512)
        result = _pack(
            dataset, template, streaming=True, packing_length=256, packing_strategy='binpack', num_proc=1, strict=False)
        MockIterPacking.assert_called_once()
        assert result == mock_instance

    @patch('swift.dev.dataset.packing.PackingDataset')
    def test_default_packing_length_falls_back_to_template(self, MockPacking):
        from swift.dev.builder.dataset import _pack
        MockPacking.return_value = MagicMock()
        # Raw (messages) rows route to the plain PackingDataset; the patch targets the module the
        # router binds (packing_dataset_class reads swift.dev.dataset.packing's globals).
        dataset = make_mock_dataset(20)
        template = make_mock_template(max_length=1024)
        _pack(
            dataset,
            template,
            streaming=False,
            packing_length=None,
            packing_strategy='binpack',
            num_proc=1,
            strict=False)
        assert MockPacking.call_args[1]['packing_length'] == 1024


# === TestBuildDatasetEncode (encode flag + pack dependency) ===


class TestBuildDatasetEncode:
    """build_dataloaders's encode flag and its interaction with packing.

    encode=False is the RL path (defer tokenization to rollout); it must return the raw dataset
    unencoded, and it must fail fast when combined with map-style packing (which needs the `lengths`
    column that only encoding writes).
    """

    def _configs(self, *, packing=False, streaming=False):
        from swift.dev.config import DatasetConfig, DistributedConfig, TrainConfig
        dc = DatasetConfig(dataset=['d'], packing=packing, streaming=streaming)
        return dc, TrainConfig(), DistributedConfig()

    @patch('twinkle.dataloader.DataLoader')
    @patch('swift.dev.builder.dataset._encode')
    @patch('swift.dev.dataset.load_dataset')
    def test_encode_false_skips_encoding(self, mock_load, mock_encode, mock_build_dl):
        from swift.dev.builder.dataset import build_dataloaders
        raw = make_mock_dataset(10)
        mock_load.return_value = (raw, None)
        mock_build_dl.return_value = 'LOADER'
        template = make_mock_template()
        dc, tc, dist = self._configs()
        train_loader, val_loader = build_dataloaders(dc, template, tc, dist, encode=False)
        # _encode must NOT be called; the raw dataset is passed straight to the dataloader.
        mock_encode.assert_not_called()
        assert mock_build_dl.call_args[0][0] is raw
        assert train_loader == 'LOADER' and val_loader is None

    @patch('twinkle.dataloader.DataLoader')
    @patch('swift.dev.builder.dataset._encode')
    @patch('swift.dev.dataset.load_dataset')
    def test_encode_true_encodes(self, mock_load, mock_encode, mock_build_dl):
        from swift.dev.builder.dataset import build_dataloaders
        raw = make_mock_dataset(10)
        mock_load.return_value = (raw, None)
        mock_encode.return_value = 'ENCODED'
        mock_build_dl.return_value = 'LOADER'
        template = make_mock_template()
        dc, tc, dist = self._configs()
        dc.dataloader_num_workers = 0
        collate_fn = object()
        build_dataloaders(dc, template, tc, dist, encode=True, collate_fn=collate_fn)
        mock_encode.assert_called_once()
        assert mock_build_dl.call_args[0][0] == 'ENCODED'
        assert mock_build_dl.call_args.kwargs['collate_fn'] is collate_fn

    @patch('twinkle.dataloader.DataLoader')
    @patch('swift.dev.dataset.load_dataset')
    def test_encode_false_with_map_packing_raises(self, mock_load, mock_build_dl):
        from swift.dev.builder.dataset import build_dataloaders
        mock_load.return_value = (make_mock_dataset(10), None)
        template = make_mock_template()
        dc, tc, dist = self._configs(packing=True, streaming=False)
        with pytest.raises(ValueError, match='requires streaming=True'):
            build_dataloaders(dc, template, tc, dist, encode=False)

    @patch('swift.dev.builder.dataset._pack', return_value='PACKED')
    @patch('twinkle.dataloader.DataLoader')
    @patch('swift.dev.dataset.load_dataset')
    def test_encode_false_with_streaming_packing_ok(self, mock_load, mock_build_dl, mock_pack):
        from swift.dev.builder.dataset import build_dataloaders
        raw = make_mock_dataset(10)
        mock_load.return_value = (raw, None)
        template = make_mock_template()
        dc, tc, dist = self._configs(packing=True, streaming=True)
        # streaming packing encodes raw rows itself -> encode=False is legal; _pack gets the raw ds.
        build_dataloaders(dc, template, tc, dist, encode=False)
        assert mock_pack.call_args[0][0] is raw


# === TestBuildDatasetLoadOnce (single load) + kwargs/shuffle ===


class TestBuildDatasetLoadOnce:
    """build_dataloaders must load the raw data once and pass the full legacy kwargs / shuffle semantics."""

    def _configs(self, **dc_kw):
        from swift.dev.config import DatasetConfig, DistributedConfig, TrainConfig
        return DatasetConfig(**dc_kw), TrainConfig(), DistributedConfig()

    @patch('twinkle.dataloader.DataLoader', return_value='L')
    @patch('swift.dev.builder.dataset._encode', return_value='E')
    @patch('swift.dev.dataset.load_dataset')
    def test_split_val_loads_once(self, mock_load, _enc, _dl):
        """Val split off via split_dataset_ratio must NOT re-load: exactly one load_dataset call."""
        from swift.dev.builder.dataset import build_dataloaders
        mock_load.return_value = (make_mock_dataset(10), make_mock_dataset(2))
        dc, tc, dist = self._configs(dataset=['d'], split_dataset_ratio=0.2)
        train_loader, val_loader = build_dataloaders(dc, make_mock_template(), tc, dist)
        assert mock_load.call_count == 1
        assert train_loader == 'L' and val_loader == 'L'

    @patch('twinkle.dataloader.DataLoader', return_value='L')
    @patch('swift.dev.builder.dataset._encode', return_value='E')
    @patch('swift.dev.dataset.load_dataset')
    def test_separate_val_dataset_loads_twice(self, mock_load, _enc, _dl):
        """A separate val_dataset is a distinct source -> legacy loads it with its own call."""
        from swift.dev.builder.dataset import build_dataloaders
        mock_load.side_effect = [
            (make_mock_dataset(10), None),  # train
            (None, make_mock_dataset(3)),  # separate val (split_ratio=1.0)
        ]
        dc, tc, dist = self._configs(dataset=['d'], val_dataset=['v'])
        build_dataloaders(dc, make_mock_template(), tc, dist)
        assert mock_load.call_count == 2
        # train load uses dataset_shuffle; val load uses val_dataset_shuffle + split_ratio=1.0
        assert mock_load.call_args_list[0].kwargs['shuffle'] is True
        assert mock_load.call_args_list[1].kwargs['shuffle'] is False
        assert mock_load.call_args_list[1].kwargs['split_dataset_ratio'] == 1.0

    @patch('twinkle.dataloader.DataLoader', return_value='L')
    @patch('swift.dev.builder.dataset._encode', return_value='E')
    @patch('swift.dev.dataset.load_dataset')
    def test_full_kwargs_forwarded(self, mock_load, _enc, _dl):
        """All legacy get_dataset_kwargs keys must reach load_dataset."""
        from swift.dev.builder.dataset import build_dataloaders
        mock_load.return_value = (make_mock_dataset(10), None)
        dc, tc, dist = self._configs(
            dataset=['d'],
            interleave_prob=[0.5, 0.5],
            columns={'a': 'b'},
            model_name=['n'],
            use_hf=True,
            dataset_revision='v2')
        build_dataloaders(dc, make_mock_template(), tc, dist)
        kw = mock_load.call_args.kwargs
        for key in ('interleave_prob', 'stopping_strategy', 'shuffle_buffer_size', 'columns', 'use_hf', 'hub_token',
                    'dataset_revision', 'download_mode', 'model_name', 'model_author'):
            assert key in kw, f'{key} not forwarded to load_dataset'
        assert kw['interleave_prob'] == [0.5, 0.5]
        assert kw['columns'] == {'a': 'b'}
        assert kw['use_hf'] is True
        assert kw['dataset_revision'] == 'v2'
        # The dev dataset framework has no switch for these two -- forwarding them would be a TypeError.
        assert 'remove_unused_columns' not in kw and 'disable_auto_column_mapping' not in kw

    @patch('twinkle.dataloader.DataLoader', return_value='L')
    @patch('swift.dev.builder.dataset._encode', return_value='E')
    @patch('swift.dev.dataset.load_dataset')
    def test_unsupported_column_knobs_are_refused(self, mock_load, _enc, _dl):
        """dev already behaves the way both defaults ask for, so a non-default request must fail rather
        than be accepted and ignored (which would silently train on a different set of columns)."""
        from swift.dev.builder.dataset import build_dataloaders
        mock_load.return_value = (make_mock_dataset(10), None)
        for kwargs, message in (({
                'remove_unused_columns': False
        }, 'remove_unused_columns=False is not supported'), ({
                'disable_auto_column_mapping': True
        }, 'disable_auto_column_mapping=True is not supported')):
            dc, tc, dist = self._configs(dataset=['d'], **kwargs)
            with pytest.raises(ValueError, match=message):
                build_dataloaders(dc, make_mock_template(), tc, dist)

    @patch('twinkle.dataloader.DataLoader', return_value='L')
    @patch('swift.dev.builder.dataset._encode', return_value='E')
    @patch('swift.dev.dataset.load_dataset')
    def test_load_time_vs_dataloader_shuffle(self, mock_load, _enc, mock_dl):
        """dataset_shuffle drives the load-time shuffle; train_dataloader_shuffle drives the sampler."""
        from swift.dev.builder.dataset import build_dataloaders
        from swift.dev.config import DatasetConfig, DistributedConfig, TrainConfig
        mock_load.return_value = (make_mock_dataset(10), None)
        dc = DatasetConfig(dataset=['d'], dataset_shuffle=True)
        tc = TrainConfig()
        dc.train_dataloader_shuffle = False
        build_dataloaders(dc, make_mock_template(), tc, DistributedConfig())
        # load-time shuffle = dataset_shuffle (True)
        assert mock_load.call_args.kwargs['shuffle'] is True
        # dataloader-sampler shuffle = train_dataloader_shuffle (False), decoupled from load-time
        assert mock_dl.call_args.kwargs['shuffle'] is False


# === TestTwinkleLoaderLayout (who shards, and how wide the batch is: config-derived, no env probe) ===


class TestTwinkleLoaderLayout:
    """_twinkle_loader_layout decides the loader's batch WIDTH and whether it self-shards by DP
    rank, from DistributedConfig (mode + the layout's card count) only -- never from env (on the driver
    TWINKLE_MODE is unset even in ray mode, so an env probe would double-shard against slice_dp).
    twinkle's DataLoader takes the GLOBAL batch and slices it across DP ranks; a wrong width
    silently trains on a fraction of the intended batch.
    """

    def _dc(self, **kw):
        from swift.dev.config import DistributedConfig
        return DistributedConfig(**kw)

    def test_local_passes_the_mesh_and_the_global_batch(self, monkeypatch):
        """local: the loader owns DP sharding, so it gets the mesh and per_device*dp as the width."""
        from swift.dev.builder.dataset import _twinkle_loader_layout
        monkeypatch.setenv('RANK', '0')
        monkeypatch.setenv('WORLD_SIZE', '4')
        global_batch, mesh = _twinkle_loader_layout(
            self._dc(backend='megatron', mode='local', parallel_spec='dp2tp2', tensor_model_parallel_size=2), 2)
        assert mesh is not None and mesh.data_world_size == 2  # 4 GPUs / tp=2
        assert global_batch == 4, 'global batch must be per_device * dp_world_size'

    def test_ray_gets_no_mesh(self, monkeypatch):
        """ray: DP scatter happens later in forward_backward(dispatch='slice_dp'), so the driver loader
        must NOT self-shard -- only the global WIDTH matters here."""
        from swift.dev.builder.dataset import _twinkle_loader_layout
        monkeypatch.setenv('RANK', '0')
        monkeypatch.setenv('WORLD_SIZE', '4')
        global_batch, mesh = _twinkle_loader_layout(self._dc(backend='megatron', mode='ray', parallel_spec='dp4'), 2)
        assert mesh is None
        assert global_batch == 8  # dp == 4 (no tp/pp/cp)

    def test_single_process_keeps_the_per_device_batch(self):
        """No declared card count -> no DP layout to size: the width is the per-device batch, unscaled."""
        from swift.dev.builder.dataset import _twinkle_loader_layout
        assert _twinkle_loader_layout(self._dc(backend='hf', mode='local'), 3) == (3, None)


# === TestDropLast (partial-batch policy is a backend contract, not a preference) ===


class TestDropLast:
    """drop_last must follow the backend's batch-size contract, matching legacy on both paths:
    on Megatron both splits drop the remainder (the train sampler discards unconditionally, the
    val sampler defaults drop_last=True); the transformers path defers to dataloader_drop_last
    (default False). Micro-batch tails follow this policy independently of the GA batch count.
    """

    def _dc(self, **kw):
        from swift.dev.config import DistributedConfig
        return DistributedConfig(**kw)

    def test_megatron_train_drops_remainder(self):
        from swift.dev.builder.dataset import _drop_last
        assert _drop_last(self._dc(backend='megatron', mode='local'), ) is True

    def test_megatron_ray_drops_remainder(self):
        from swift.dev.builder.dataset import _drop_last

        # The global-batch invariant holds regardless of who performs the DP scatter, so ray mode
        # must not differ from local here (unlike _twinkle_loader_layout, which does).
        assert (_drop_last(self._dc(backend='megatron', mode='ray'), ) is True)

    def test_hf_train_does_not_drop_remainder(self):
        from swift.dev.builder.dataset import _drop_last

        # legacy defers to TrainingArguments.dataloader_drop_last, whose default is False. Flipping
        # this globally would silently discard training samples on the transformers path.
        assert (_drop_last(self._dc(backend='hf', mode='local'), ) is False)

    def test_megatron_eval_also_drops_matching_legacy(self):
        from swift.dev.builder.dataset import _drop_last

        # legacy's val sampler defaults drop_last=True, so megatron eval drops the remainder too;
        # _drop_last is a pure backend decision.
        assert _drop_last(self._dc(backend='megatron', mode='local')) is True

    def test_hf_eval_keeps_remainder(self):
        from swift.dev.builder.dataset import _drop_last

        # Unchanged on the transformers path: legacy defers to dataloader_drop_last (default False).
        assert _drop_last(self._dc(backend='hf', mode='local')) is False  # eval keeps the remainder too

    @pytest.mark.parametrize('drop_last', [False, True])
    @patch('twinkle.dataloader.DataLoader', return_value='L')
    @patch('swift.dev.builder.dataset._encode', return_value='E')
    @patch('swift.dev.dataset.load_dataset')
    def test_build_dataloaders_forwards_drop_last_per_split(self, mock_load, _enc, mock_dl, drop_last):
        """build_dataloaders must actually pass the per-split drop_last policy down to the loader."""
        from swift.dev.builder.dataset import build_dataloaders
        from swift.dev.config import DatasetConfig, DistributedConfig, TrainConfig

        for backend in ('megatron', 'hf'):
            mock_dl.reset_mock()
            mock_load.return_value = (make_mock_dataset(10), make_mock_dataset(3))
            # A layout is mandatory on the Megatron path (build_device_mesh fails fast without
            # it); harmless on hf, so pass it for both to keep the two cases symmetric.
            build_dataloaders(
                DatasetConfig(dataset=['d'], dataloader_drop_last=drop_last),
                make_mock_template(),
                TrainConfig(),
                DistributedConfig(backend=backend, mode='local', parallel_spec='dp1'),
            )
            train_call, eval_call = mock_dl.call_args_list
            assert train_call.kwargs['drop_last'] is (drop_last or backend == 'megatron')
            assert eval_call.kwargs['drop_last'] is (drop_last or backend == 'megatron')

    @pytest.mark.parametrize(
        'backend,mode,dp,count',
        [
            ('hf', 'local', 1, 10),
            ('megatron', 'local', 1, 10),
            ('megatron', 'ray', 2, 18),
        ],
    )
    def test_dataset_size_need_not_be_a_multiple_of_ga(self, backend, mode, dp, count):
        from swift.dev.builder.dataset import build_dataloaders
        from swift.dev.config import DatasetConfig, DistributedConfig, TrainConfig

        with patch(
                'swift.dev.dataset.load_dataset',
                return_value=(make_mock_dataset(count), None)), patch('twinkle.dataloader.DataLoader') as loader:
            build_dataloaders(
                DatasetConfig(dataset=['d']),
                make_mock_template(),
                TrainConfig(per_device_train_batch_size=2, gradient_accumulation_steps=4),
                DistributedConfig(backend=backend, mode=mode, parallel_spec=f'dp{dp}'),
                encode=False,
            )
            loader.assert_called_once()


# === TestShardedBatchSampler (DP semantics of the twinkle dataloader's per-rank slicing) ===


class ShardedBatchSamplerCase:
    """Shared construction for the DP-slicing tests: one real DeviceMesh per rank coordinate.

    Not named Test* on purpose -- pytest would re-collect the shared helpers as a case of their own.
    """

    @staticmethod
    def mesh(rank, world, monkeypatch):
        from swift.dev.builder import build_parallel_mesh
        from swift.dev.config import DistributedConfig
        monkeypatch.setenv('RANK', str(rank))
        monkeypatch.setenv('WORLD_SIZE', str(world))
        return build_parallel_mesh(DistributedConfig(backend='megatron', mode='local', parallel_spec=f'dp{world}'))

    @staticmethod
    def indices(mesh, *, total, global_batch, shuffle=False, **kw):
        """The indices one rank reads, through the same sampler stack twinkle's DataLoader builds."""
        from torch.utils.data import BatchSampler
        from twinkle.dataloader.epoch_sampler import EpochSampler
        from twinkle.dataloader.sharded_batch_sampler import ShardedBatchSampler
        base = BatchSampler(EpochSampler(total, shuffle=shuffle, data_seed=0), batch_size=global_batch, drop_last=False)
        sampler = ShardedBatchSampler(base, mesh, dataset_length=total, batch_size=global_batch, data_seed=0, **kw)
        # the sampler yields SampleIndex(index, epoch) now; these assertions are index arithmetic
        return [getattr(idx, 'index', idx) for batch in sampler for idx in batch]


class TestShardedBatchSampler(ShardedBatchSamplerCase):
    """twinkle's ShardedBatchSampler must shard the data across DP ranks with NO overlap and NO
    gap: each rank takes its own slice of every GLOBAL batch. Simulated with two real DeviceMeshes
    (no GPU, no distributed init); shuffle=False keeps the expected order deterministic. That the
    DP coordinate itself is right under tp*pp*cp>1 is covered by
    test_mesh_dp_matches_megatron_rank_generator.
    """

    def test_slices_each_global_batch_across_dp_ranks(self, monkeypatch):
        total, global_batch, world = 40, 4, 2
        idx = {
            rank: self.indices(self.mesh(rank, world, monkeypatch), total=total, global_batch=global_batch)
            for rank in range(world)
        }
        assert idx[0] and idx[1], f'empty shard: {idx}'
        assert set(idx[0]).isdisjoint(idx[1]), f'DP shards overlap (data replicated?): {idx}'
        assert set(idx[0]) | set(idx[1]) == set(range(total)), \
            f'DP shards do not cover the dataset: union={sorted(set(idx[0]) | set(idx[1]))}'
        # DeviceMesh.get_slice hands each rank a CONTIGUOUS share of every global batch, so with
        # shuffle=False rank 0 reads 0,1 then 4,5 then 8,9 ... -- half the global width per step.
        assert len(idx[0]) == total // world
        assert idx[0][:4] == [0, 1, 4, 5], f'rank 0 did not take its half of each batch: {idx[0][:8]}'


class TestGroupByLength:
    """group_by_length: length-grouped batching (cut padding), mirroring legacy swift which reads
    a `lengths` column off the eagerly-encoded train dataset (trainers/mixin.py:1306-1309) and
    disables it for eval (_disable_group_by_length)."""

    def test_extract_lengths_reads_column(self):
        """_extract_lengths returns the eager `lengths` column verbatim."""
        from swift.dev.builder.dataset import _extract_lengths
        enc = make_encoded_dataset(num_samples=16)
        lengths = _extract_lengths(enc)
        assert lengths == list(enc['lengths'])

    def test_extract_lengths_fail_fast_when_no_column(self):
        """Lazy/streaming datasets have no `lengths` column -> actionable ValueError, not KeyError."""
        from swift.dev.builder.dataset import _extract_lengths
        no_len = HfDataset.from_dict({'input_ids': [[1, 2, 3]] * 4})
        with pytest.raises(ValueError, match='requires a `lengths` column'):
            _extract_lengths(no_len)

    def test_group_by_length_batches_similar_lengths(self):
        """With group_by_length + lengths, batches must contain similar-length samples: the mean
        intra-batch length spread must be far below a random-batching baseline (grouping happens
        within mega-batches, so no perfect global sorting is claimed; needs enough samples to bite)."""
        import random as _random
        from twinkle.dataloader import DataLoader as TwinkleDataLoader
        _random.seed(0)
        lengths = [_random.randint(10, 1000) for _ in range(200)]

        def _mean_batch_spread(gbl: bool):
            loader = TwinkleDataLoader(
                SimpleMapDataset(len(lengths)),
                batch_size=8,
                shuffle=True,
                group_by_length=gbl,
                lengths=(lengths if gbl else None),
                data_seed=0)
            spreads = []
            for batch in loader:
                sample_lengths = [lengths[int(row['input_ids'][0])] for row in batch]
                spreads.append(max(sample_lengths) - min(sample_lengths))
            return sum(spreads) / len(spreads)

        grouped_spread = _mean_batch_spread(True)
        random_spread = _mean_batch_spread(False)
        # length-grouping must cut the average within-batch length spread substantially.
        assert grouped_spread < random_spread * 0.5, (f'group_by_length did not reduce intra-batch length spread '
                                                      f'(grouped={grouped_spread:.1f} vs random={random_spread:.1f})')

    def test_group_by_length_requires_lengths(self):
        """twinkle's DataLoader guard: group_by_length=True without lengths -> ValueError at build time,
        not once a run has already loaded a model and started."""
        from twinkle.dataloader import DataLoader as TwinkleDataLoader
        with pytest.raises(ValueError, match='group_by_length needs'):
            TwinkleDataLoader(SimpleMapDataset(8), batch_size=4, shuffle=True, group_by_length=True, lengths=None)


class TestDataSharding(ShardedBatchSamplerCase):
    """data_sharding (Megatron-only): shuffle WITHIN a DP shard instead of globally-then-slice.
    Opt-in: the default path keeps the global permutation.
    """

    def test_data_sharding_keeps_each_rank_in_its_own_contiguous_bucket(self, monkeypatch):
        """shard-then-shuffle: rank r draws only from its own contiguous block, and the two ranks
        together still cover the dataset exactly once (no overlap, no loss)."""
        total, dp_world = 40, 2
        per_rank = total // dp_world
        idx = {}
        for rank in range(dp_world):
            idx[rank] = self.indices(
                self.mesh(rank, dp_world, monkeypatch), total=total, global_batch=4, shuffle=True, data_sharding=True)
            expected = set(range(rank * per_rank, (rank + 1) * per_rank))
            assert set(idx[rank]) == expected, (
                f'rank {rank} left its bucket: got {sorted(set(idx[rank]))}, expected {sorted(expected)}')
        assert set(idx[0]).isdisjoint(idx[1])
        assert set(idx[0]) | set(idx[1]) == set(range(total))

    def test_data_sharding_shuffles_within_the_bucket(self, monkeypatch):
        """It must still be a shuffle -- a contiguous bucket read in order would defeat the purpose."""
        order = self.indices(self.mesh(0, 2, monkeypatch), total=40, global_batch=4, shuffle=True, data_sharding=True)
        assert order != sorted(order), 'data_sharding did not shuffle within the bucket'

    def test_data_sharding_off_uses_global_permutation(self, monkeypatch):
        """With data_sharding=False the sampler slices a GLOBAL permutation, so a rank's indices
        are NOT confined to a contiguous bucket."""
        order = self.indices(self.mesh(0, 2, monkeypatch), total=40, global_batch=4, shuffle=True)
        assert not set(order).issubset(set(range(20))), \
            'data_sharding=False should draw from the whole dataset, not one contiguous bucket'

    def test_data_sharding_needs_the_dp_layout(self):
        """Without a device_mesh there are no buckets to shard into -> fail, never silently ignore."""
        from twinkle.dataloader.sharded_batch_sampler import ShardedBatchSampler
        with pytest.raises(ValueError, match='data_sharding needs'):
            ShardedBatchSampler(None, None, data_sharding=True, dataset_length=40, batch_size=4)

    @patch('swift.dev.builder.dataset._encode', return_value='E')
    @patch('swift.dev.dataset.load_dataset')
    def test_build_dataloaders_downgrades_data_sharding_under_group_by_length(self, mock_load, _enc, monkeypatch,
                                                                              caplog):
        """Length grouping needs the global order, so the pair is mutually exclusive;
        build_dataloaders downgrades data_sharding with a warning rather than failing, and must SAY so."""
        import logging

        from swift.dev.builder.dataset import build_dataloaders
        from swift.dev.config import DatasetConfig, DistributedConfig, TrainConfig
        mock_load.return_value = (make_encoded_dataset(16), None)
        monkeypatch.setattr('swift.dev.builder.dataset._extract_lengths', lambda enc: list(range(16)))
        with patch('twinkle.dataloader.DataLoader', return_value='L') as mock_dl, \
                caplog.at_level(logging.WARNING, logger='swift.dev.builder.dataset'):
            build_dataloaders(
                DatasetConfig(dataset=['d'], data_sharding=True, group_by_length=True), make_mock_template(),
                TrainConfig(), DistributedConfig(backend='megatron', mode='local', parallel_spec='dp1'))
        assert mock_dl.call_args.kwargs['data_sharding'] is False
        assert mock_dl.call_args.kwargs['group_by_length'] is True
        assert 'data_sharding=False' in caplog.text


# === TestDataLoaderResumeContract ===


class TestDataLoaderResumeContract:
    """The resume contract: ``get_state()`` reports consumed_train_samples + resume_epoch, and
    ``skip_consumed_samples()`` makes the NEXT pass continue from exactly there. Read through
    get_state() on purpose: in ray mode the driver holds a remote handle whose attributes live in
    the worker -- an attribute read would silently report 0 and lose the position.
    """

    def _loader(self, size=20, batch_size=4):
        from twinkle.dataloader import DataLoader as TwinkleDataLoader
        return TwinkleDataLoader(SimpleMapDataset(size), batch_size=batch_size, shuffle=False)

    def test_fresh_state_is_zero(self):
        state = self._loader().get_state()
        assert state['consumed_train_samples'] == 0 and state['epoch'] == 0 and state['offset'] == 0

    def test_iterating_counts_consumed_samples(self):
        loader = self._loader(20, 4)
        assert len(list(loader)) == 5
        assert loader.get_state()['consumed_train_samples'] == 20

    def test_skip_resumes_mid_epoch(self):
        """8 of 20 samples consumed -> the next pass reads the remaining 12 (3 batches of 4)."""
        loader = self._loader(20, 4)
        loader.skip_consumed_samples(8)
        state = loader.get_state()
        assert state['consumed_train_samples'] == 8 and state['epoch'] == 0
        assert len(list(loader)) == 3
        assert loader.get_state()['consumed_train_samples'] == 20

    def test_skip_decomposes_into_epoch_and_offset(self):
        """A cross-epoch count is split into the loop's start epoch (train_loop.resume reads
        resume_epoch) and an offset within it, so a resumed multi-epoch run neither replays finished
        epochs nor -- as a linear index skip would -- reads nothing at all."""
        loader = self._loader(20, 4)
        loader.skip_consumed_samples(48)  # two full epochs + 8
        assert loader.get_state()['epoch'] == 2
        assert len(list(loader)) == 3

    def test_skip_applies_to_the_next_pass_only(self):
        """Left in place, the skip would drop the same head of the dataset in every later epoch."""
        loader = self._loader(20, 4)
        loader.skip_consumed_samples(8)
        assert len(list(loader)) == 3
        assert len(list(loader)) == 5


# === TestResumeGuards ===


class TestEpochReshuffle:
    """The per-epoch reshuffle contract: the offline loop calls set_epoch(epoch) each epoch and
    twinkle's EpochSampler derives its shuffle seed as base_seed + epoch, so the order must change
    per epoch (a dropped set_epoch silently trains every epoch on the identical order).
    """

    def _indices(self, epoch, seed=42, size=40, batch_size=4):
        from twinkle.dataloader.epoch_sampler import EpochSampler
        s = EpochSampler(size, shuffle=True, data_seed=seed, batch_size=batch_size)
        s.set_epoch(epoch)
        return list(s)

    def test_different_epochs_reshuffle(self):
        # epoch 0 and epoch 1 must NOT produce the same order.
        assert self._indices(0) != self._indices(1)

    def test_set_epoch_is_reproducible(self):
        # set_epoch(e) must be deterministic: same epoch -> same order (bit-identical).
        assert self._indices(3) == self._indices(3)

    def test_each_epoch_matches_independent_set_epoch(self):
        # The order at epoch e must equal an independently constructed sampler set to e.
        for e in (0, 1, 2):
            assert self._indices(e) == self._indices(e)

    def test_no_shuffle_is_natural_order(self):
        """shuffle=False must yield natural sequential order, stable across epochs: the
        dev-vs-legacy Megatron loss comparison relies on both backends seeing the same samples
        in the same order.
        """
        from twinkle.dataloader.epoch_sampler import EpochSampler
        size, batch_size = 40, 4
        s = EpochSampler(size, shuffle=False, data_seed=42, batch_size=batch_size)
        order = list(s)
        assert order == list(range(size)), f'shuffle=False reordered samples: {order[:8]}...'
        # Order is stable across epochs too (no per-epoch reshuffle when shuffle=False).
        s.set_epoch(1)
        assert list(s) == list(range(size))

    @pytest.mark.parametrize('world,tp,pp,cp', [(2, 1, 1, 1), (4, 2, 1, 1), (4, 1, 2, 1), (4, 1, 1, 2), (8, 2, 2, 1),
                                                (8, 2, 1, 2)])
    def test_mesh_dp_matches_megatron_rank_generator(self, world, tp, pp, cp, monkeypatch):
        """The DeviceMesh's DP coordinate must equal the DP rank Megatron's own RankGenerator
        assigns: the dataloader shards by the mesh's DP rank while the model initializes mpu from
        the same mesh, so a disagreement under TP/PP/CP silently feeds identical-data ranks
        different data. Needs no GPU and no distributed init.
        """
        from megatron.core.parallel_state import RankGenerator

        from swift.dev.builder import build_parallel_mesh
        from swift.dev.config import DistributedConfig

        dc = DistributedConfig(
            backend='megatron',
            mode='local',
            parallel_spec=f'dp{world // (tp * pp * cp)}tp{tp}pp{pp}cp{cp}',
            tensor_model_parallel_size=tp,
            pipeline_model_parallel_size=pp,
            context_parallel_size=cp)
        mesh_rank, order, dp_size = {}, None, None
        for rank in range(world):
            monkeypatch.setenv('RANK', str(rank))
            monkeypatch.setenv('WORLD_SIZE', str(world))
            mesh = build_parallel_mesh(dc)
            mesh_rank[rank] = mesh.dp_rank
            order, dp_size = mesh.order, mesh.dp_world_size

        # Megatron's DP rank of a global rank == its index inside its own DP group.
        groups = RankGenerator(tp=tp, ep=1, dp=world // (tp * pp * cp), pp=pp, cp=cp, order=order).get_ranks('dp')
        megatron_rank = {r: i for g in groups for i, r in enumerate(g)}

        assert dp_size == world // (tp * pp * cp)
        assert mesh_rank == megatron_rank, (f'mesh DP coordinate disagrees with Megatron (order={order}): '
                                            f'mesh={mesh_rank} megatron={megatron_rank} groups={groups}')


class TestResumeGuards:

    def test_streaming_resume_skips_by_reading(self):
        """Streaming resume: skip_consumed_samples fast-forwards an iterable by reading past the
        consumed rows, so a resumed stream continues at the right offset (the epoch count alone
        is unrestorable)."""
        from torch.utils.data import IterableDataset
        from twinkle.dataloader import DataLoader as TwinkleDataLoader

        class Counting(IterableDataset):

            def __init__(self, size):
                self.size = size

            def __iter__(self):
                for i in range(self.size):
                    yield {'i': i}

        loader = TwinkleDataLoader(Counting(20), batch_size=4, shuffle=False)
        loader.skip_consumed_samples(8)
        assert loader.get_state()['consumed_train_samples'] == 8
        remaining = [row['i'] for batch in loader for row in batch]
        assert remaining == [8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19], \
            'the resumed stream must continue at the consumed offset, not replay or skip past it'

    def test_streaming_still_refuses_a_cached_dataset(self):
        """A save_to_disk cache is map-style and cannot enter the streaming pipeline."""
        from swift.dev.config import DatasetConfig
        from swift.dev.config.validate import _check_streaming
        with pytest.raises(ValueError, match='cached_dataset does not support streaming'):
            _check_streaming(DatasetConfig(streaming=True, cached_dataset=['c']))


# === TestValidateConfigs (cross-config rules; pure function of the Configs, no I/O) ===


class TestValidateConfigs:
    """validate_configs is the single seam for constraints spanning several atomic Configs.

    Each rule exists to turn a SILENTLY-IGNORED knob into an actionable error: the user believing a
    feature is on while it does nothing is worse than a failed launch.
    """

    def _configs(self, **overrides):
        from swift.dev.config import DatasetConfig, DistributedConfig, ModelConfig, TemplateConfig, TrainConfig
        kw = {
            'model_config': ModelConfig(model='dummy'),
            'template_config': TemplateConfig(template='qwen2_5'),
            'dataset_config': DatasetConfig(dataset=['dummy']),
            'train_config': TrainConfig(),
            'distributed_config': DistributedConfig(backend='hf'),
        }
        kw.update(overrides)
        return kw

    def _validate(self, **overrides):
        from swift.dev.config import validate_configs
        validate_configs(**self._configs(**overrides))

    def test_defaults_pass(self):
        """A default config set must validate -- the rules may not block the common path."""
        self._validate()

    # --- mutual exclusion: group_by_length ---

    def test_group_by_length_rejects_padding_free(self):
        """padding_free already removes all padding, so length grouping buys nothing and raises
        peak activation memory. Legacy Megatron rejected this; we enforce it on BOTH backends
        because padding_free is the same Template._data_collator path on each."""
        from swift.dev.config import DatasetConfig, TemplateConfig
        with pytest.raises(ValueError, match='incompatible with padding_free'):
            self._validate(
                dataset_config=DatasetConfig(dataset=['d'], group_by_length=True, lazy_tokenize=False),
                template_config=TemplateConfig(template='qwen2_5', padding_free=True))

    def test_group_by_length_rejects_padding_free_on_megatron_too(self):
        """Same rule on the Megatron backend (where padding_free defaults to True)."""
        from swift.dev.config import DatasetConfig, DistributedConfig, TemplateConfig
        with pytest.raises(ValueError, match='incompatible with padding_free'):
            self._validate(
                dataset_config=DatasetConfig(dataset=['d'], group_by_length=True, lazy_tokenize=False),
                template_config=TemplateConfig(template='qwen2_5', padding_free=True),
                distributed_config=DistributedConfig(backend='megatron'))

    def test_group_by_length_rejects_packing(self):
        """packing bin-packs to ~packing_length (a stronger form of length organisation)."""
        from swift.dev.config import DatasetConfig
        with pytest.raises(ValueError, match='incompatible with packing'):
            self._validate(
                dataset_config=DatasetConfig(dataset=['d'], group_by_length=True, packing=True, lazy_tokenize=False))

    def test_group_by_length_rejects_streaming(self):
        """streaming has no `lengths` column."""
        from swift.dev.config import DatasetConfig
        with pytest.raises(ValueError, match='requires a map-style dataset'):
            self._validate(dataset_config=DatasetConfig(dataset=['d'], group_by_length=True, streaming=True))

    def test_group_by_length_rejects_lazy_tokenize(self):
        """`lengths` is only written by the EAGER encode; report the cause, not a missing column."""
        from swift.dev.config import DatasetConfig
        with pytest.raises(ValueError, match='requires lazy_tokenize=False'):
            self._validate(dataset_config=DatasetConfig(dataset=['d'], group_by_length=True, lazy_tokenize=True))

    # --- data_sharding ---

    def test_data_sharding_requires_shuffle(self):
        """data_sharding only changes the SCOPE of the reshuffle -> useless without shuffling."""
        from swift.dev.config import DatasetConfig, DistributedConfig
        with pytest.raises(ValueError, match='requires train_dataloader_shuffle=True'):
            self._validate(
                dataset_config=DatasetConfig(dataset=['d'], data_sharding=True, train_dataloader_shuffle=False),
                distributed_config=DistributedConfig(backend='megatron'))

    def test_data_sharding_with_group_by_length_is_not_fatal(self):
        """Legacy downgrades this pair with a warning (batch_sampler.py:86-90). Existing Megatron
        scripts setting both must keep launching -- build_dataloaders performs the downgrade."""
        from swift.dev.config import DatasetConfig, DistributedConfig
        self._validate(
            dataset_config=DatasetConfig(dataset=['d'], data_sharding=True, group_by_length=True, lazy_tokenize=False),
            distributed_config=DistributedConfig(backend='megatron'))

    # --- backend-specific knobs ---

    def test_megatron_only_knob_on_hf_backend_raises(self):
        """data_sharding is Megatron-only; on the transformers backend it would be ignored."""
        from swift.dev.config import DatasetConfig
        with pytest.raises(ValueError, match='only implemented by the megatron backend'):
            self._validate(dataset_config=DatasetConfig(dataset=['d'], data_sharding=True))

    def test_hf_only_knob_on_megatron_backend_raises(self):
        """deepspeed is a transformers-path concept; Megatron has its own distributed optimizer."""
        from swift.dev.config import DistributedConfig
        with pytest.raises(ValueError, match='only implemented by the transformers backend'):
            self._validate(distributed_config=DistributedConfig(backend='megatron', deepspeed='zero2'))

    def test_hf_only_galore_knob_on_megatron_backend_raises(self):
        """use_galore lives on TrainConfig (it is an optimizer technique consumed by configure_optimizer),
        so the backend check reads it from there -- Megatron has no GaLore path and must refuse the knob
        rather than silently ignore it."""
        from swift.dev.config import DistributedConfig, TrainConfig
        with pytest.raises(ValueError, match='only implemented by the transformers backend'):
            self._validate(
                distributed_config=DistributedConfig(backend='megatron'), train_config=TrainConfig(use_galore=True))

    def test_tuner_only_knobs_skipped_when_tuner_config_is_none(self):
        """tuner_config=None is full-param training: its knobs cannot be set, so the check must
        skip rather than blow up on a None holder."""
        from swift.dev.config import DistributedConfig
        self._validate(distributed_config=DistributedConfig(backend='megatron'), tuner_config=None)

    def test_normalized_falsy_off_value_is_not_an_opt_in(self):
        """An unset fsdp rewritten post-construction to `[]` is not an opt-in: all falsy values
        count as 'not requested', and a post-construction assignment must not land in
        _explicit_fields -- naming a field IS the opt-in."""
        from swift.dev.config import DistributedConfig
        dc = DistributedConfig(backend='megatron')
        dc.fsdp = []
        assert 'fsdp' not in dc._explicit_fields
        self._validate(distributed_config=dc)

    def test_named_falsy_off_value_is_an_opt_in(self):
        """The other half of the contract: a holder that NAMES fsdp=[] asked for the transformers
        knob on purpose, so the Megatron run is refused even though the value is falsy."""
        from swift.dev.config import DistributedConfig
        with pytest.raises(ValueError, match='only implemented by the transformers backend'):
            self._validate(distributed_config=DistributedConfig(backend='megatron', fsdp=[]))

    def test_real_opt_in_still_caught_for_falsy_defaulted_knob(self):
        """The falsy tolerance above must not swallow a genuine value."""
        from swift.dev.config import DistributedConfig
        with pytest.raises(ValueError, match='only implemented by the transformers backend'):
            self._validate(distributed_config=DistributedConfig(backend='megatron', fsdp='fsdp2'))

    def test_lisa_knob_is_not_claimed_by_the_dev_config(self):
        """LISA stays on the explicitly unsupported legacy CLI surface, not in dev Configs."""
        import dataclasses

        from swift.dev.config import TunerConfig
        from swift.dev.config.validate import _HF_ONLY

        assert 'lisa_activated_layers' not in {field.name for field in dataclasses.fields(TunerConfig)}
        assert not any(holder == 'tuner_config' and field == 'lisa_activated_layers' for holder, field, _ in _HF_ONLY)

    def test_parallel_size_gt_1_on_hf_backend_raises(self):
        """TP/PP/CP/EP > 1 needs Megatron; the transformers path cannot provide that layout.
        Default 1 == disabled, so the sizes are checked by the same _MEGATRON_ONLY table as the
        other single-backend knobs (no separate loop)."""
        from swift.dev.config import DistributedConfig
        with pytest.raises(ValueError, match='only implemented by the megatron backend'):
            self._validate(distributed_config=DistributedConfig(backend='hf', tensor_model_parallel_size=2))

    def test_parallel_size_1_on_hf_backend_passes(self):
        """The off-value (1) must not be mistaken for an opt-in -- for a run that did not NAME it.
        A default HF run leaves the Megatron sizes untouched and must validate."""
        from swift.dev.config import DistributedConfig
        self._validate(distributed_config=DistributedConfig(backend='hf'))

    def test_named_parallel_size_1_on_hf_backend_is_an_opt_in(self):
        """Naming a Megatron-only size asks for that layout even at the off value, so it is
        refused."""
        from swift.dev.config import DistributedConfig
        with pytest.raises(ValueError, match='only implemented by the megatron backend'):
            self._validate(
                distributed_config=DistributedConfig(
                    backend='hf',
                    tensor_model_parallel_size=1,
                    pipeline_model_parallel_size=1,
                    context_parallel_size=1,
                    expert_model_parallel_size=1))

    def test_megatron_backend_accepts_its_own_knobs(self):
        """The positive case: Megatron-only knobs validate on the Megatron backend."""
        from swift.dev.config import DatasetConfig, DistributedConfig
        self._validate(
            dataset_config=DatasetConfig(dataset=['d'], data_sharding=True),
            distributed_config=DistributedConfig(
                backend='megatron', tensor_model_parallel_size=2, sequence_parallel=True))

    # --- table integrity: the _HF_ONLY / _MEGATRON_ONLY rows themselves ---

    def test_single_backend_table_defaults_match_the_config_declarations(self):
        """Every row's 'off value' must equal the field's real dataclass default, or the rule
        silently never fires or fires on every default run; also catches a row naming a field
        that no longer exists.
        """
        import dataclasses

        from swift.dev.config import validate as validate_module
        holders = {
            'model_config': 'ModelConfig',
            'dataset_config': 'DatasetConfig',
            'train_config': 'TrainConfig',
            'distributed_config': 'DistributedConfig',
            'tuner_config': 'TunerConfig',
        }
        import swift.dev.config as configs_module
        tables = {
            '_HF_ONLY': validate_module._HF_ONLY,
            '_MEGATRON_ONLY': getattr(validate_module, '_MEGATRON_ONLY', ())
        }
        problems = []
        for table_name, table in tables.items():
            for holder, field_name, off_value in table:
                cls = getattr(configs_module, holders[holder], None)
                if cls is None:
                    problems.append(f'{table_name}: unknown holder {holder!r}')
                    continue
                fields = {f.name: f for f in dataclasses.fields(cls)}
                if field_name not in fields:
                    problems.append(
                        f'{table_name}: {holders[holder]} has no field {field_name!r} (renamed or removed?)')
                    continue
                declared = fields[field_name].default
                if declared is dataclasses.MISSING:
                    continue  # no simple default to compare against
                if declared != off_value:
                    problems.append(f'{table_name}: {holders[holder]}.{field_name} row says off-value '
                                    f'{off_value!r} but the dataclass default is {declared!r}')
        assert not problems, 'single-backend tables are out of sync with the Configs:\n  ' + \
            '\n  '.join(problems)

    def test_every_hf_only_knob_passes_at_its_off_value_on_megatron(self):
        """A default Megatron run must not trip any _HF_ONLY row; a newly added row must not
        break the default Megatron path unnoticed.
        """
        from swift.dev.config import DistributedConfig, TrainConfig, TunerConfig
        from swift.dev.config import validate as validate_module

        # A DEFAULT run does not name these fields; the table-integrity test pins every off value
        # to the dataclass default, so a bare holder is exactly the default Megatron run.
        for holder, field_name, off_value in validate_module._HF_ONLY:
            if holder == 'train_config':
                overrides = {'train_config': TrainConfig()}
            elif holder == 'tuner_config':
                overrides = {'tuner_config': TunerConfig()}
            elif holder == 'distributed_config':
                overrides = {'distributed_config': DistributedConfig(backend='megatron', parallel_spec='dp1')}
            else:
                continue
            assert getattr(overrides[holder],
                           field_name) == off_value or (not off_value and not getattr(overrides[holder], field_name)), (
                               f'{holder}.{field_name} default drifted from the _HF_ONLY off value {off_value!r}')
            overrides.setdefault('distributed_config', DistributedConfig(backend='megatron', parallel_spec='dp1'))
            self._validate(**overrides)


class TestDatasetRevision:

    def test_v5_load_dataset_revision_precedence_and_local_path(self, tmp_path):
        from swift.dev.dataset.loader.base import DatasetLoader, load_dataset

        class _DefaultRevLoader(DatasetLoader):
            hf_revision = 'default-hf'
            ms_revision = 'default-ms'

        observed = []

        def fake_load(self):
            observed.append((self._dataset_info.dataset, self._dataset_info.source, self._dataset_info.revision))
            return make_mock_dataset(1)

        local_file = tmp_path / 'local.jsonl'
        local_file.write_text('{}\n', encoding='utf-8')

        entries = ['hf://org/ds1@inline-rev', 'hf://org/ds2', str(local_file)]
        with patch('swift.dev.dataset.loader.base.DatasetLoader.use_swift_cache_for_temp_files'), \
                patch('swift.dev.dataset.loader.base.match_dataset_type', return_value=None), \
                patch('swift.dev.dataset.loader.base.get_dataset_loader', return_value=_DefaultRevLoader), \
                patch.object(_DefaultRevLoader, 'load', new=fake_load):
            load_dataset(entries, use_hf=True, dataset_revision='cli-rev')
            load_dataset('hf://org/ds3', use_hf=True, dataset_revision='  ')

        assert observed == [
            ('org/ds1', 'hf', 'inline-rev'),
            ('org/ds2', 'hf', 'cli-rev'),
            (str(local_file), 'path', None),
            ('org/ds3', 'hf', 'default-hf'),
        ]

    def test_v5_hf_hub_load_dataset_honors_explicit_master_revision(self):
        from swift.dev.utils.hub import HFHub

        calls = []

        def fake_hf_load(*args, **kwargs):
            calls.append(kwargs.get('revision'))
            return make_mock_dataset(1)

        with patch('datasets.load_dataset', side_effect=fake_hf_load):
            HFHub.load_dataset('org/ds', 'default', 'train', revision='master')
            HFHub.load_dataset('org/ds', 'default', 'train', revision=None)

        assert calls == ['master', 'main']
