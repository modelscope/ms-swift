# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest
import torch
import weakref
from types import SimpleNamespace
from unittest.mock import patch

pytest.importorskip('ray')

from swift.ray.megatron import megatron_worker as mw_mod  # noqa: E402
from swift.ray.megatron.megatron_worker import MegatronWorker  # noqa: E402


def test_train_step_calls_empty_cache_without_full_gc_and_releases_micro_batches():
    worker = MegatronWorker()
    consumed_refs = []

    def fake_run_train_step(data_iterator, _extra):
        for batch in data_iterator:
            consumed_refs.append(weakref.ref(batch['input_ids']))

    worker._megatron = SimpleNamespace(
        args=SimpleNamespace(num_microbatches=2, router_replay_mode='disabled'),
        _train_metrics={},
        run_train_step=fake_run_train_step,
    )
    worker._extract_step_metrics = lambda _m: {'loss': 0.5}

    empty_cache_calls = []
    refs_alive_at_empty_cache = []

    def spy_empty_cache():
        empty_cache_calls.append(True)
        refs_alive_at_empty_cache.extend(r() is not None for r in consumed_refs)

    def fail_gc_collect():
        raise AssertionError('train_step should call empty_cache(), not full gc_collect()')

    micro_batches = [
        {
            'input_ids': torch.tensor([1, 2, 3])
        },
        {
            'input_ids': torch.tensor([4, 5, 6])
        },
    ]

    with (
            patch.object(mw_mod, 'get_current_device', return_value=torch.device('cpu')),
            patch.object(mw_mod, 'empty_cache', side_effect=spy_empty_cache),
            patch.object(mw_mod, 'gc_collect', side_effect=fail_gc_collect),
            patch('gc.collect', side_effect=AssertionError('train_step must not invoke gc.collect()')),
            patch('swift.utils.to_device', side_effect=lambda batch, _dev: {
                k: v.clone()
                for k, v in batch.items()
            }),
    ):
        metrics = worker.train_step(micro_batches)

    assert metrics == {'loss': 0.5}
    assert len(empty_cache_calls) == 1
    assert len(consumed_refs) == 2
    assert refs_alive_at_empty_cache == [False, False]
