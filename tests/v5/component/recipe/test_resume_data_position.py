# Copyright (c) ModelScope Contributors. All rights reserved.
"""Remote SaveRequest carries consumed_train_samples but not component_states, so _seed_counters must
rebuild the dataloader position from the counter (skip_consumed_samples) when full state is absent."""

import pytest
import torch
from torch.utils.data import Dataset as TorchDataset

import twinkle
from swift.dev.recipe.utils import _seed_counters
from twinkle.dataloader import DataLoader
from twinkle.utils.platforms import Platform


class _Rows(TorchDataset):

    def __init__(self, n=20):
        self.rows = [{'text': f'row{i}'} for i in range(n)]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


@pytest.fixture(autouse=True)
def _cpu_local_device(monkeypatch):
    # Same CPU-tier pin as twinkle's dataloader tests: on a GPU host Platform.get_local_device()
    # resolves to cuda even under CUDA_VISIBLE_DEVICES='', but ordering/offsets are device-agnostic.
    monkeypatch.setattr(Platform, 'get_local_device', lambda *a, **k: torch.device('cpu'))


def _loader():
    twinkle.initialize(mode='local')
    return DataLoader(dataset=_Rows(20), batch_size=1, num_workers=0)


def _consume(dl, n):
    it = iter(dl)
    for _ in range(n):
        next(it)
    return it


class TestRemoteResumeDataPosition:

    def test_remote_resume_restores_offset_from_consumed_counter(self):
        # Uninterrupted control: 12 samples = 6 optimizer steps x GA2 x BS1.
        ctl = _loader()
        it_ctl = _consume(ctl, 12)
        consumed = ctl.get_state()['consumed_train_samples']
        assert consumed == 12
        next_ctl = next(it_ctl)
        # Remote resume: a FRESH dataloader + the wire state (counter present, NO component_states).
        res = _loader()
        state = {'cur_step': 6, 'consumed_train_samples': consumed, 'gradient_accumulation_steps': 2}
        gs, _ms, _epoch = _seed_counters(state, dataloader=res, ignore_data_skip=False)
        assert gs == 6
        assert res.get_state()['offset'] == 12
        assert res.get_state()['consumed_train_samples'] == 12
        # The next drawn row matches the uninterrupted run's next row -> first-step loss continuity.
        assert next(iter(res)) == next_ctl

    def test_local_resume_full_state_path_unchanged(self):
        ctl = _loader()
        _consume(ctl, 12)
        full = ctl.get_state()
        res = _loader()
        state = {'cur_step': 6, 'consumed_train_samples': 12, 'component_states': {'dataloader': full}}
        _seed_counters(state, dataloader=res, ignore_data_skip=False)
        assert res.get_state()['offset'] == 12

    def test_ignore_data_skip_restores_nothing(self):
        res = _loader()
        state = {'cur_step': 6, 'consumed_train_samples': 12}
        gs, _ms, epoch = _seed_counters(state, dataloader=res, ignore_data_skip=True)
        assert gs == 6 and epoch == 0
        assert res.get_state()['offset'] == 0

    def test_zero_consumed_does_not_skip(self):
        res = _loader()
        state = {'cur_step': 0, 'consumed_train_samples': 0}
        _seed_counters(state, dataloader=res, ignore_data_skip=False)
        assert res.get_state()['offset'] == 0
