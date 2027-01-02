# Copyright (c) ModelScope Contributors. All rights reserved.
import tempfile
import torch.nn as nn
import unittest
from types import SimpleNamespace

from swift.megatron.utils.megatron_lm_utils import _reload_offloaded_ple_tables


class _FakePLEEmbedding:

    def __init__(self, cpu_offload=True, loaded=False):
        self.cpu_offload = cpu_offload
        self._host_table_loaded = loaded


class _FakeLayer(nn.Module):

    def __init__(self, layer_number, cpu_offload=True, loaded=False):
        super().__init__()
        self.layer_number = layer_number
        self.ple = SimpleNamespace(ple_embedding=_FakePLEEmbedding(cpu_offload=cpu_offload, loaded=loaded))


class _FakeModel(nn.Module):

    def __init__(self, bridge, layers):
        super().__init__()
        self.config = SimpleNamespace(bridge=bridge)
        self.layers = nn.ModuleList(layers)


class _FakeBridge:

    def __init__(self, return_count):
        self.return_count = return_count
        self.calls = []

    def load_offloaded_ple_tables(self, models, model_dir):
        self.calls.append(model_dir)
        return self.return_count


class TestReloadOffloadedPLETables(unittest.TestCase):

    def _base_args(self, model_dir=None):
        return SimpleNamespace(
            model_dir=model_dir,
            model_info=SimpleNamespace(model_dir=model_dir),
            use_hf=False,
            hub_token=None,
            model=model_dir,
            ref_model=None,
        )

    def test_reloads_all_unloaded_offloaded_ple_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            bridge = _FakeBridge(return_count=1)
            model = _FakeModel(bridge, [_FakeLayer(layer_number=3, cpu_offload=True, loaded=False)])
            loaded = _reload_offloaded_ple_tables(self._base_args(model_dir=tmp), [model])
            self.assertEqual(loaded, 1)
            self.assertEqual(bridge.calls, [tmp])

    def test_raises_when_model_dir_missing_with_unloaded_ple(self):
        bridge = _FakeBridge(return_count=1)
        model = _FakeModel(bridge, [_FakeLayer(layer_number=3, cpu_offload=True, loaded=False)])
        with self.assertRaises(RuntimeError):
            _reload_offloaded_ple_tables(self._base_args(model_dir=None), [model])

    def test_raises_when_reloaded_count_less_than_expected(self):
        with tempfile.TemporaryDirectory() as tmp:
            bridge = _FakeBridge(return_count=1)
            model = _FakeModel(bridge, [
                _FakeLayer(layer_number=3, cpu_offload=True, loaded=False),
                _FakeLayer(layer_number=7, cpu_offload=True, loaded=False),
            ])
            with self.assertRaises(RuntimeError):
                _reload_offloaded_ple_tables(self._base_args(model_dir=tmp), [model])

    def test_noop_on_pipeline_stage_without_unloaded_ple(self):
        bridge = _FakeBridge(return_count=0)
        model = _FakeModel(bridge, [_FakeLayer(layer_number=21, cpu_offload=False, loaded=True)])
        loaded = _reload_offloaded_ple_tables(self._base_args(model_dir=None), [model])
        self.assertEqual(loaded, 0)
        self.assertEqual(bridge.calls, [])


if __name__ == '__main__':
    unittest.main()
