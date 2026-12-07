# Copyright (c) ModelScope Contributors. All rights reserved.
import torch
import unittest
from types import SimpleNamespace
from unittest.mock import patch

try:
    from swift.megatron.trainers.base import BaseMegatronTrainer
    MEGATRON_UNAVAILABLE = None
except Exception as e:
    MEGATRON_UNAVAILABLE = f'Megatron dependencies not available: {e}'


class _TinyChunk(torch.nn.Module):

    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(4, 4, bias=True)


@unittest.skipIf(MEGATRON_UNAVAILABLE is not None, MEGATRON_UNAVAILABLE or '')
class TestMegatronPatchedGetParamGroups(unittest.TestCase):
    """BaseMegatronTrainer._patched_get_param_groups must support megatron-core >= 0.20 process_group."""

    @staticmethod
    def _make_trainer():
        args = SimpleNamespace(
            megatron_model_meta=SimpleNamespace(is_multimodal=False),
            vit_lr=None,
            aligner_lr=None,
            lr=1e-5,
            apply_wd_to_qk_layernorm=False,
        )
        trainer = SimpleNamespace(args=args)
        trainer._get_param_groups = BaseMegatronTrainer._get_param_groups.__get__(trainer, BaseMegatronTrainer)
        return trainer

    @staticmethod
    def _make_config():
        return SimpleNamespace(lr=1e-5, min_lr=1e-6, decoupled_lr=None, decoupled_min_lr=None)

    def test_accepts_legacy_3_args(self):
        trainer = self._make_trainer()
        chunks = [_TinyChunk()]
        config = self._make_config()
        seen_groups = []

        def fake_world_size(group=None):
            seen_groups.append(('world_size', group))
            return 1

        def fake_all_gather(out, obj, group=None):
            seen_groups.append(('all_gather', group))
            out[0] = obj

        with patch('torch.distributed.get_world_size', side_effect=fake_world_size), \
             patch('torch.distributed.all_gather_object', side_effect=fake_all_gather):
            groups = BaseMegatronTrainer._patched_get_param_groups(trainer, chunks, config, None)

        self.assertEqual(len(groups), 2)
        self.assertEqual(seen_groups, [('world_size', None), ('all_gather', None)])

    def test_accepts_process_group_positional_and_keyword(self):
        trainer = self._make_trainer()
        chunks = [_TinyChunk()]
        config = self._make_config()
        pg = object()

        for call in (
                lambda: BaseMegatronTrainer._patched_get_param_groups(trainer, chunks, config, None, pg),
                lambda: BaseMegatronTrainer._patched_get_param_groups(
                    trainer, chunks, config, None, process_group=pg),
                lambda: BaseMegatronTrainer._patched_get_param_groups(
                    trainer, chunks, config, None, pg, extra_future_kwarg=True),
        ):
            seen_groups = []

            def fake_world_size(group=None):
                seen_groups.append(('world_size', group))
                return 1

            def fake_all_gather(out, obj, group=None):
                seen_groups.append(('all_gather', group))
                out[0] = obj

            with patch('torch.distributed.get_world_size', side_effect=fake_world_size), \
                 patch('torch.distributed.all_gather_object', side_effect=fake_all_gather):
                groups = call()

            self.assertEqual(len(groups), 2)
            self.assertEqual(seen_groups, [('world_size', pg), ('all_gather', pg)])


if __name__ == '__main__':
    unittest.main()
