import unittest
import weakref
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

from swift.rlhf_trainers.rollout_mixin import RolloutTrainerMixin


class _StateDict(dict):
    """dict subclass, because a plain dict cannot be weak-referenced."""


class TestRolloutWeightSyncCacheRelease(unittest.TestCase):

    def _make_trainer(self, parameter_groups):
        trainer = object.__new__(RolloutTrainerMixin)
        trainer.vllm_mode = 'server'
        trainer._is_fsdp2 = False
        trainer.parameter_groups = parameter_groups
        trainer.parameter_groups_no_lora = [[] for _ in parameter_groups]
        trainer.accelerator = SimpleNamespace(is_main_process=False)
        trainer.model = SimpleNamespace(named_parameters=list)
        return trainer

    @patch('swift.rlhf_trainers.rollout_mixin.empty_cache')
    @patch('swift.rlhf_trainers.rollout_mixin.get_gather_if_zero3_context')
    @patch('swift.rlhf_trainers.rollout_mixin.is_peft_model')
    def test_full_sync_releases_cache_after_every_group(self, is_peft_model, gather_context, empty_cache):
        is_peft_model.return_value = False
        gather_context.return_value = lambda parameters: nullcontext()
        events = []
        empty_cache.side_effect = lambda: events.append('release')

        trainer = self._make_trainer(['group0', 'group1', 'group2'])

        def collect(parameter_group, parameter_group_no_lora):
            events.append(f'collect_{parameter_group}')
            return _StateDict()

        trainer._collect_state_dict_for_vllm = collect
        trainer._load_state_dict_to_vllm = lambda state_dict: events.append('load')

        trainer._move_full_model_to_vllm()

        self.assertEqual(events, [
            'collect_group0',
            'load',
            'release',
            'collect_group1',
            'load',
            'release',
            'collect_group2',
            'load',
            'release',
        ])

    @patch('swift.rlhf_trainers.rollout_mixin.empty_cache')
    @patch('swift.rlhf_trainers.rollout_mixin.get_gather_if_zero3_context')
    @patch('swift.rlhf_trainers.rollout_mixin.is_peft_model')
    def test_full_sync_drops_previous_batch_before_collecting_next(self, is_peft_model, gather_context, empty_cache):
        is_peft_model.return_value = False
        gather_context.return_value = lambda parameters: nullcontext()
        trainer = self._make_trainer(['group0', 'group1', 'group2'])
        previous_refs = []
        previous_still_alive = []

        def collect(parameter_group, parameter_group_no_lora):
            if previous_refs:
                previous_still_alive.append(previous_refs[-1]() is not None)
            state_dict = _StateDict()
            previous_refs.append(weakref.ref(state_dict))
            return state_dict

        trainer._collect_state_dict_for_vllm = collect
        trainer._load_state_dict_to_vllm = lambda state_dict: None

        trainer._move_full_model_to_vllm()

        # The gathered batch of the previous group must not be resident while the next one is built.
        self.assertEqual(previous_still_alive, [False, False])


if __name__ == '__main__':
    unittest.main()
