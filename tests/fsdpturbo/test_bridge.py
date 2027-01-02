# Copyright (c) ModelScope Contributors. All rights reserved.
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from swift.fsdpturbo.bridge import block_names, turbo_prepare


class Block:
    pass


class TestBridge(unittest.TestCase):

    def test_wrapped_names(self):
        model = Mock()
        model.modules.return_value = [SimpleNamespace(_no_split_modules=['Block'])]
        model.named_modules.return_value = [('policy.base.layers.0', Block()), ('value_model.layers.0', Block())]
        self.assertEqual(set(block_names(model)), {'policy.base.layers.0', 'value_model.layers.0'})
        model.named_modules.return_value = []
        with self.assertRaises(ValueError):
            block_names(model)

    def test_routing_and_restore(self):
        for algorithm in ('ppo', 'gkd', 'grpo', 'dpo'):
            with self.subTest(algorithm=algorithm):
                args = SimpleNamespace(rlhf_type=algorithm)
                original, prepare = Mock(), Mock()
                module = SimpleNamespace(fsdp2_prepare_model=original)
                model = Mock(training=False)
                model.parameters.return_value = [SimpleNamespace(requires_grad=True)]
                with turbo_prepare(module, args, prepare):
                    module.fsdp2_prepare_model(None, model)
                    prepare.assert_called_once_with(None, model, args)
                    model.parameters.return_value = [SimpleNamespace(requires_grad=False)]
                    module.fsdp2_prepare_model(None, model)
                    original.assert_called_once_with(None, model)
                self.assertIs(module.fsdp2_prepare_model, original)

    def test_no_silent_fallback(self):
        original = Mock()
        module = SimpleNamespace(fsdp2_prepare_model=original)
        with self.assertRaises(RuntimeError), turbo_prepare(module, None):
            pass
        self.assertIs(module.fsdp2_prepare_model, original)
        with self.assertRaises(KeyError), turbo_prepare(module, None):
            raise KeyError()
        self.assertIs(module.fsdp2_prepare_model, original)

    def test_only_pipeline_policy_is_sharded(self):
        policy = Mock()
        wrapper = SimpleNamespace(policy=policy, parameters=lambda: [SimpleNamespace(requires_grad=True)])
        pipeline = SimpleNamespace(model=policy)
        module = SimpleNamespace(fsdp2_prepare_model=Mock())
        original = module.fsdp2_prepare_model
        prepare = Mock()
        teacher = Mock()
        with turbo_prepare(module, None, prepare, pipeline=pipeline):
            module.fsdp2_prepare_model(None, teacher)
            module.fsdp2_prepare_model(None, wrapper)
        original.assert_called_once_with(None, teacher)
        prepare.assert_called_once_with(None, wrapper, None)
