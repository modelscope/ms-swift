# Copyright (c) ModelScope Contributors. All rights reserved.
import os
import torch
import unittest
from itertools import product
from transformers import HfArgumentParser
from types import SimpleNamespace
from unittest.mock import patch

from swift.fsdpturbo.arguments import FSDPTurboSftArguments
from swift.fsdpturbo.rlhf import FSDPTurboRLHFArguments
from swift.trainers import TrainerFactory


class TestRLHF(unittest.TestCase):

    @patch.dict(os.environ, WORLD_SIZE='2')
    def test_dispatch(self):
        parser = HfArgumentParser(FSDPTurboRLHFArguments)
        for method, tuner in product(('ppo', 'grpo', 'gkd'), ('full', 'lora')):
            with self.subTest(method=method, tuner=tuner):
                # Test the FSDP initialization stage without downloading a model.
                args = object.__new__(FSDPTurboRLHFArguments)
                args.tuner_type = tuner
                args.rlhf_type = parser.parse_args(['--rlhf_type', method]).rlhf_type
                args._init_fsdp()
                self.assertEqual(args.fsdp_size, 2)
                self.assertEqual(TrainerFactory.get_trainer_cls(args).__name__, method.upper() + 'Trainer')

    @patch.dict(os.environ, WORLD_SIZE='2')
    def test_conflicts(self):
        for field, value in [('tp_size', 2), ('fsdp', 'fsdp2'), ('offload_params', True), ('deepspeed', 'zero2')]:
            args = object.__new__(FSDPTurboRLHFArguments)
            setattr(args, field, value)
            with self.assertRaises(ValueError):
                args._init_fsdp()

    @patch.dict(os.environ, WORLD_SIZE='2')
    def test_sft_model_plans(self):
        for tuner in ('full', 'lora'):
            args = object.__new__(FSDPTurboSftArguments)
            args.tuner_type = tuner
            for model_type in ('deepseek_v41', 'qwen3_5_moe'):
                args.model_type = model_type
                self.assertFalse(args.use_swift_trainer)
            args.model_type = 'qwen3_moe'
            self.assertTrue(args.use_swift_trainer)
            args._init_fsdp()
            self.assertEqual(args.fsdp_config['fsdp_version'], 2)
            self.assertEqual(args.fsdp_size, 2)

    @patch.dict(os.environ, WORLD_SIZE='2')
    def test_no_generic_deepseek_rlhf(self):
        args = object.__new__(FSDPTurboRLHFArguments)
        args.model_type = 'deepseek_v41'
        with self.assertRaisesRegex(ValueError, 'native'):
            args._init_fsdp()

    def test_rollout_preserves_version_counters(self):
        from swift.infer_engine.transformers_engine import TransformersEngine
        for managed in (False, True):
            engine = SimpleNamespace(
                model=SimpleNamespace(_is_fsdp_managed_module=managed),
                _infer_impl=lambda: (torch.is_grad_enabled(), torch.is_inference_mode_enabled()))
            self.assertEqual(TransformersEngine._infer(engine), (False, not managed))
