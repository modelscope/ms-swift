# Copyright (c) ModelScope Contributors. All rights reserved.
import dataclasses
import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from swift.arguments.rlhf_args import RLHFArguments

MEGATRON_ARGS_PATH = Path(__file__).resolve().parents[2] / 'swift' / 'megatron' / 'arguments' / 'megatron_args.py'


def _load_megatron_rlhf_mixin():
    """Return the real RLHFMegatronArgumentsMixin without requiring Megatron-Core to be installed."""
    try:
        from swift.megatron.arguments.megatron_args import RLHFMegatronArgumentsMixin
        return RLHFMegatronArgumentsMixin
    except ImportError:
        pass

    megatron_pkg = types.ModuleType('megatron')
    megatron_core = types.ModuleType('megatron.core')
    megatron_core.__version__ = '0.18.0'
    megatron_core.mpu = types.ModuleType('megatron.core.mpu')
    megatron_transformer = types.ModuleType('megatron.core.transformer')
    megatron_enums = types.ModuleType('megatron.core.transformer.enums')
    megatron_enums.AttnBackend = type('AttnBackend', (), {})
    megatron_core.transformer = megatron_transformer
    megatron_transformer.enums = megatron_enums
    megatron_pkg.core = megatron_core

    mcore_bridge = types.ModuleType('mcore_bridge')
    mcore_bridge_model = types.ModuleType('mcore_bridge.model')
    mcore_bridge_model.get_mcore_model_type = lambda *args, **kwargs: None
    mcore_bridge_model.get_model_meta = lambda *args, **kwargs: None
    mcore_bridge.model = mcore_bridge_model

    swift_megatron_utils = types.ModuleType('swift.megatron.utils')
    swift_megatron_utils.initialize_megatron = lambda *args, **kwargs: None

    stub_modules = {
        'megatron': megatron_pkg,
        'megatron.core': megatron_core,
        'megatron.core.mpu': megatron_core.mpu,
        'megatron.core.transformer': megatron_transformer,
        'megatron.core.transformer.enums': megatron_enums,
        'mcore_bridge': mcore_bridge,
        'mcore_bridge.model': mcore_bridge_model,
        'swift.megatron.utils': swift_megatron_utils,
    }
    module_name = '_test_megatron_rollout_sampling_alignment_args'
    spec = importlib.util.spec_from_file_location(module_name, MEGATRON_ARGS_PATH)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {**stub_modules, module_name: module}):
        spec.loader.exec_module(module)
    return module.RLHFMegatronArgumentsMixin


class TestRLHFArgumentsGRPORolloutSamplingAlignment(unittest.TestCase):

    @staticmethod
    def _make_grpo_args(**overrides):
        args = RLHFArguments.__new__(RLHFArguments)
        for f in dataclasses.fields(RLHFArguments):
            if f.default is not dataclasses.MISSING:
                setattr(args, f.name, f.default)
            elif f.default_factory is not dataclasses.MISSING:
                setattr(args, f.name, f.default_factory())
        args.rlhf_type = 'grpo'
        args.use_vllm = True
        args._teacher_use_disable_adapter = False
        for key, value in overrides.items():
            setattr(args, key, value)
        return args

    def test_default_sampling_params_are_neutral_and_pass(self):
        args = self._make_grpo_args(
            rollout_importance_sampling_mode='token_truncate',
            off_policy_sequence_mask_delta=0.5,
            log_rollout_offpolicy_metrics=True,
        )
        self.assertEqual(args.top_p, 1.0)
        self.assertEqual(args.top_k, -1)
        self.assertEqual(args.min_p, 0.0)
        self.assertEqual(args.repetition_penalty, 1.0)
        self.assertIsNone(args.structured_outputs_regex)

        with self.assertNoLogs('swift', level='WARNING'):
            args._check_grpo()

    def test_neutral_sampling_variants_pass(self):
        neutral_cases = (
            {
                'top_p': 1.0,
                'top_k': 0,
                'min_p': 0.0,
                'repetition_penalty': 1.0,
                'structured_outputs_regex': None,
            },
            {
                'top_p': None,
                'top_k': None,
                'min_p': None,
                'repetition_penalty': None,
                'structured_outputs_regex': '',
            },
            {
                'top_p': 1.0,
                'top_k': -1,
                'min_p': 0.0,
                'repetition_penalty': 1,
                'structured_outputs_regex': None,
            },
        )
        for overrides in neutral_cases:
            with self.subTest(overrides=overrides):
                args = self._make_grpo_args(
                    rollout_importance_sampling_mode='sequence_mask',
                    off_policy_sequence_mask_delta=0.0,
                    log_rollout_offpolicy_metrics=True,
                    **overrides,
                )
                with self.assertNoLogs('swift', level='WARNING'):
                    args._check_grpo()

    def test_rejects_incompatible_sampling_with_rollout_is_mode(self):
        cases = (
            ('top_p', 0.9, 'token_truncate'),
            ('top_k', 50, 'token_mask'),
            ('top_k', 1, 'sequence_truncate'),
            ('min_p', 0.05, 'sequence_mask'),
            ('repetition_penalty', 1.1, 'token_truncate'),
            ('repetition_penalty', 0.9, 'token_mask'),
            ('structured_outputs_regex', r'\d+', 'sequence_truncate'),
        )
        for param_name, param_value, mode in cases:
            with self.subTest(param=param_name, value=param_value, mode=mode):
                args = self._make_grpo_args(
                    rollout_importance_sampling_mode=mode,
                    **{param_name: param_value},
                )
                with self.assertRaises(ValueError) as ctx:
                    args._check_grpo()
                msg = str(ctx.exception)
                self.assertIn(param_name, msg)
                self.assertIn('rollout_importance_sampling_mode', msg)
                self.assertIn('processed_logprobs', msg)

    def test_rejects_incompatible_sampling_with_off_policy_sequence_mask(self):
        cases = (
            ('top_p', 0.95, 0.5),
            ('top_k', 20, 0.0),
            ('min_p', 0.1, 0.2),
            ('repetition_penalty', 1.05, 0.5),
            ('structured_outputs_regex', r'yes|no', 0.1),
        )
        for param_name, param_value, delta in cases:
            with self.subTest(param=param_name, value=param_value, delta=delta):
                args = self._make_grpo_args(
                    off_policy_sequence_mask_delta=delta,
                    **{param_name: param_value},
                )
                with self.assertRaises(ValueError) as ctx:
                    args._check_grpo()
                msg = str(ctx.exception)
                self.assertIn(param_name, msg)
                self.assertIn('off_policy_sequence_mask_delta', msg)
                self.assertIn('processed_logprobs', msg)

    def test_rejects_when_metrics_flag_also_set_alongside_correction(self):
        for feature_kwargs in (
            {
                'rollout_importance_sampling_mode': 'token_mask'
            },
            {
                'off_policy_sequence_mask_delta': 0.0
            },
        ):
            with self.subTest(feature_kwargs=feature_kwargs):
                args = self._make_grpo_args(
                    top_p=0.9,
                    log_rollout_offpolicy_metrics=True,
                    **feature_kwargs,
                )
                with self.assertRaises(ValueError):
                    args._check_grpo()

    def test_multiple_incompatible_params_and_features_reported_together(self):
        args = self._make_grpo_args(
            top_p=0.9,
            top_k=40,
            min_p=0.05,
            repetition_penalty=1.1,
            structured_outputs_regex=r'[a-z]+',
            rollout_importance_sampling_mode='token_truncate',
            off_policy_sequence_mask_delta=0.2,
        )
        with self.assertRaises(ValueError) as ctx:
            args._check_grpo()
        msg = str(ctx.exception)
        for token in (
                'top_p=0.9',
                'top_k=40',
                'min_p=0.05',
                'repetition_penalty=1.1',
                'structured_outputs_regex',
                'rollout_importance_sampling_mode',
                'off_policy_sequence_mask_delta=0.2',
        ):
            self.assertIn(token, msg)

    def test_warns_for_metrics_only_with_incompatible_sampling(self):
        cases = (
            ('top_p', 0.9),
            ('top_k', 50),
            ('min_p', 0.05),
            ('repetition_penalty', 1.1),
            ('structured_outputs_regex', r'\d+'),
        )
        for param_name, param_value in cases:
            with self.subTest(param=param_name, value=param_value):
                args = self._make_grpo_args(
                    log_rollout_offpolicy_metrics=True,
                    **{param_name: param_value},
                )
                with self.assertLogs('swift', level='WARNING') as logs:
                    args._check_grpo()
                joined = '\n'.join(logs.output)
                self.assertIn(param_name, joined)
                self.assertIn('log_rollout_offpolicy_metrics', joined)
                self.assertIn('processed_logprobs', joined)

    def test_allows_incompatible_sampling_when_use_vllm_false(self):
        args = self._make_grpo_args(
            use_vllm=False,
            top_p=0.9,
            top_k=50,
            min_p=0.05,
            repetition_penalty=1.1,
            structured_outputs_regex=r'\d+',
            rollout_importance_sampling_mode='token_truncate',
            off_policy_sequence_mask_delta=0.5,
            log_rollout_offpolicy_metrics=True,
        )
        with self.assertNoLogs('swift', level='WARNING'):
            args._check_grpo()

    def test_allows_incompatible_sampling_without_alignment_features(self):
        args = self._make_grpo_args(
            use_vllm=True,
            top_p=0.9,
            top_k=50,
            min_p=0.05,
            repetition_penalty=1.1,
            structured_outputs_regex=r'\d+',
        )
        with self.assertNoLogs('swift', level='WARNING'):
            args._check_grpo()

    def test_non_grpo_rlhf_type_is_unaffected(self):
        args = self._make_grpo_args(
            rlhf_type='gkd',
            use_vllm=True,
            top_p=0.9,
            rollout_importance_sampling_mode='token_truncate',
        )
        with self.assertNoLogs('swift', level='WARNING'):
            args._check_grpo()


class TestMegatronGRPORolloutSamplingAlignment(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.RLHFMegatronArgumentsMixin = _load_megatron_rlhf_mixin()

    def _make_megatron_grpo_args(self, **overrides):
        mixin_cls = self.RLHFMegatronArgumentsMixin
        args = mixin_cls.__new__(mixin_cls)
        for f in dataclasses.fields(mixin_cls):
            if f.default is not dataclasses.MISSING:
                setattr(args, f.name, f.default)
            elif f.default_factory is not dataclasses.MISSING:
                setattr(args, f.name, f.default_factory())
        # Fields inherited from MegatronArguments / BaseArguments / GenerationArguments in MegatronRLHFArguments.
        args.rlhf_type = 'grpo'
        args.global_batch_size = 8
        args.micro_batch_size = 1
        args.truncation_strategy = None
        args.structured_outputs_regex = None
        for key, value in overrides.items():
            setattr(args, key, value)
        return args

    def test_megatron_defaults_and_neutral_sampling_pass(self):
        args = self._make_megatron_grpo_args(
            rollout_importance_sampling_mode='token_truncate',
            off_policy_sequence_mask_delta=0.5,
            log_rollout_offpolicy_metrics=True,
        )
        self.assertTrue(args.use_vllm)
        self.assertEqual(args.top_p, 1.0)
        self.assertEqual(args.top_k, -1)
        self.assertEqual(args.repetition_penalty, 1.0)
        with self.assertNoLogs('swift', level='WARNING'):
            args._init_grpo()

        args_zero_topk = self._make_megatron_grpo_args(
            top_k=0,
            rollout_importance_sampling_mode='sequence_mask',
            off_policy_sequence_mask_delta=0.0,
            log_rollout_offpolicy_metrics=True,
        )
        with self.assertNoLogs('swift', level='WARNING'):
            args_zero_topk._init_grpo()

    def test_megatron_rejects_incompatible_sampling_with_rollout_is_mode(self):
        cases = (
            ('top_p', 0.9),
            ('top_k', 50),
            ('min_p', 0.05),
            ('repetition_penalty', 1.1),
            ('structured_outputs_regex', r'\d+'),
        )
        for param_name, param_value in cases:
            with self.subTest(param=param_name, value=param_value):
                args = self._make_megatron_grpo_args(
                    rollout_importance_sampling_mode='token_truncate',
                    **{param_name: param_value},
                )
                with self.assertRaises(ValueError) as ctx:
                    args._init_grpo()
                msg = str(ctx.exception)
                self.assertIn(param_name, msg)
                self.assertIn('rollout_importance_sampling_mode', msg)

    def test_megatron_rejects_incompatible_sampling_with_off_policy_sequence_mask(self):
        cases = (
            ('top_p', 0.9, 0.5),
            ('top_k', 20, 0.0),
            ('repetition_penalty', 1.05, 0.2),
            ('structured_outputs_regex', r'ok', 0.1),
        )
        for param_name, param_value, delta in cases:
            with self.subTest(param=param_name, value=param_value, delta=delta):
                args = self._make_megatron_grpo_args(
                    off_policy_sequence_mask_delta=delta,
                    **{param_name: param_value},
                )
                with self.assertRaises(ValueError) as ctx:
                    args._init_grpo()
                msg = str(ctx.exception)
                self.assertIn(param_name, msg)
                self.assertIn('off_policy_sequence_mask_delta', msg)

    def test_megatron_warns_for_metrics_only_with_incompatible_sampling(self):
        cases = (
            ('top_p', 0.9),
            ('top_k', 80),
            ('repetition_penalty', 1.1),
            ('structured_outputs_regex', r'ok'),
        )
        for param_name, param_value in cases:
            with self.subTest(param=param_name, value=param_value):
                args = self._make_megatron_grpo_args(
                    log_rollout_offpolicy_metrics=True,
                    **{param_name: param_value},
                )
                with self.assertLogs('swift', level='WARNING') as logs:
                    args._init_grpo()
                joined = '\n'.join(logs.output)
                self.assertIn(param_name, joined)
                self.assertIn('log_rollout_offpolicy_metrics', joined)

    def test_megatron_ray_enforces_alignment_even_when_use_vllm_false(self):
        args_reject = self._make_megatron_grpo_args(
            use_ray=True,
            use_vllm=False,
            top_k=80,
            rollout_importance_sampling_mode='sequence_truncate',
        )
        with self.assertRaises(ValueError) as ctx:
            args_reject._init_grpo()
        self.assertIn('top_k=80', str(ctx.exception))

        args_warn = self._make_megatron_grpo_args(
            use_ray=True,
            use_vllm=False,
            top_k=80,
            log_rollout_offpolicy_metrics=True,
        )
        with self.assertLogs('swift', level='WARNING') as logs:
            args_warn._init_grpo()
        self.assertIn('top_k=80', '\n'.join(logs.output))

    def test_megatron_allows_incompatible_sampling_without_alignment_features(self):
        args = self._make_megatron_grpo_args(
            top_p=0.9,
            top_k=50,
            repetition_penalty=1.1,
            structured_outputs_regex=r'ok',
        )
        with self.assertNoLogs('swift', level='WARNING'):
            args._init_grpo()


if __name__ == '__main__':
    unittest.main()
