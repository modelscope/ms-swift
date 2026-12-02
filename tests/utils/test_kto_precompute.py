# Copyright (c) ModelScope Contributors. All rights reserved.
import tempfile
import torch
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from swift.rlhf_trainers import KTOConfig, KTOTrainer
from swift.rlhf_trainers.kto_trainer import ReferenceLogpsDataset
from swift.rlhf_trainers.rlhf_mixin import RLHFTrainerMixin
from swift.template import Template


class TestKTOPrecompute(unittest.TestCase):

    def setUp(self):
        output_dir = tempfile.TemporaryDirectory()
        self.addCleanup(output_dir.cleanup)
        self.config_kwargs = dict(
            precompute_ref_log_probs=True,
            output_dir=output_dir.name,
            use_cpu=True,
            bf16=False,
            fp16=False,
            report_to=[])

    def test_reference_logps_reach_the_batch(self):
        rows = [{'chosen_input_ids': [1], 'rejected_input_ids': [2], 'label': label} for label in [True, False]]
        dataset = ReferenceLogpsDataset(rows, {'reference_logps': [-1.0, -2.0], 'reference_KL_logps': [-3.0, -4.0]})
        template = SimpleNamespace(
            _fetch_inputs_startswith=Template._fetch_inputs_startswith,
            _data_collator=lambda batch, padding_to=None: {'input_ids': torch.tensor([b['input_ids'] for b in batch])})
        res = Template._kto_data_collator(template, [dataset[0], dataset[1]])
        self.assertTrue(torch.equal(res['reference_logps'], torch.tensor([-1.0, -2.0])))
        self.assertTrue(torch.equal(res['reference_KL_logps'], torch.tensor([-3.0, -4.0])))
        self.assertNotIn('reference_logps', Template._kto_data_collator(template, rows))

    def test_unsupported_setups_rejected_before_model_setup(self):
        with patch.object(RLHFTrainerMixin, '__init__', side_effect=AssertionError('Model setup reached')):
            with self.subTest('zero3'), patch(
                    'swift.rlhf_trainers.kto_trainer.is_deepspeed_zero3_enabled', return_value=True):
                with self.assertRaisesRegex(ValueError, 'ZeRO-3'):
                    KTOTrainer(ref_model=object(), args=KTOConfig(**self.config_kwargs))
            for options in [dict(fsdp=True), dict(use_liger_kernel=True)]:
                with self.subTest(**options), self.assertRaisesRegex(ValueError, 'FSDP or Liger'):
                    KTOTrainer(ref_model=object(), args=KTOConfig(**options, **self.config_kwargs))
        with self.subTest('policy as its own reference'):
            with self.assertRaisesRegex(ValueError, 'ref_model'):
                KTOTrainer(args=KTOConfig(**self.config_kwargs))

    def test_supported_setup_reaches_model_setup(self):

        class ModelSetupReached(Exception):
            pass

        with patch.object(RLHFTrainerMixin, '__init__', side_effect=ModelSetupReached):
            with self.assertRaises(ModelSetupReached):
                KTOTrainer(ref_model=object(), args=KTOConfig(**self.config_kwargs))


if __name__ == '__main__':
    unittest.main()
