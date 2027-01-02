# Copyright (c) ModelScope Contributors. All rights reserved.
"""Regression tests for the HF GRPO completion scoring frame."""

import torch
import unittest
from types import SimpleNamespace

from swift.rlhf_trainers.grpo_trainer import GRPOTrainer
from swift.rlhf_trainers.utils import collate_to_grpo_micro_batch


class TestCompletionScoringSuffix(unittest.TestCase):

    def test_completion_scoring_suffix(self):
        cases = [
            (
                [[-100, -100, -100, -100, -100, -100], [-100, -100, -100, 3, 4, -100]],
                [[False, False, False], [True, True, False]],
            ),
            (
                [[-100, -100, -100, -100, -100, -100], [-100, -100, -100, -100, -100, -100]],
                [[False], [False]],
            ),
            (
                [[-100, -100, -100, 3, 4, 5], [-100, -100, -100, -100, 4, 5]],
                [[True, True, True], [False, True, True]],
            ),
        ]
        for labels, expected_mask in cases:
            with self.subTest(labels=labels):
                self._check_completion_scoring_suffix(labels, expected_mask)

    def _check_completion_scoring_suffix(self, labels, expected_mask):
        samples = [SimpleNamespace(encoded={'labels': row}, is_truncated=False, rollout_logprobs=[]) for row in labels]
        ids = torch.tensor([[0, 1, 2, 3, 4, 5]] * len(samples))
        template = SimpleNamespace(
            padding_free=False,
            data_collator=lambda rows, padding_to: {
                'input_ids': ids,
                'labels': torch.tensor([row['labels'] for row in rows]),
            },
        )
        model_inputs, batch = collate_to_grpo_micro_batch(
            samples, template, device=torch.device('cpu'), use_logits_to_keep=True)
        model_inputs.pop('labels')
        logits = torch.zeros((len(samples), ids.size(-1), 6))
        fake_trainer = SimpleNamespace(model_kwarg_keys=(), temperature=1.0, template=template)
        logps, _ = GRPOTrainer._get_logps_via_local_forward(
            fake_trainer,
            lambda **kwargs: SimpleNamespace(logits=logits),
            model_inputs,
            batch.logits_to_keep,
            ids,
        )
        self.assertTrue(torch.isfinite(logps).all())
        self.assertEqual(logps.shape, batch.completion_mask.shape)
        self.assertEqual(batch.completion_mask.tolist(), expected_mask)


if __name__ == '__main__':
    unittest.main()
