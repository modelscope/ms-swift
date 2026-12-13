# Copyright (c) ModelScope Contributors. All rights reserved.
import torch
import unittest
from types import SimpleNamespace
from unittest.mock import patch

try:
    from megatron.core.transformer.multi_token_prediction import MTPLossLoggingHelper, roll_tensor

    from swift.megatron.trainers.base import BaseMegatronTrainer
    from swift.megatron.trainers.trainer import MegatronTrainer
    MEGATRON_UNAVAILABLE = None
except Exception as e:
    # CI does not install megatron, and a mismatched mcore dependency can fail with anything from
    # ImportError to AttributeError, so any failure here means the tests below cannot run.
    MEGATRON_UNAVAILABLE = f'Megatron dependencies not available: {e}'


class _CaptureModel:

    def __init__(self, vp_stage=None):
        self.vp_stage = vp_stage
        self.last_kwargs = None

    def __call__(self, **kwargs):
        self.last_kwargs = dict(kwargs)
        labels = kwargs.get('labels')
        if labels is not None:
            return torch.zeros_like(labels, dtype=torch.float32)
        return torch.zeros((1, 4), dtype=torch.float32)


@unittest.skipIf(MEGATRON_UNAVAILABLE is not None, MEGATRON_UNAVAILABLE or '')
class TestMegatronMtpLossMask(unittest.TestCase):
    """MegatronTrainer.forward_step must pass a valid loss_mask when MTP is enabled."""

    @staticmethod
    def _make_trainer(batch, *, task_type='causal_lm', mtp_num_layers=1):
        trainer = SimpleNamespace(
            args=SimpleNamespace(task_type=task_type, mtp_num_layers=mtp_num_layers),
            get_batch=lambda data_iterator, vp_stage: dict(batch),
            loss_func=lambda *a, **kw: None,
            seq_cls_loss_func=lambda *a, **kw: None,
        )
        return trainer

    def test_forward_step_passes_loss_mask_for_mtp(self):
        labels = torch.tensor([[-100, -100, 42, 7, -100, 9]], dtype=torch.long)
        batch = {
            'input_ids': torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long),
            'position_ids': torch.arange(6).unsqueeze(0),
            'labels': labels,
        }
        trainer = self._make_trainer(batch, task_type='causal_lm', mtp_num_layers=1)
        model = _CaptureModel()

        MegatronTrainer.forward_step(trainer, iter(()), model)

        self.assertIn('loss_mask', model.last_kwargs)
        expected = torch.tensor([[0, 0, 1, 1, 0, 1]], dtype=torch.long)
        torch.testing.assert_close(model.last_kwargs['loss_mask'], expected)
        self.assertEqual(model.last_kwargs['loss_mask'].dtype, labels.dtype)

    def test_forward_step_skips_loss_mask_when_mtp_disabled(self):
        labels = torch.tensor([[-100, 42, 7]], dtype=torch.long)
        batch = {'input_ids': torch.tensor([[1, 2, 3]], dtype=torch.long), 'labels': labels}
        for mtp_num_layers in (0, None):
            trainer = self._make_trainer(batch, task_type='causal_lm', mtp_num_layers=mtp_num_layers)
            model = _CaptureModel()
            MegatronTrainer.forward_step(trainer, iter(()), model)
            self.assertNotIn('loss_mask', model.last_kwargs)

    def test_forward_step_skips_loss_mask_for_seq_cls(self):
        labels = torch.tensor([1], dtype=torch.long)
        batch = {'input_ids': torch.tensor([[1, 2, 3]], dtype=torch.long), 'labels': labels}
        trainer = self._make_trainer(batch, task_type='seq_cls', mtp_num_layers=1)
        model = _CaptureModel()

        MegatronTrainer.forward_step(trainer, iter(()), model)

        self.assertNotIn('labels', model.last_kwargs)
        self.assertNotIn('loss_mask', model.last_kwargs)

    def test_forward_step_skips_loss_mask_when_labels_none(self):
        # Non-last PP stages receive labels=None from get_batch_on_this_pp_rank.
        batch = {'input_ids': torch.tensor([[1, 2, 3]], dtype=torch.long), 'labels': None}
        trainer = self._make_trainer(batch, task_type='causal_lm', mtp_num_layers=1)
        model = _CaptureModel()

        MegatronTrainer.forward_step(trainer, iter(()), model)

        self.assertNotIn('loss_mask', model.last_kwargs)

    def test_forward_step_preserves_explicit_loss_mask(self):
        labels = torch.tensor([[-100, 42, 7]], dtype=torch.long)
        custom_mask = torch.tensor([[0, 1, 0]], dtype=torch.long)
        batch = {
            'input_ids': torch.tensor([[1, 2, 3]], dtype=torch.long),
            'labels': labels,
            'loss_mask': custom_mask,
        }
        trainer = self._make_trainer(batch, task_type='causal_lm', mtp_num_layers=1)
        model = _CaptureModel()

        MegatronTrainer.forward_step(trainer, iter(()), model)

        self.assertIs(model.last_kwargs['loss_mask'], custom_mask)

    def test_loss_mask_compatible_with_roll_tensor_and_bridge(self):
        labels = torch.tensor([[-100, 10, 20, -100, 30]], dtype=torch.long)
        loss_mask = (labels != -100).to(labels.dtype)

        rolled_mask, rolled_sum = roll_tensor(loss_mask, shifts=-1, dims=-1, cp_group=None)
        torch.testing.assert_close(rolled_mask, torch.tensor([[1, 1, 0, 1, 0]], dtype=torch.long))
        self.assertEqual(rolled_sum.item(), 3)

        try:
            from mcore_bridge.model.mtp import prepare_mtp_loss_mask
        except ImportError:
            return
        merged = prepare_mtp_loss_mask(labels, loss_mask)
        torch.testing.assert_close(merged, loss_mask)


@unittest.skipIf(MEGATRON_UNAVAILABLE is not None, MEGATRON_UNAVAILABLE or '')
class TestMegatronMtpLossLoggingScale(unittest.TestCase):
    """_log_callback must not re-divide per-token normalized MTP losses."""

    @staticmethod
    def _make_base_trainer(num_microbatches=2, mtp_num_layers=1):
        return SimpleNamespace(
            args=SimpleNamespace(
                num_microbatches=num_microbatches,
                mtp_num_layers=mtp_num_layers,
                dsa_indexer_loss_coeff=None,
            ),
            config=SimpleNamespace(num_moe_experts=None),
            state=SimpleNamespace(iteration=10),
        )

    def test_per_token_tracker_uses_unit_scale(self):
        trainer = self._make_base_trainer(num_microbatches=4, mtp_num_layers=1)
        for flag_key in ('calculate_per_token_loss', 'per_token'):
            captured_scales = []

            def fake_track(loss_scale, iteration, writer, wandb_writer, total_loss_dict):
                captured_scales.append(loss_scale)
                total_loss_dict['mtp_1 loss'] = torch.tensor(2.2) * loss_scale

            with patch.dict(MTPLossLoggingHelper.tracker, {flag_key: True}, clear=True), \
                    patch.object(MTPLossLoggingHelper, 'track_mtp_metrics', side_effect=fake_track):
                logs = {}
                BaseMegatronTrainer._log_callback(trainer, logs, n_steps=3)

            self.assertEqual(captured_scales, [1.0])
            self.assertAlmostEqual(logs['mtp_1_loss'], 2.2, places=5)

    def test_legacy_tracker_uses_microbatch_step_scale(self):
        trainer = self._make_base_trainer(num_microbatches=2, mtp_num_layers=1)
        captured_scales = []

        def fake_track(loss_scale, iteration, writer, wandb_writer, total_loss_dict):
            captured_scales.append(loss_scale)
            total_loss_dict['mtp_1 loss'] = torch.tensor(6.0) * loss_scale

        with patch.dict(MTPLossLoggingHelper.tracker, {'calculate_per_token_loss': False}, clear=True), \
                patch.object(MTPLossLoggingHelper, 'track_mtp_metrics', side_effect=fake_track):
            logs = {}
            BaseMegatronTrainer._log_callback(trainer, logs, n_steps=3)

        self.assertEqual(captured_scales, [1 / 2 / 3])
        self.assertAlmostEqual(logs['mtp_1_loss'], 1.0, places=5)


if __name__ == '__main__':
    unittest.main()
