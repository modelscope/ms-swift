# Copyright (c) ModelScope Contributors. All rights reserved.
"""HF GRPO must score a batch even if a sampled response has no supervised tokens."""
import pytest
import torch
from types import SimpleNamespace

from swift.rl_core.data import GRPOBatch, GRPOSample
from swift.rlhf_trainers.grpo_trainer import GRPOTrainer
from swift.rlhf_trainers.utils import collate_to_grpo_micro_batch


@pytest.mark.parametrize('padding_free', [False, True])
@pytest.mark.parametrize(
    'responses',
    [
        [([3, 4], [0, 0])],
        [([9], [0])],  # Only a masked EOS.
        [([3, 4], [0, 0]), ([5, 9], [1, 1])],
        [([5, 9], [1, 1]), ([3, 4], [0, 0])],
        [([5, 9], [1, 0])],
    ])
def test_hf_masked_rollout_forward(responses, padding_free):
    samples = []
    for ids, mask in responses:
        encoded = {'input_ids': [1, 2] + ids, 'labels': [-100, -100] + [i if m else -100 for i, m in zip(ids, mask)]}
        samples.append(GRPOSample(messages=[], encoded=encoded, rollout_logprobs=[[-0.5] * sum(mask)]))

    def collate(rows, padding_to=None):
        batch = {k: torch.tensor([row[k] for row in rows]) for k in ('input_ids', 'labels')}
        if padding_free:
            batch['position_ids'] = torch.arange(batch['labels'].size(1)).expand_as(batch['labels'])
            batch = {k: v.reshape(1, -1) for k, v in batch.items()}
        return batch

    def model(input_ids, **kwargs):
        return SimpleNamespace(logits=torch.zeros(*input_ids.shape, 10))

    trainer = object.__new__(GRPOTrainer)
    trainer.template = SimpleNamespace(data_collator=collate, padding_free=padding_free, sequence_parallel_size=1)
    trainer.model_kwarg_keys = set()
    trainer.temperature = 1.
    inputs, batch = collate_to_grpo_micro_batch(
        samples, trainer.template, device=torch.device('cpu'), use_logits_to_keep=True)
    inputs.pop('labels')
    logps, _ = trainer._get_per_token_logps_and_entropies_single(model, inputs, batch)
    assert logps.shape == batch.completion_mask.shape
    counts = [sum(mask) for _, mask in responses]
    assert batch.completion_mask.sum(-1).tolist() == counts
    assert batch.rollout_per_token_logps[batch.completion_mask].tolist() == [-0.5] * sum(counts)
    if not batch.completion_mask.any():
        assert batch.logits_to_keep == 1
    elif not padding_free:
        assert batch.logits_to_keep == 2


@pytest.mark.parametrize('loss_type', ['dapo', 'cispo', 'fipo'])
@pytest.mark.parametrize('active', [False, True])
def test_hf_window_normalization_with_sparse_or_empty_labels(loss_type, active):
    # One global token across four ranks is a valid fractional per-rank denominator.
    logps = torch.tensor([[-1.]], requires_grad=True)
    batch = GRPOBatch(
        completion_mask=torch.tensor([[active]]),
        truncated_mask=torch.tensor([False]),
        seq_lengths=torch.tensor([1]),
        advantages=torch.ones_like(logps),
        num_items_in_batch=torch.tensor(float(active)))
    trainer = object.__new__(GRPOTrainer)
    trainer.loss_type = loss_type
    trainer.model = SimpleNamespace(training=False)
    trainer.accelerator = SimpleNamespace(num_processes=4, gather_for_metrics=lambda x: x.reshape(1))
    trainer.args = SimpleNamespace(delta=None)
    trainer._get_per_token_logps_and_entropies = lambda *args, **kwargs: (logps, None)
    trainer.compute_entropy = trainer.overlong_filter = trainer._has_teacher = False
    trainer.log_rollout_offpolicy_metrics = trainer.disable_rollout_importance_sampling = False
    trainer.rollout_importance_sampling_mode = trainer.off_policy_sequence_mask_delta = None
    trainer.importance_sampling_level = 'token'
    trainer.beta = trainer.sdar_loss_coef = 0.
    trainer.epsilon_low = 0.2
    trainer.epsilon_high = 1.2 if loss_type == 'cispo' else 0.2
    trainer.fipo_gamma = 0.9
    trainer.fipo_clip_range = trainer.fipo_safety_threshold = None

    loss, _ = trainer._compute_loss_and_metrics(trainer.model, {}, batch)
    loss.backward()
    assert torch.isfinite(loss)
    expected = 4. if loss_type == 'cispo' else -4.
    assert loss.item() == pytest.approx(expected if active else 0.)
    assert logps.grad.item() == pytest.approx(-4. if active else 0.)
