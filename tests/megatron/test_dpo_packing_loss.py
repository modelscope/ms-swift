# Copyright (c) ModelScope Contributors. All rights reserved.
import torch
import unittest
from types import SimpleNamespace
from unittest.mock import patch


def make_trainer(pairs_per_pack, rpo_alpha=0.):
    from swift.megatron.trainers.dpo_trainer import DummyDPOTrainer, MegatronDPOTrainer
    args = SimpleNamespace(
        padding_free=True,
        context_parallel_size=1,
        rpo_alpha=rpo_alpha,
        reference_free=False,
        label_smoothing=0.,
        f_divergence_type='reverse_kl',
        loss_type=['sigmoid'],
        beta=0.1)
    trainer = MegatronDPOTrainer.__new__(MegatronDPOTrainer)
    trainer.args = args
    trainer.dummy_dpo_trainer = DummyDPOTrainer(args)
    trainer.pairs_per_pack = pairs_per_pack
    trainer._all_reduce_metric = lambda metric: metric
    return trainer


def make_pack(seq_lens, seed):
    # One packed micro-batch: the first half of the sequences are the chosen responses, the second half the
    # rejected ones, as built by the DPO template. Every token is a label token.
    generator = torch.Generator().manual_seed(seed)
    total = sum(seq_lens)
    cu_seqlens = torch.tensor([0] + list(seq_lens)).cumsum(0)
    packed_seq_params = SimpleNamespace(seq_lens=torch.tensor(seq_lens), cu_seqlens_q=cu_seqlens)
    labels = torch.zeros(1, total, dtype=torch.long)
    policy = torch.rand(1, total, generator=generator).requires_grad_()
    ref = torch.rand(1, total, generator=generator)
    return policy, ref, labels, packed_seq_params


def pair_grads(trainer, packs):
    # Sum of the losses returned for each micro-batch (Megatron then divides by num_microbatches), and the
    # gradient that reaches each pair: the sum of the per-token loss gradients of its chosen response.
    total = 0.
    for policy, ref, labels, packed_seq_params in packs:
        output_tensor = torch.cat([ref, policy], dim=0)
        loss, _ = trainer.loss_func(output_tensor, labels=labels, packed_seq_params=packed_seq_params)
        total = total + loss
    total.backward()
    grads = []
    for policy, _, _, packed_seq_params in packs:
        cu_seqlens = packed_seq_params.cu_seqlens_q
        num_pairs = len(packed_seq_params.seq_lens) // 2
        for i in range(num_pairs):
            grads.append(policy.grad[0, cu_seqlens[i]:cu_seqlens[i + 1]].sum().item())
    return grads


class TestDPOPackingLoss(unittest.TestCase):

    def setUp(self):
        patcher = patch('swift.megatron.trainers.dpo_trainer.mpu.get_context_parallel_world_size', return_value=1)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _packs(self):
        # A pack with 1 pair and a pack with 6 pairs, all responses 4 tokens long. The policy and reference
        # log-probs are set so that every pair has the same loss: only the weighting of the pairs can differ.
        packs = [make_pack([4, 4], seed=0), make_pack([4] * 12, seed=1)]
        for policy, ref, _, packed_seq_params in packs:
            with torch.no_grad():
                cu_seqlens = packed_seq_params.cu_seqlens_q
                num_pairs = len(packed_seq_params.seq_lens) // 2
                for i in range(2 * num_pairs):
                    start, end = cu_seqlens[i], cu_seqlens[i + 1]
                    policy[0, start:end] = (0.1 if i < num_pairs else 0.3) / (end - start)
                    ref[0, start:end] = 0.2 / (end - start)
        return packs

    def test_pairs_get_equal_weight_with_packing(self):
        trainer = make_trainer(pairs_per_pack=3.5)
        grads = pair_grads(trainer, self._packs())
        for g in grads[1:]:
            self.assertAlmostEqual(g, grads[0], places=6)

    def test_mean_without_pack_statistics_weights_pairs_by_pack_size(self):
        # Previous behaviour, kept when the number of pairs per pack is unknown: a pair in a pack of 6 pairs
        # gets 1/6 of the weight of the pair that is alone in its pack.
        trainer = make_trainer(pairs_per_pack=None)
        grads = pair_grads(trainer, self._packs())
        self.assertAlmostEqual(grads[1] / grads[0], 1 / 6, places=5)

    def test_rpo_nll_is_per_pair(self):
        trainer = make_trainer(pairs_per_pack=3.5, rpo_alpha=1.)
        grads = pair_grads(trainer, self._packs())
        for g in grads[1:]:
            self.assertAlmostEqual(g, grads[0], places=6)

    def test_reported_loss_is_mean_over_pairs(self):
        trainer = make_trainer(pairs_per_pack=3.5)
        policy, ref, labels, packed_seq_params = self._packs()[1]
        output_tensor = torch.cat([ref, policy], dim=0)
        loss, metric = trainer.loss_func(output_tensor, labels=labels, packed_seq_params=packed_seq_params)
        self.assertAlmostEqual(loss.item(), metric['loss'].item() * 6 / 3.5, places=5)


if __name__ == '__main__':
    unittest.main()
