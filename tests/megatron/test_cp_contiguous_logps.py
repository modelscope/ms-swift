# Copyright (c) ModelScope Contributors. All rights reserved.
# Unit tests for get_local_cu_seqlens_cp (pure tensor logic, no distributed setup needed).
import pytest
import torch

try:
    from swift.megatron.trainers.utils import get_local_cu_seqlens_cp
except Exception:  # pragma: no cover - allows running the logic check without megatron installed
    get_local_cu_seqlens_cp = None


def _packed(seed, num_samples, total):
    g = torch.Generator().manual_seed(seed)
    w = torch.rand(num_samples, generator=g) + 0.2
    lens = (w / w.sum() * total).long()
    lens[-1] += total - lens.sum()
    cu = torch.zeros(num_samples + 1, dtype=torch.long)
    cu[1:] = torch.cumsum(lens, 0)
    per_tok = torch.randn(1, total, generator=g, dtype=torch.float64)
    return cu, per_tok


def _sample_sums(per_tok, bounds):
    return torch.stack([per_tok[:, bounds[i]:bounds[i + 1]].sum() for i in range(bounds.numel() - 1)])


@pytest.mark.skipif(get_local_cu_seqlens_cp is None, reason='megatron not installed')
@pytest.mark.parametrize('cp_size', [2, 4, 8])
@pytest.mark.parametrize('num_samples', [2, 16])
def test_contiguous_partial_sums_recover_full_sums(cp_size, num_samples):
    total = 4096 * cp_size
    cu, per_tok = _packed(cp_size * 100 + num_samples, num_samples, total)
    local_len = total // cp_size
    acc = torch.zeros(num_samples, dtype=torch.float64)
    for rank in range(cp_size):
        local = per_tok[:, rank * local_len:(rank + 1) * local_len]
        bounds = get_local_cu_seqlens_cp(cu, local_len, cp_size, rank, 'contiguous')
        acc += _sample_sums(local, bounds)  # what all_reduce over the CP group computes
    torch.testing.assert_close(acc, _sample_sums(per_tok, cu))


@pytest.mark.skipif(get_local_cu_seqlens_cp is None, reason='megatron not installed')
def test_contiguous_rpo_chosen_boundary():
    cp_size, num_samples, total = 4, 8, 16384
    cu, per_tok = _packed(7, num_samples, total)
    local_len = total // cp_size
    n_chosen_tokens = 0
    for rank in range(cp_size):
        n_chosen_tokens += int(
            get_local_cu_seqlens_cp(cu[:num_samples // 2 + 1], local_len, cp_size, rank, 'contiguous')[-1])
    assert n_chosen_tokens == int(cu[num_samples // 2])


@pytest.mark.skipif(get_local_cu_seqlens_cp is None, reason='megatron not installed')
def test_zigzag_and_cp1_unchanged():
    cu = torch.tensor([0, 64, 192, 256])
    assert torch.equal(get_local_cu_seqlens_cp(cu, 64, 4, 1, 'zigzag'), cu // 4)
    assert torch.equal(get_local_cu_seqlens_cp(cu, 256, 1, 0, 'contiguous'), cu)
