"""Unit tests for ``assemble_teacher_topk_logprobs``.

Covers padding_free (packed) and non-packed modes.
"""
import pytest
import torch
from types import SimpleNamespace

from swift.rlhf_trainers.utils import assemble_teacher_topk_logprobs, parse_prompt_logprobs

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_parsed(seq_len: int, topk: int):
    """Create ``parsed`` data mimicking ``parse_prompt_logprobs`` output.

    ``parse_prompt_logprobs`` skips position 0, so ``len(lps) == seq_len - 1``.
    Each position gets ``topk`` values; we use distinct floats so we can verify
    the mapping.
    """
    lps = []
    ixs = []
    for pos in range(seq_len - 1):  # skip position 0
        lps.append([float(pos * 100 + k) for k in range(topk)])
        ixs.append([pos * 10 + k for k in range(topk)])
    return lps, ixs


@pytest.mark.parametrize('packed', [False, True])
@pytest.mark.parametrize('widths, position, actual', [([1, 1], 1, 1), ([3, 2], 2, 2), ([3, 0], 2, 0)])
def test_reject_short_teacher_topk(packed, widths, position, actual):
    # A single column would otherwise broadcast the same token across all three candidates.
    rows = [{str(i): {'logprob': -float(i)} for i in range(n)} for n in widths]
    response = SimpleNamespace(prompt_logprobs=[None, *rows])
    parsed = [_make_parsed(3, 3), parse_prompt_logprobs(response, topk=3)]
    with pytest.raises(ValueError, match=rf'sample 1, prompt position {position}.*expected 3.*got {actual}'):
        assemble_teacher_topk_logprobs(
            parsed,
            batch_size=1 if packed else 2,
            seq_len=6 if packed else 3,
            cu_seqlens=[0, 3, 6] if packed else None,
            topk=3,
            device=torch.device('cpu'))


def test_extra_sampled_token_is_trimmed_before_assembly():
    row = {'7': {'logprob': -4.0}, '5': {'logprob': -2.0}, '3': {'logprob': -0.5}}
    parsed = parse_prompt_logprobs(SimpleNamespace(prompt_logprobs=[None, row]), topk=2)
    lps, ids = assemble_teacher_topk_logprobs([parsed],
                                              batch_size=1,
                                              seq_len=2,
                                              cu_seqlens=None,
                                              topk=2,
                                              device=torch.device('cpu'))
    assert ids[0, 0].tolist() == [3, 5]
    assert lps[0, 0].tolist() == [-0.5, -2.0]


def test_reject_broadcast_of_token_ids_only():
    parsed = [([[-0.5, -2.0]], [[3]])]
    with pytest.raises(ValueError, match='2 logprobs and 1 token ID'):
        assemble_teacher_topk_logprobs(
            parsed, batch_size=1, seq_len=2, cu_seqlens=None, topk=2, device=torch.device('cpu'))


def test_validate_only_positions_used_after_left_padding():
    parsed = [([[-0.5, -2.0], [-1.0]], [[3, 5], [7]])]
    lps, ids = assemble_teacher_topk_logprobs(
        parsed, batch_size=1, seq_len=2, cu_seqlens=None, topk=2, device=torch.device('cpu'), offsets=[1])
    assert torch.isneginf(lps[0, 0]).all()
    assert ids[0, 1].tolist() == [3, 5]


# ---------------------------------------------------------------------------
# 1. padding_free=True (packed mode)
# ---------------------------------------------------------------------------


class TestPacked:

    def test_single_sample(self):
        """One sample, sequential mapping."""
        topk = 2
        seq_len = 6
        parsed = [_make_parsed(seq_len, topk)]
        cu_seqlens = [0, seq_len]

        out_lp, out_ix = assemble_teacher_topk_logprobs(
            parsed, batch_size=1, seq_len=seq_len, cu_seqlens=cu_seqlens, topk=topk, device=torch.device('cpu'))

        assert out_lp.shape == (1, seq_len, topk)
        # Positions 0..4 filled, position 5 = -inf
        for i in range(seq_len - 1):
            for k in range(topk):
                assert out_lp[0, i, k].item() == pytest.approx(float(i * 100 + k))
                assert out_ix[0, i, k].item() == i * 10 + k
        assert torch.isinf(out_lp[0, seq_len - 1, 0])

    def test_two_samples(self):
        """Two samples packed together."""
        topk = 1
        s1, s2 = 4, 5
        parsed = [_make_parsed(s1, topk), _make_parsed(s2, topk)]
        cu_seqlens = [0, s1, s1 + s2]

        out_lp, out_ix = assemble_teacher_topk_logprobs(
            parsed, batch_size=1, seq_len=s1 + s2, cu_seqlens=cu_seqlens, topk=topk, device=torch.device('cpu'))

        assert out_lp.shape == (1, s1 + s2, topk)
        # Sample 1: positions 0..2 filled, position 3 = -inf
        assert out_lp[0, 0, 0].item() == pytest.approx(0.0)
        assert out_lp[0, 2, 0].item() == pytest.approx(200.0)
        assert torch.isinf(out_lp[0, 3, 0])
        # Sample 2: positions 4..7 filled, position 8 = -inf
        assert out_lp[0, 4, 0].item() == pytest.approx(0.0)
        assert out_lp[0, 7, 0].item() == pytest.approx(300.0)
        assert torch.isinf(out_lp[0, 8, 0])


# ---------------------------------------------------------------------------
# 2. padding_free=False (non-packed mode)
# ---------------------------------------------------------------------------


class TestNonPacked:

    def test_no_offset(self):
        """Batch of 2, no left padding (offsets=0)."""
        topk = 2
        seq_len = 5
        batch_size = 2
        parsed = [_make_parsed(seq_len, topk), _make_parsed(seq_len, topk)]

        out_lp, out_ix = assemble_teacher_topk_logprobs(
            parsed, batch_size=batch_size, seq_len=seq_len, cu_seqlens=None, topk=topk, device=torch.device('cpu'))

        assert out_lp.shape == (batch_size, seq_len, topk)
        for b in range(batch_size):
            lps = parsed[b][0]
            for i in range(seq_len - 1):
                for k in range(topk):
                    assert out_lp[b, i, k].item() == pytest.approx(lps[i][k])
            assert torch.isinf(out_lp[b, seq_len - 1, 0])

    def test_with_offsets(self):
        """Batch of 2 with left padding (offsets=[2, 0])."""
        topk = 1
        seq_len = 6
        batch_size = 2
        parsed = [_make_parsed(4, topk), _make_parsed(6, topk)]
        offsets = [2, 0]

        out_lp, out_ix = assemble_teacher_topk_logprobs(
            parsed,
            batch_size=batch_size,
            seq_len=seq_len,
            cu_seqlens=None,
            topk=topk,
            device=torch.device('cpu'),
            offsets=offsets)

        assert out_lp.shape == (batch_size, seq_len, topk)
        # Sample 0: starts at offset 2, has 3 logprobs (4 tokens - 1)
        lps0 = parsed[0][0]
        assert out_lp[0, 2, 0].item() == pytest.approx(lps0[0][0])
        assert out_lp[0, 4, 0].item() == pytest.approx(lps0[2][0])
        assert torch.isinf(out_lp[0, 5, 0])  # last position for sample 0
        assert torch.isinf(out_lp[0, 0, 0])  # left padding
        assert torch.isinf(out_lp[0, 1, 0])  # left padding

        # Sample 1: starts at offset 0, has 5 logprobs (6 tokens - 1)
        lps1 = parsed[1][0]
        assert out_lp[1, 0, 0].item() == pytest.approx(lps1[0][0])
        assert out_lp[1, 4, 0].item() == pytest.approx(lps1[4][0])
        assert torch.isinf(out_lp[1, 5, 0])
