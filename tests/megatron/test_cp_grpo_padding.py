# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest
import torch
import torch.nn.functional as F
from types import SimpleNamespace

from swift.rl_core.advantage import expand_advantage_to_per_token
from swift.rl_core.data import OnPolicySample
from swift.rlhf_trainers.utils import (build_completion_mask_and_seq_lengths, build_routed_experts_batch,
                                       pad_logps_back_to_batch)


def _naive_pad_reference(logps_rmpad, logits_to_keep, batch_size, seq_lengths, pad_value=-1e10):
    flat = logps_rmpad.squeeze(0)
    rows, masks = [], []
    offset = 0
    for seq_len in seq_lengths[:batch_size].tolist():
        actual_len = min(max(flat.numel() - offset, 0), seq_len)
        seg = flat[offset:offset + actual_len]
        offset += seq_len
        pad_len = logits_to_keep - actual_len
        rows.append(F.pad(seg, (pad_len, 0), value=pad_value))
        mask = torch.zeros(logits_to_keep, dtype=torch.float32, device=flat.device)
        if actual_len > 0:
            mask[pad_len:] = 1.0
        masks.append(mask)
    return torch.stack(rows, dim=0), torch.stack(masks, dim=0)


_DEVICES = ['cpu', 'cuda'] if torch.cuda.is_available() else ['cpu']


@pytest.mark.parametrize('device', _DEVICES)
@pytest.mark.parametrize('batch_size', [1, 2, 3, 4, 8])
@pytest.mark.parametrize('n_pad', [0, 1, 17])
@pytest.mark.parametrize('delta_len', [-3, 0, 68])
def test_pad_logps_back_to_batch_parity(device, batch_size, n_pad, delta_len):
    real_lens = [8 + ((i * 4) % 16) for i in range(batch_size)]
    pad_segs = [4] * n_pad
    seq_lengths = torch.tensor(real_lens + pad_segs, dtype=torch.long, device=device)
    total_real = sum(real_lens)
    total_nnz = max(1, total_real + delta_len)
    logits_to_keep = max(real_lens)

    raw = torch.linspace(-2.0, 1.5, total_nnz, dtype=torch.float32, device=device)
    x_cand = raw.unsqueeze(0).clone().requires_grad_(True)
    x_ref = raw.unsqueeze(0).clone().requires_grad_(True)

    logps_cand, mask_cand = pad_logps_back_to_batch(
        x_cand, logits_to_keep=logits_to_keep, batch_size=batch_size, seq_lengths=seq_lengths)
    logps_ref, mask_ref = _naive_pad_reference(x_ref, logits_to_keep, batch_size, seq_lengths)

    assert torch.equal(logps_cand.detach(), logps_ref.detach())
    assert torch.equal(mask_cand, mask_ref)
    assert logps_cand.grad_fn is not None

    weights = torch.arange(
        1, batch_size * logits_to_keep + 1, dtype=torch.float32, device=device).view(batch_size, logits_to_keep)
    (logps_cand * mask_cand * weights).sum().backward()
    (logps_ref * mask_ref * weights).sum().backward()
    assert torch.equal(x_cand.grad, x_ref.grad)


@pytest.mark.parametrize('real_lens,pad_segs,expected_max', [
    ([12, 16, 20, 12], [4] * 17, 20),
    ([8, 12, 16, 8], [24], 16),
])
def test_build_completion_mask_and_downstream_cp_padding(real_lens, pad_segs, expected_max):
    batch_size, total_real = len(real_lens), sum(real_lens)
    total_tokens = total_real + sum(pad_segs)
    prompt_len = 4

    position_ids = torch.cat([torch.arange(n) for n in real_lens + pad_segs]).unsqueeze(0)
    labels = torch.full((1, total_tokens), -100, dtype=torch.long)
    offset = 0
    for n in real_lens:
        labels[0, offset + prompt_len:offset + n] = torch.arange(10, 10 + n - prompt_len)
        offset += n

    comp_mask, seq_lengths, max_seq_len = build_completion_mask_and_seq_lengths(
        labels, batch_size, padding_free=True, encoded_batch={'position_ids': position_ids}, logits_to_keep=None)
    assert comp_mask.shape == (batch_size, expected_max)
    assert max_seq_len == expected_max
    assert len(seq_lengths) == batch_size + len(pad_segs)

    # Un-truncated seq_lengths preserves padding_to total length for build_routed_experts_batch.
    samples = [
        OnPolicySample(messages=[], encoded={'length': n}, routed_experts=torch.ones((n, 2, 2), dtype=torch.int64))
        for n in real_lens
    ]
    template = SimpleNamespace(padding_side='right', padding_free=True)
    routed = build_routed_experts_batch(
        samples,
        seq_lengths=seq_lengths,
        max_seq_len=max_seq_len,
        template=template,
        device=torch.device('cpu'),
        router_replay_mode='R3')
    assert routed.shape == (1, total_tokens, 2, 2)

    oracle_mask, oracle_lens, _ = build_completion_mask_and_seq_lengths(
        labels[:, :total_real],
        batch_size,
        padding_free=True,
        encoded_batch={'position_ids': torch.cat([torch.arange(n) for n in real_lens]).unsqueeze(0)},
        logits_to_keep=None)
    flat_logps = torch.linspace(-1.5, -0.2, total_tokens, dtype=torch.float32).unsqueeze(0)
    padded_logps, _ = pad_logps_back_to_batch(
        flat_logps, logits_to_keep=max_seq_len, batch_size=batch_size, seq_lengths=seq_lengths)
    oracle_logps, _ = pad_logps_back_to_batch(
        flat_logps[:, :total_real], logits_to_keep=max_seq_len, batch_size=batch_size, seq_lengths=oracle_lens)

    rewards = torch.tensor([1.0, -1.0, 0.5, -0.5], dtype=torch.float32)
    adv_cand = expand_advantage_to_per_token(rewards, comp_mask)
    adv_ref = expand_advantage_to_per_token(rewards, oracle_mask)
    loss_cand = ((-padded_logps * adv_cand) * comp_mask).sum(-1) / comp_mask.sum(-1)
    loss_ref = ((-oracle_logps * adv_ref) * oracle_mask).sum(-1) / oracle_mask.sum(-1)
    assert (loss_cand.mean() - loss_ref.mean()).abs().item() == 0.0


@pytest.mark.parametrize('tp,sp,cp,fp8_recipe,use_enum,expected', [
    (1, False, 1, None, True, 64),
    (1, False, 2, None, True, 128),
    (2, True, 2, None, True, 256),
    (4, True, 2, None, True, 512),
    (1, False, 2, None, False, 128),
    (1, False, 2, 'blockwise', True, 256),
    (1, False, 2, None, 'flash', 2),
    (1, False, 1, None, 'flash', None),
])
def test_get_padding_to_attn_backend(tp, sp, cp, fp8_recipe, use_enum, expected):
    enums = pytest.importorskip('megatron.core.transformer.enums')
    from swift.megatron.utils.utils import get_padding_to

    backend = enums.AttnBackend.flash if use_enum == 'flash' else (enums.AttnBackend.fused if use_enum else 'fused')
    args = SimpleNamespace(
        tensor_model_parallel_size=tp,
        sequence_parallel=sp,
        context_parallel_size=cp,
        fp8_recipe=fp8_recipe,
        attention_backend=backend)
    assert get_padding_to(args) == expected
