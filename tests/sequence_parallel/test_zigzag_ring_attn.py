import importlib.util
import inspect
import pytest
import sys
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import types
from datetime import timedelta

from swift.sequence_parallel.zigzag_ring_attn import get_half_index, get_half_lse, padding


def _make_cu_seqlens(lengths, dtype=torch.int32, device='cpu'):
    lengths = torch.tensor(lengths, dtype=dtype, device=device)
    return torch.cat((lengths.new_zeros(1), lengths.cumsum(0)))


def _reference_get_half_lse(lse, cu_seqlens, front):
    output = torch.empty((lse.shape[0], lse.shape[1] // 2), dtype=lse.dtype, device=lse.device)
    for i in range(len(cu_seqlens) - 1):
        start = int(cu_seqlens[i].item())
        end = int(cu_seqlens[i + 1].item())
        half_length = (end - start) // 2
        destination_start = start // 2
        source_start = start if front else start + half_length
        output[:, destination_start:destination_start + half_length] = lse[:, source_start:source_start + half_length]
    return output


@pytest.mark.parametrize('lengths',
                         ([8], [2, 4, 6], [2, 4, 6, 8, 2, 4, 6], [2, 4, 2, 4, 6, 8, 2, 4, 6], [0, 4, 0, 8, 2, 6, 0, 4]))
@pytest.mark.parametrize('dtype', (torch.float32, torch.bfloat16))
@pytest.mark.parametrize('cu_dtype', (torch.int32, torch.int64))
@pytest.mark.parametrize('front', (True, False))
def test_get_half_lse_matches_reference(lengths, dtype, cu_dtype, front):
    total_length = sum(lengths)
    lse = torch.randn((3, total_length), dtype=dtype, requires_grad=True)
    cu_seqlens = _make_cu_seqlens(lengths, dtype=cu_dtype)

    actual = get_half_lse(lse, cu_seqlens, front=front)
    expected = _reference_get_half_lse(lse.detach(), cu_seqlens, front)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.shape == (3, total_length // 2)
    assert actual.dtype == lse.dtype
    assert actual.device == lse.device


def test_get_half_lse_backward_matches_reference():
    lengths = [2, 4, 6, 8, 2, 4, 6, 8, 2]
    cu_seqlens = _make_cu_seqlens(lengths, dtype=torch.int64)
    lse_actual = torch.randn((2, sum(lengths)), requires_grad=True)
    lse_expected = lse_actual.detach().clone().requires_grad_(True)
    output_grad = torch.randn((2, sum(lengths) // 2))

    actual = get_half_lse(lse_actual, cu_seqlens, front=False)
    expected = _reference_get_half_lse(lse_expected, cu_seqlens, front=False)
    actual.backward(output_grad)
    expected.backward(output_grad)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(lse_actual.grad, lse_expected.grad, rtol=0, atol=0)


def _load_alternate_ring_module():
    import swift.sequence_parallel.zigzag_ring_attn as module

    spec = importlib.util.spec_from_file_location('swift.sequence_parallel._zigzag_ring_attn_probe', module.__file__)
    copy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(copy)
    return copy


def test_get_half_lse_scripts_when_available():
    if getattr(getattr(torch, 'jit', None), 'script', None) is None:
        assert inspect.isfunction(get_half_lse)
    else:
        assert isinstance(get_half_lse, torch.jit.ScriptFunction)


@pytest.mark.parametrize('lengths', ([2, 4], [2, 0, 4, 2, 4, 2, 8, 2, 6]))
@pytest.mark.parametrize('front', (True, False))
def test_get_half_lse_without_torchscript(monkeypatch, lengths, front):
    if hasattr(torch, 'jit'):
        monkeypatch.delattr(torch.jit, 'script', raising=False)
        monkeypatch.delattr(torch.jit, 'annotate', raising=False)
    eager = _load_alternate_ring_module().get_half_lse
    assert inspect.isfunction(eager)

    cu_seqlens = _make_cu_seqlens(lengths)
    lse = torch.arange(2 * sum(lengths), dtype=torch.float32).reshape(2, -1).requires_grad_()
    ref_lse = lse.detach().clone().requires_grad_()
    actual = eager(lse, cu_seqlens, front=front)
    expected = _reference_get_half_lse(ref_lse, cu_seqlens, front)
    output_grad = torch.arange(actual.numel(), dtype=lse.dtype).reshape_as(actual)
    actual.backward(output_grad)
    expected.backward(output_grad)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(lse.grad, ref_lse.grad, rtol=0, atol=0)


def test_torchscript_error_is_not_silently_ignored(monkeypatch):

    def fail_compilation(_):
        raise RuntimeError('script compilation test sentinel')

    if not hasattr(torch, 'jit'):
        pytest.skip('torch.jit namespace is unavailable')
    monkeypatch.setattr(torch.jit, 'script', fail_compilation, raising=False)
    with pytest.raises(RuntimeError, match='script compilation test sentinel'):
        _load_alternate_ring_module()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is not available')
@pytest.mark.parametrize('dtype', (torch.float32, torch.bfloat16))
@pytest.mark.parametrize('front', (True, False))
def test_get_half_lse_cuda_forward_matches_reference(dtype, front):
    lengths = [2, 4, 6, 8, 2, 4, 6, 8, 2]
    cu_seqlens = _make_cu_seqlens(lengths, dtype=torch.int32, device='cuda')
    lse = torch.randn((3, sum(lengths)), dtype=dtype, device='cuda', requires_grad=True)

    actual = get_half_lse(lse, cu_seqlens, front=front)
    expected = _reference_get_half_lse(lse.detach(), cu_seqlens, front)
    torch.cuda.synchronize()

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.device == lse.device


def _reference_get_half_index(cu_seqlens, front):
    if len(cu_seqlens) == 2:
        mid = int(cu_seqlens[-1].item()) // 2
        return slice(None, mid) if front else slice(mid, None)
    indices = []
    for i in range(len(cu_seqlens) - 1):
        start = int(cu_seqlens[i].item())
        end = int(cu_seqlens[i + 1].item())
        mid = (start + end) // 2
        indices.extend(range(start, mid) if front else range(mid, end))
    return torch.tensor(indices, dtype=torch.long, device=cu_seqlens.device)


def _reference_padding(tensor, cu_seqlens, padding_value, front):
    if len(cu_seqlens) == 2:
        pad = torch.full_like(tensor, padding_value)
        return torch.cat((tensor, pad), dim=0) if front else torch.cat((pad, tensor), dim=0)
    output = []
    acc = 0
    for i in range(len(cu_seqlens) - 1):
        start = int(cu_seqlens[i].item())
        end = int(cu_seqlens[i + 1].item())
        half_len = (end - start) // 2
        acc += half_len
        half_start = start // 2
        local_tensor = tensor[half_start:half_start + half_len]
        pad = torch.full_like(local_tensor, padding_value)
        output.extend((local_tensor, pad) if front else (pad, local_tensor))
    assert acc == tensor.shape[0]
    return torch.cat(output, dim=0)


@pytest.mark.parametrize('cu_dtype', (torch.int32, torch.int64))
@pytest.mark.parametrize('device', ('cpu', 'cuda'))
@pytest.mark.parametrize('front', (True, False))
@pytest.mark.parametrize('use_output_size', (False, True))
def test_get_half_index_single_doc(cu_dtype, device, front, use_output_size):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA is not available')
    cu_seqlens = _make_cu_seqlens([8], dtype=cu_dtype, device=device)
    kwargs = {'front': front, 'output_size': 4} if use_output_size else {'front': front}
    idx = get_half_index(cu_seqlens, **kwargs)
    expected = _reference_get_half_index(cu_seqlens, front)

    assert isinstance(idx, slice)
    if front:
        assert idx.start is None and isinstance(idx.stop, int) and idx.stop == 4
    else:
        assert isinstance(idx.start, int) and idx.start == 4 and idx.stop is None
    t = torch.arange(8, dtype=torch.float32, device=device)
    assert torch.equal(t[idx], t[expected])


@pytest.mark.parametrize('cu_dtype', (torch.int32, torch.int64))
@pytest.mark.parametrize('device', ('cpu', 'cuda'))
@pytest.mark.parametrize('front', (True, False))
@pytest.mark.parametrize('use_output_size', (False, True))
def test_get_half_index_packed_even(cu_dtype, device, front, use_output_size):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA is not available')
    lengths = [2, 4, 6, 8]
    cu_seqlens = _make_cu_seqlens(lengths, dtype=cu_dtype, device=device)
    kwargs = {'front': front, 'output_size': sum(lengths) // 2} if use_output_size else {'front': front}
    idx = get_half_index(cu_seqlens, **kwargs)
    expected = _reference_get_half_index(cu_seqlens, front)

    assert isinstance(idx, torch.Tensor)
    assert idx.dtype == torch.long
    assert idx.device == cu_seqlens.device
    assert torch.equal(idx, expected)

    q = torch.randn((sum(lengths), 3, 4), dtype=torch.bfloat16, device=device)
    assert torch.equal(q[idx], q[expected])

    dq = torch.zeros_like(q)
    dq_ref = torch.zeros_like(q)
    grad = torch.randn((sum(lengths) // 2, 3, 4), dtype=torch.bfloat16, device=device)
    dq[idx] += grad
    dq_ref[expected] += grad
    assert torch.equal(dq, dq_ref)


@pytest.mark.parametrize(('lengths', 'use_output_size'), [
    ([3, 5], False),
    ([1, 7], False),
    ([1, 1], False),
    ([4, 0, 6], False),
    ([4, 0, 6], True),
])
@pytest.mark.parametrize('device', ('cpu', 'cuda'))
@pytest.mark.parametrize('front', (True, False))
def test_get_half_index_odd_and_zero_segments(lengths, use_output_size, device, front):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA is not available')
    cu_seqlens = _make_cu_seqlens(lengths, dtype=torch.int64, device=device)
    expected = _reference_get_half_index(cu_seqlens, front)
    kwargs = {'front': front, 'output_size': expected.numel()} if use_output_size else {'front': front}
    idx = get_half_index(cu_seqlens, **kwargs)

    assert isinstance(idx, torch.Tensor)
    assert idx.dtype == torch.long
    assert idx.device == cu_seqlens.device
    assert torch.equal(idx, expected)


def test_get_half_index_output_size_mismatch_cpu():
    # CPU-only: CUDA repeat_interleave raises CUDA_KERNEL_ASSERT on output_size mismatch.
    cu_seqlens = _make_cu_seqlens([3, 5], dtype=torch.int64, device='cpu')
    with pytest.raises(RuntimeError):
        get_half_index(cu_seqlens, front=True, output_size=4)


@pytest.mark.parametrize('dtype', (torch.bfloat16, torch.float32))
@pytest.mark.parametrize('padding_value', (0, -1e5))
@pytest.mark.parametrize('front', (True, False))
@pytest.mark.parametrize('pass_half_index', (False, True))
def test_padding_single_doc(dtype, padding_value, front, pass_half_index):
    cu_seqlens = _make_cu_seqlens([8], dtype=torch.int32)
    t = torch.randn((4, 2, 4), dtype=dtype, requires_grad=True)
    t_ref = t.detach().clone().requires_grad_(True)
    if pass_half_index:
        hi = slice(None, 4) if front else slice(4, None)
        actual = padding(t, cu_seqlens, padding_value, front=front, half_index=hi)
    else:
        actual = padding(t, cu_seqlens, padding_value, front=front)
    expected = _reference_padding(t_ref, cu_seqlens, padding_value, front=front)

    assert torch.equal(actual, expected)
    grad_out = torch.randn_like(actual)
    actual.backward(grad_out)
    expected.backward(grad_out)
    assert torch.equal(t.grad, t_ref.grad)


@pytest.mark.parametrize('shape', ((6, 4, 8), (6, 4, 1)))
@pytest.mark.parametrize('dtype', (torch.bfloat16, torch.float32))
@pytest.mark.parametrize('device', ('cpu', 'cuda'))
@pytest.mark.parametrize('padding_value', (0, -1e5))
@pytest.mark.parametrize('front', (True, False))
@pytest.mark.parametrize('use_half_index', (False, True))
def test_padding_packed_shapes_dtypes(shape, dtype, device, padding_value, front, use_half_index):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA is not available')
    cu_seqlens = _make_cu_seqlens([2, 4, 6], dtype=torch.int32, device=device)
    t = torch.randn(shape, dtype=dtype, device=device)
    if use_half_index:
        hi = get_half_index(cu_seqlens, front=front)
        actual = padding(t, cu_seqlens, padding_value, front=front, half_index=hi)
    else:
        actual = padding(t, cu_seqlens, padding_value, front=front)
    expected = _reference_padding(t, cu_seqlens, padding_value, front=front)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize('front', (True, False))
def test_padding_packed_odd_standalone(front):
    cu_seqlens = _make_cu_seqlens([3, 5], dtype=torch.int32)
    t = torch.randn((3, 2, 4), dtype=torch.float32)
    actual = padding(t, cu_seqlens, 0, front=front)
    expected = _reference_padding(t, cu_seqlens, 0, front=front)
    assert actual.shape == (6, 2, 4)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize('dtype', (torch.bfloat16, torch.float32))
@pytest.mark.parametrize('front', (True, False))
@pytest.mark.parametrize('use_half_index', (False, True))
def test_padding_packed_grad(dtype, front, use_half_index):
    cu_seqlens = _make_cu_seqlens([2, 4, 6], dtype=torch.int32)
    t = torch.randn((6, 4, 8), dtype=dtype, requires_grad=True)
    t_ref = t.detach().clone().requires_grad_(True)
    if use_half_index:
        hi = get_half_index(cu_seqlens, front=front)
        actual = padding(t, cu_seqlens, -1e5, front=front, half_index=hi)
    else:
        actual = padding(t, cu_seqlens, -1e5, front=front)
    expected = _reference_padding(t_ref, cu_seqlens, -1e5, front=front)

    assert torch.equal(actual, expected)
    grad_out = torch.randn_like(actual)
    actual.backward(grad_out)
    expected.backward(grad_out)
    assert torch.equal(t.grad, t_ref.grad)


def test_padding_invalid_len_assert():
    cu_seqlens = _make_cu_seqlens([2, 4, 6], dtype=torch.int32)
    with pytest.raises(AssertionError):
        padding(torch.randn((5, 2, 4)), cu_seqlens, 0, front=True)
    with pytest.raises(AssertionError):
        padding(torch.randn((6, 2, 4)), cu_seqlens, 0, front=True, half_index=torch.arange(5, dtype=torch.long))


def _stub_flash_attn_varlen_forward(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        dropout_p=0.0,
        softmax_scale=None,
        causal=False,
        window_size=(-1, -1),
        softcap=0.0,
        alibi_slopes=None,
        return_softmax=False,
        block_table=None,
):
    scale = q.shape[-1]**(-0.5) if softmax_scale is None else softmax_scale
    block_out = torch.empty_like(q)
    block_lse = torch.empty((q.shape[1], q.shape[0]), dtype=torch.float32, device=q.device)
    for i in range(len(cu_seqlens_q) - 1):
        qs, qe = int(cu_seqlens_q[i].item()), int(cu_seqlens_q[i + 1].item())
        ks, ke = int(cu_seqlens_k[i].item()), int(cu_seqlens_k[i + 1].item())
        if qe == qs or ke == ks:
            continue
        scores = torch.einsum('qhd,khd->hqk', q[qs:qe].float(), k[ks:ke].float()) * scale
        if causal:
            mask = torch.ones((qe - qs, ke - ks), dtype=torch.bool, device=q.device).triu(diagonal=1)
            scores = scores.masked_fill(mask.unsqueeze(0), float('-inf'))
        lse_seg = torch.logsumexp(scores, dim=-1)
        probs = torch.exp(scores - lse_seg.unsqueeze(-1))
        block_out[qs:qe] = torch.einsum('hqk,khd->qhd', probs, v[ks:ke].float()).to(q.dtype)
        block_lse[:, qs:qe] = lse_seg
    return block_out, block_lse, None, None


def _stub_flash_attn_varlen_backward(
        dout,
        q,
        k,
        v,
        out,
        softmax_lse,
        dq,
        dk,
        dv,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        dropout_p=0.0,
        softmax_scale=None,
        causal=False,
        window_size=(-1, -1),
        softcap=0.0,
        alibi_slopes=None,
        deterministic=False,
        rng_state=None,
):
    scale = q.shape[-1]**(-0.5) if softmax_scale is None else softmax_scale
    for i in range(len(cu_seqlens_q) - 1):
        qs, qe = int(cu_seqlens_q[i].item()), int(cu_seqlens_q[i + 1].item())
        ks, ke = int(cu_seqlens_k[i].item()), int(cu_seqlens_k[i + 1].item())
        if qe == qs or ke == ks:
            continue
        qf = q[qs:qe].float()
        kf = k[ks:ke].float()
        vf = v[ks:ke].float()
        doutf = dout[qs:qe].float()
        outf = out[qs:qe].float()
        scores = torch.einsum('qhd,khd->hqk', qf, kf) * scale
        if causal:
            mask = torch.ones((qe - qs, ke - ks), dtype=torch.bool, device=q.device).triu(diagonal=1)
            scores = scores.masked_fill(mask.unsqueeze(0), float('-inf'))
        probs = torch.exp(scores - softmax_lse[:, qs:qe].unsqueeze(-1))
        dv_seg = torch.einsum('hqk,qhd->khd', probs, doutf)
        dprobs = torch.einsum('qhd,khd->hqk', doutf, vf)
        delta = (doutf * outf).sum(dim=-1).transpose(0, 1).unsqueeze(-1)
        dscores = probs * (dprobs - delta)
        dq_seg = torch.einsum('hqk,khd->qhd', dscores, kf) * scale
        dk_seg = torch.einsum('hqk,qhd->khd', dscores, qf) * scale
        dq[qs:qe].copy_(dq_seg.to(dq.dtype))
        dk[ks:ke].copy_(dk_seg.to(dk.dtype))
        dv[ks:ke].copy_(dv_seg.to(dv.dtype))


def _zigzag_rank_indices(lengths, rank, world_size):
    indices = []
    offset = 0
    for length in lengths:
        chunk = length // (2 * world_size)
        front_start = offset + rank * chunk
        back_start = offset + (2 * world_size - 1 - rank) * chunk
        indices.extend(range(front_start, front_start + chunk))
        indices.extend(range(back_start, back_start + chunk))
        offset += length
    return torch.tensor(indices, dtype=torch.long)


def _full_seq_attention_oracle(q_global, k_global, v_global, cu_seqlens, dout_global):
    q_ref = q_global.detach().float().requires_grad_(True)
    k_ref = k_global.detach().float().requires_grad_(True)
    v_ref = v_global.detach().float().requires_grad_(True)
    scale = q_global.shape[-1]**(-0.5)

    out_segs = []
    for i in range(len(cu_seqlens) - 1):
        s, e = int(cu_seqlens[i].item()), int(cu_seqlens[i + 1].item())
        scores = torch.einsum('qhd,khd->hqk', q_ref[s:e], k_ref[s:e]) * scale
        mask = torch.ones((e - s, e - s), dtype=torch.bool, device=q_ref.device).triu(diagonal=1)
        scores = scores.masked_fill(mask.unsqueeze(0), float('-inf'))
        probs = torch.softmax(scores, dim=-1)
        out_segs.append(torch.einsum('hqk,khd->qhd', probs, v_ref[s:e]))
    out_ref = torch.cat(out_segs, dim=0)
    out_ref.backward(dout_global.detach().float())
    dtype = q_global.dtype
    return out_ref.to(dtype), q_ref.grad.to(dtype), k_ref.grad.to(dtype), v_ref.grad.to(dtype)


def _assert_close_with_rel_l2(actual, expected, dtype, max_rel_l2):
    rtol, atol = (1e-4, 1e-5) if dtype == torch.float32 else (2e-2, 2e-2)
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
    denom = expected.float().norm()
    rel_l2 = (actual.float() - expected.float()).norm() / (denom if denom > 0 else 1.0)
    assert rel_l2.item() <= max_rel_l2, f'rel_l2={rel_l2.item():.6e} > {max_rel_l2:.6e}'


def _make_non_contiguous_dout(dout_local, is_4d):
    base = dout_local.unsqueeze(0) if is_4d else dout_local
    # Transpose (..., H, D) -> (..., D, H), clone contiguous, then transpose back so view is non-contiguous.
    view = base.transpose(-2, -1).contiguous().transpose(-2, -1)
    assert not view.is_contiguous()
    return view


def _check_e2e_stubbed_varlen_ring(rank, rendezvous, world_size, length_cases):
    fa_pkg = types.ModuleType('flash_attn')
    fa_iface = types.ModuleType('flash_attn.flash_attn_interface')
    fa_iface._flash_attn_varlen_forward = _stub_flash_attn_varlen_forward
    fa_iface._flash_attn_varlen_backward = _stub_flash_attn_varlen_backward
    fa_pkg.flash_attn_interface = fa_iface
    sys.modules['flash_attn'] = fa_pkg
    sys.modules['flash_attn.flash_attn_interface'] = fa_iface

    import swift.sequence_parallel.zigzag_ring_attn as zra

    dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=world_size, timeout=timedelta(60))
    try:
        num_heads, head_dim = 2, 8
        for lengths in length_cases:
            cu_seqlens = _make_cu_seqlens(lengths, dtype=torch.int32)
            total_len = sum(lengths)
            rank_slices = [_zigzag_rank_indices(lengths, r, world_size) for r in range(world_size)]
            rank_slice = rank_slices[rank]

            for dtype in (torch.bfloat16, torch.float16, torch.float32):
                gen = torch.Generator().manual_seed(123 + total_len)
                q_global = torch.randn((total_len, num_heads, head_dim), dtype=dtype, generator=gen)
                k_global = torch.randn((total_len, num_heads, head_dim), dtype=dtype, generator=gen)
                v_global = torch.randn((total_len, num_heads, head_dim), dtype=dtype, generator=gen)
                dout_global = torch.randn((total_len, num_heads, head_dim), dtype=dtype, generator=gen)

                ref_out, ref_dq, ref_dk, ref_dv = _full_seq_attention_oracle(q_global, k_global, v_global, cu_seqlens,
                                                                             dout_global)
                max_rel_l2 = 1e-4 if dtype == torch.float32 else (5e-3 if dtype == torch.float16 else 2e-2)

                for is_4d in (False, True):
                    for non_contig_dout in (False, True):
                        q_in = q_global[rank_slice].clone().detach()
                        k_in = k_global[rank_slice].clone().detach()
                        v_in = v_global[rank_slice].clone().detach()
                        if is_4d:
                            q_in, k_in, v_in = q_in.unsqueeze(0), k_in.unsqueeze(0), v_in.unsqueeze(0)
                        q_in.requires_grad_(True)
                        k_in.requires_grad_(True)
                        v_in.requires_grad_(True)

                        out = zra.ZigZagRingFlashAttnVarlenFunc.apply(
                            q_in,
                            k_in,
                            v_in,
                            cu_seqlens,
                            max(lengths),
                            0.0,
                            None,
                            True,
                            (-1, -1),
                            None,
                            False,
                            False,
                            dist.group.WORLD,
                        )
                        _assert_close_with_rel_l2(out.squeeze(0), ref_out[rank_slice], dtype, max_rel_l2)

                        dout_local = dout_global[rank_slice]
                        dout_in = (
                            _make_non_contiguous_dout(dout_local, is_4d=True)
                            if non_contig_dout else dout_local.unsqueeze(0))
                        out.backward(dout_in)

                        dq_actual = q_in.grad.squeeze(0) if is_4d else q_in.grad
                        dk_actual = k_in.grad.squeeze(0) if is_4d else k_in.grad
                        dv_actual = v_in.grad.squeeze(0) if is_4d else v_in.grad
                        _assert_close_with_rel_l2(dq_actual, ref_dq[rank_slice], dtype, max_rel_l2)
                        _assert_close_with_rel_l2(dk_actual, ref_dk[rank_slice], dtype, max_rel_l2)
                        _assert_close_with_rel_l2(dv_actual, ref_dv[rank_slice], dtype, max_rel_l2)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason='Gloo is not available')
@pytest.mark.parametrize(('world_size', 'length_cases'), [
    (2, ([24], [4, 8, 4, 8])),
    (4, ([16], [8, 16])),
])
def test_e2e_stubbed_varlen_ring(tmp_path, world_size, length_cases):
    rendezvous = (tmp_path / f'rendezvous_{world_size}').as_uri()
    mp.spawn(_check_e2e_stubbed_varlen_ring, args=(rendezvous, world_size, length_cases), nprocs=world_size)


def test_zigzag_ring_dropout_not_implemented(monkeypatch):
    import swift.sequence_parallel.zigzag_ring_attn as zra

    cu_seqlens = _make_cu_seqlens([8], dtype=torch.int32)
    q = torch.randn((1, 4, 2, 8), dtype=torch.float32)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    out = torch.randn_like(q)
    dout = torch.randn_like(q)
    softmax_lse = torch.randn((1, 2, 4), dtype=torch.float32)
    hi0 = slice(None, 2)
    hi1 = slice(2, None)

    with pytest.raises(NotImplementedError, match='dropout_p > 0'):
        zra.zigzag_ring_flash_attn_varlen_forward(
            None, q, k, v, cu_seqlens, 8, hi0, hi1, softmax_scale=8**-0.5, dropout_p=0.1, causal=True)

    with pytest.raises(NotImplementedError, match='dropout_p > 0'):
        zra.zigzag_ring_flash_attn_varlen_backward(
            None,
            dout,
            q,
            k,
            v,
            out,
            softmax_lse,
            cu_seqlens,
            8,
            hi0,
            hi1,
            softmax_scale=8**-0.5,
            dropout_p=0.1,
            causal=True)

    monkeypatch.setattr(dist, 'get_world_size', lambda group=None: 2)
    with pytest.raises(NotImplementedError, match='dropout_p > 0'):
        zra.ZigZagRingFlashAttnVarlenFunc.apply(q, k, v, cu_seqlens, 8, 0.1, None, True, (-1, -1), None, False, False,
                                                None)


@pytest.mark.parametrize(
    'lengths', ([3, 5, 2, 4, 6, 8, 2], [3, 5, 2, 4, 6, 8, 2, 4]), ids=['scalar_branch', 'vector_branch'])
@pytest.mark.parametrize('front', (True, False))
def test_get_half_lse_odd_lengths_raise(lengths, front):
    # zigzag requires even segment lengths (split asserts cu_seqlens % 2 == 0 upstream). An odd
    # packed segment makes the half-length bookkeeping inconsistent, so get_half_lse fails loudly
    # rather than silently writing overlapping/garbage slices -- on both the scalar (numel <= 8)
    # and the vectorized (numel >= 9) branch. Even-length parity across the 8/9 boundary,
    # zero-length segments included, is test_get_half_lse_matches_reference.
    cu_seqlens = _make_cu_seqlens(lengths, dtype=torch.int32)
    lse = torch.randn((2, sum(lengths)), dtype=torch.float32)
    with pytest.raises(RuntimeError):
        get_half_lse(lse, cu_seqlens, front=front)


@pytest.mark.parametrize('front', (True, False))
def test_padding_packed_odd_large_numel(front):
    # At numel >= 9 with odd standalone segments the acc*2 != total_len guard keeps the per-segment
    # baseline instead of the vectorized index path. The invariant is exact parity with the
    # independent per-segment reference (odd segments index by start//2 and may clip at the tail).
    lengths = [3, 5, 2, 4, 6, 8, 2, 4]
    cu_seqlens = _make_cu_seqlens(lengths, dtype=torch.int32)
    assert cu_seqlens.numel() == 9
    half_rows = sum(length // 2 for length in lengths)
    t = torch.randn((half_rows, 2, 4), dtype=torch.float32)
    actual = padding(t, cu_seqlens, 0, front=front)
    expected = _reference_padding(t, cu_seqlens, 0, front=front)
    assert actual.shape == expected.shape
    assert torch.equal(actual, expected)
