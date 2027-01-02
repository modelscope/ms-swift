import pytest
import torch
from types import SimpleNamespace

from swift.sequence_parallel.sequence_parallel import SequenceParallel
from swift.utils import get_cu_seqlens_from_position_ids


def _make_sp(world_size: int = 4, rp_world_size: int = 1) -> SequenceParallel:
    sp = SequenceParallel.__new__(SequenceParallel)
    sp.world_size = world_size
    sp.rp_world_size = rp_world_size
    sp.sp_world_size = world_size // rp_world_size
    sp.extra_kwargs = {}
    sp.tokenizer = SimpleNamespace(pad_token_id=0)
    sp.model_dtype = torch.bfloat16
    return sp


def test_pad_aligns_embedding_padding_value_dtype_on_cpu():
    sp = _make_sp(world_size=4)
    embeds = torch.randn(2, 5, 16, dtype=torch.bfloat16)
    pad_emb = torch.zeros((1, 16), dtype=torch.float32)

    padded = sp.pad(embeds, padding_value=pad_emb)

    assert padded.shape == (2, 8, 16)
    assert padded.dtype == torch.bfloat16
    assert padded.device == embeds.device
    assert torch.equal(padded[:, :5], embeds)
    assert torch.count_nonzero(padded[:, 5:]) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is required for CPU-offload device mismatch test')
def test_pad_aligns_cpu_padding_value_with_cuda_embeds():
    sp = _make_sp(world_size=4)
    embeds = torch.randn(1, 5, 16, device='cuda', dtype=torch.bfloat16)
    cpu_pad_emb = torch.zeros((1, 16), device='cpu', dtype=torch.float32)

    padded = sp.pad(embeds, padding_value=cpu_pad_emb)

    assert padded.shape == (1, 8, 16)
    assert padded.device == embeds.device
    assert padded.dtype == embeds.dtype
    assert torch.equal(padded[:, :5], embeds)
    assert torch.count_nonzero(padded[:, 5:]) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is required for CPU-offload device mismatch test')
def test_pad_and_split_inputs_with_cpu_offloaded_embed_tokens():
    sp = _make_sp(world_size=4)
    sp.split = lambda x, dim=1, position_ids=None: x
    embed_tokens = torch.nn.Embedding(32, 16, device='cpu', dtype=torch.float32)
    embeds = torch.randn(1, 5, 16, device='cuda', dtype=torch.bfloat16)

    _, out_embeds, *_ = sp.pad_and_split_inputs(
        input_ids=None,
        input_embeds=embeds,
        labels=None,
        position_ids=None,
        attention_mask=None,
        loss_scale=None,
        embed_tokens=embed_tokens,
    )

    assert out_embeds.shape == (1, 8, 16)
    assert out_embeds.device == embeds.device
    assert out_embeds.dtype == embeds.dtype
    assert torch.equal(out_embeds[:, :5], embeds)
    assert torch.count_nonzero(out_embeds[:, 5:]) == 0


def _make_rp_sp(world_size: int, rp_world_size: int, rp_rank: int = 0) -> SequenceParallel:
    sp = _make_sp(world_size=world_size, rp_world_size=rp_world_size)
    sp._dim_rank = lambda name, default=-1: rp_rank if name == 'ring' else default
    return sp


def _make_position_ids(lengths, device='cpu'):
    return torch.cat([torch.arange(length, device=device) for length in lengths]).unsqueeze(0)


def _naive_pad(tensor, padding_value, position_ids, world_size, rp_world_size, dim=1):
    w = world_size * 2 if rp_world_size > 1 else world_size

    def _do_pad(t):
        pad_num = (w - (t.shape[dim] % w)) % w
        if pad_num == 0:
            return t
        if not isinstance(padding_value, torch.Tensor):
            pad_shape = (*t.shape[:dim], pad_num, *t.shape[dim + 1:]) if dim != -1 else (*t.shape[:dim], pad_num)
            return torch.cat([t, torch.full(pad_shape, padding_value, dtype=t.dtype, device=t.device)], dim=dim)
        pad = padding_value.to(device=t.device, dtype=t.dtype)
        return torch.cat([t, pad.unsqueeze(0).repeat(t.shape[0], pad_num, 1)], dim=dim)

    if position_ids is not None and rp_world_size > 1:
        if dim not in (1, -1):
            raise NotImplementedError()
        cu = get_cu_seqlens_from_position_ids(position_ids)
        return torch.cat([
            _do_pad(tensor[:, int(cu[i]):int(cu[i + 1])] if dim == 1 else tensor[..., int(cu[i]):int(cu[i + 1])])
            for i in range(len(cu) - 1)
        ],
                         dim=dim)
    return _do_pad(tensor)


def _naive_split_packed(value, cu_seqlens, rp_world_size, rp_rank, dim=1):
    if dim not in (1, -1):
        raise NotImplementedError()
    world = 2 * rp_world_size
    parts = []
    for i in range(len(cu_seqlens) - 1):
        sub = value[:, int(cu_seqlens[i]):int(cu_seqlens[i + 1])] if dim == 1 else value[
            ..., int(cu_seqlens[i]):int(cu_seqlens[i + 1])]
        chunks = sub.chunk(world, dim=dim)
        parts.extend([chunks[rp_rank], chunks[world - 1 - rp_rank]])
    return torch.cat(parts, dim=dim).contiguous()


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('world_size,rp_world_size', [(2, 2), (4, 2), (4, 4)])
@pytest.mark.parametrize('case', ['single_doc', 'unaligned_1d', 'unaligned_embeds', 'already_aligned', 'mrope_3d'])
def test_pad_packed_parity(device, world_size, rp_world_size, case):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA is required')
    sp = _make_rp_sp(world_size=world_size, rp_world_size=rp_world_size)
    w = world_size * 2
    torch.manual_seed(0)

    if case == 'single_doc':
        lengths, dim, pad_val = [5], 1, 0.0
        x = torch.randn(1, sum(lengths), 8, device=device, dtype=torch.bfloat16)
    elif case == 'unaligned_1d':
        lengths, dim, pad_val = [3, 5, 2], 1, -1
        x = torch.arange(sum(lengths), device=device, dtype=torch.long).unsqueeze(0)
    elif case == 'unaligned_embeds':
        lengths, dim = [3, 5, 2], 1
        x = torch.randn(2, sum(lengths), 8, device=device, dtype=torch.bfloat16, requires_grad=True)
        pad_val = torch.randn(1, 8, device=device, dtype=torch.bfloat16, requires_grad=True)
    elif case == 'already_aligned':
        lengths, dim, pad_val = [w, 2 * w], 1, 0.0
        x = torch.randn(2, sum(lengths), 8, device=device, dtype=torch.bfloat16)
    else:  # mrope_3d
        lengths, dim, pad_val = [3, 5], -1, -1
        x = torch.arange(3 * sum(lengths), device=device, dtype=torch.long).reshape(3, 1, sum(lengths))

    pos_ids = _make_position_ids(lengths, device=device)
    ref_x = x.detach().clone().requires_grad_(x.requires_grad)
    ref_pad = pad_val.detach().clone().requires_grad_(True) if isinstance(pad_val, torch.Tensor) else pad_val
    actual = sp.pad(x, padding_value=pad_val, position_ids=pos_ids, dim=dim)
    expected = _naive_pad(ref_x, ref_pad, pos_ids, world_size, rp_world_size, dim=dim)
    assert torch.equal(actual, expected)
    if case == 'already_aligned':
        assert actual is x and actual.data_ptr() == x.data_ptr()
    if x.requires_grad:
        grad_w = torch.randint(-4, 5, actual.shape, device=actual.device).to(actual.dtype)
        (actual * grad_w).sum().backward()
        (expected * grad_w).sum().backward()
        assert torch.equal(x.grad, ref_x.grad) and torch.equal(pad_val.grad, ref_pad.grad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is required for CPU-offload grad test')
@pytest.mark.parametrize('world_size,rp_world_size', [(2, 2), (4, 2), (4, 4)])
@pytest.mark.parametrize('lengths', [[5], [3, 5, 2]])
def test_pad_packed_cpu_offload_grad_parity(world_size, rp_world_size, lengths):
    sp = _make_rp_sp(world_size=world_size, rp_world_size=rp_world_size)
    torch.manual_seed(1)
    x = torch.randn(2, sum(lengths), 8, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    cpu_pad = torch.randn(1, 8, device='cpu', dtype=torch.float32, requires_grad=True)
    ref_x = x.detach().clone().requires_grad_(True)
    ref_pad = cpu_pad.detach().clone().requires_grad_(True)
    pos_ids = _make_position_ids(lengths, device='cuda')

    actual = sp.pad(x, padding_value=cpu_pad, position_ids=pos_ids, dim=1)
    expected = _naive_pad(ref_x, ref_pad, pos_ids, world_size, rp_world_size, dim=1)

    assert actual.device == x.device and actual.dtype == x.dtype
    assert torch.equal(actual, expected)

    grad_w = torch.randint(-4, 5, actual.shape, device='cuda').to(actual.dtype)
    (actual * grad_w).sum().backward()
    (expected * grad_w).sum().backward()
    assert torch.equal(x.grad, ref_x.grad)
    assert torch.equal(cpu_pad.grad, ref_pad.grad)


@pytest.mark.parametrize('lengths', [[5], [3, 5]])
def test_pad_packed_dim0_boundary(lengths):
    pos_ids = _make_position_ids(lengths)
    x = torch.arange(sum(lengths) * 4).reshape(sum(lengths), 4)

    sp_rp1 = _make_rp_sp(world_size=4, rp_world_size=1)
    assert torch.equal(
        sp_rp1.pad(x, padding_value=-1, position_ids=pos_ids, dim=0), _naive_pad(x, -1, pos_ids, 4, 1, 0))

    sp_rp2 = _make_rp_sp(world_size=4, rp_world_size=2)
    with pytest.raises(NotImplementedError):
        sp_rp2.pad(x, padding_value=-1, position_ids=pos_ids, dim=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is required for device mismatch test')
@pytest.mark.parametrize('tensor_dev,pos_dev', [('cuda', 'cpu'), ('cpu', 'cuda')])
@pytest.mark.parametrize('lengths', [[5], [3, 5, 2]])
def test_pad_packed_device_mismatch(tensor_dev, pos_dev, lengths):
    sp = _make_rp_sp(world_size=4, rp_world_size=2)
    x = torch.randn(1, sum(lengths), 8, device=tensor_dev, dtype=torch.bfloat16)
    pos_ids = _make_position_ids(lengths, device=pos_dev)
    actual = sp.pad(x, padding_value=0.0, position_ids=pos_ids, dim=1)
    expected = _naive_pad(x, 0.0, pos_ids, 4, 2, dim=1)
    assert actual.device == x.device
    assert torch.equal(actual, expected)


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('rp_world_size', [2, 4])
@pytest.mark.parametrize('case', ['single_doc', 'multi_doc_grad', 'zero_len_segment', 'mrope_3d'])
def test_split_packed_parity(device, rp_world_size, case):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA is required')
    world = 2 * rp_world_size
    torch.manual_seed(2)

    if case == 'single_doc':
        cu = torch.tensor([0, 2 * world], dtype=torch.int32, device=device)
        dim, x = 1, torch.randn(1, 2 * world, 8, device=device, dtype=torch.float32)
    elif case == 'multi_doc_grad':
        cu = torch.tensor([0, world, 3 * world, 4 * world], dtype=torch.int32, device=device)
        dim, x = 1, torch.randn(2, 4 * world, 8, device=device, dtype=torch.bfloat16, requires_grad=True)
    elif case == 'zero_len_segment':
        cu = torch.tensor([0, world, world, 2 * world], dtype=torch.int32, device=device)
        dim, x = 1, torch.randn(1, 2 * world, 8, device=device, dtype=torch.float32)
    else:  # mrope_3d
        cu = torch.tensor([0, world, 3 * world], dtype=torch.int32, device=device)
        dim, x = -1, torch.arange(3 * 3 * world, device=device, dtype=torch.long).reshape(3, 1, 3 * world)

    for rp_rank in range(rp_world_size):
        sp = _make_rp_sp(world_size=rp_world_size, rp_world_size=rp_world_size, rp_rank=rp_rank)
        ref_x = x.detach().clone().requires_grad_(x.requires_grad)
        actual = sp._split_packed(x, cu, dim=dim)
        expected = _naive_split_packed(ref_x, cu, rp_world_size, rp_rank, dim=dim)
        assert torch.equal(actual, expected)
        assert actual.is_contiguous()
        if x.requires_grad:
            grad_w = torch.randn_like(actual)
            (actual * grad_w).sum().backward()
            (expected * grad_w).sum().backward()
            assert torch.equal(x.grad, ref_x.grad)
            x.grad = None


@pytest.mark.parametrize('cu_list', [[0, 8], [0, 4, 8]])
def test_split_packed_dim0_raises(cu_list):
    sp = _make_rp_sp(world_size=2, rp_world_size=2, rp_rank=0)
    x = torch.arange(32).reshape(8, 4)
    cu = torch.tensor(cu_list, dtype=torch.int32)
    with pytest.raises(NotImplementedError):
        sp._split_packed(x, cu, dim=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is required for device mismatch test')
@pytest.mark.parametrize('val_dev,cu_dev', [('cuda', 'cpu'), ('cpu', 'cuda')])
@pytest.mark.parametrize('cu_list', [[0, 8], [0, 4, 12]])
def test_split_packed_device_mismatch(val_dev, cu_dev, cu_list):
    sp = _make_rp_sp(world_size=2, rp_world_size=2, rp_rank=1)
    x = torch.randn(1, cu_list[-1], 8, device=val_dev, dtype=torch.bfloat16)
    cu = torch.tensor(cu_list, dtype=torch.int32, device=cu_dev)
    actual = sp._split_packed(x, cu, dim=1)
    expected = _naive_split_packed(x, cu, 2, 1, dim=1)
    assert actual.device == x.device
    assert torch.equal(actual, expected)
