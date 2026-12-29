import pytest
import torch
from types import SimpleNamespace

from swift.sequence_parallel.sequence_parallel import SequenceParallel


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
