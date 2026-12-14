# Copyright (c) ModelScope Contributors. All rights reserved.
import json
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from types import SimpleNamespace

import swift.dev.model.loader._qwen4_exp as qwen4_exp_mod
from swift.dev.model.loader._qwen4_exp import (_HostEmbeddingProxy, _open_qwen4_exp_ple_shards_from_checkpoint,
                                               _patch_qwen4_attn_cls, _pin_qwen4_exp_ple_ngram_on_host,
                                               _ShardedHostEmbeddingProxy)


def _toy_ple_model(rows: int, dim: int, device: str = 'cpu'):
    model = nn.Module()
    model.model = nn.Module()
    model.model.language_model = nn.Module()
    layer = nn.Module()
    layer.ple = nn.Module()
    layer.ple.ple_embedding = nn.Module()
    layer.ple.ple_embedding.ngram_embedding = nn.Embedding(rows, dim, device=device, dtype=torch.bfloat16)
    model.model.language_model.layers = nn.ModuleList([layer])
    return model, layer


@pytest.mark.parametrize('shard_rows', [(4, 4, 4, 4), (5, 3, 4, 4)])
def test_zero_copy_sharded_ple_mmap_and_state_dict(monkeypatch, tmp_path, shard_rows):
    monkeypatch.delenv('NGRAM_EMBEDDING_CPU_OFFLOAD', raising=False)
    total_rows, dim = sum(shard_rows), 6
    full_table = torch.randn(total_rows, dim, dtype=torch.bfloat16)
    splits = torch.split(full_table, shard_rows, dim=0)
    prefix = 'model.language_model.layers.0.ple.ple_embedding.ngram_embedding'

    save_file({f'{prefix}.shard_0.weight': splits[0], f'{prefix}.shard_1.weight': splits[1]}, str(tmp_path / 's1.st'))
    save_file({f'{prefix}.shard_2.weight': splits[2], f'{prefix}.shard_3.weight': splits[3]}, str(tmp_path / 's2.st'))
    wmap = {f'{prefix}.shard_{i}.weight': ('s1.st' if i < 2 else 's2.st') for i in range(4)}
    (tmp_path / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': wmap}), encoding='utf-8')

    model, layer = _toy_ple_model(total_rows, dim, device='meta')
    assert _pin_qwen4_exp_ple_ngram_on_host(model, model_dir=str(tmp_path), allow_meta=True) is True
    proxy = layer.ple.ple_embedding.ngram_embedding
    assert isinstance(proxy, _HostEmbeddingProxy) and isinstance(proxy, _ShardedHostEmbeddingProxy)
    assert f'{prefix}.weight' in model._swift_host_offloaded_params
    assert not list(proxy.parameters()) and proxy._embedding.weight.shape == (1, dim)
    assert proxy.weight.shape == (total_rows, dim)
    torch.testing.assert_close(proxy.weight, full_table)

    ids = torch.tensor([[0, 3, 4, 8, 12, 15], [15, 11, 5, 1, 0, 9]], dtype=torch.long)
    expected = F.embedding(ids, full_table)
    proxy.to(device='meta', dtype=torch.float64)
    torch.testing.assert_close(proxy(ids), expected)
    if torch.cuda.is_available():
        cuda_ids = torch.randint(0, total_rows, (2, 129), device='cuda')
        torch.testing.assert_close(proxy(cuda_ids), F.embedding(cuda_ids.cpu(), full_table).cuda())

    # Match twinkle HostEmbedding contract: state_dict() stays empty (zero-copy), while .weight
    # materializes the full table for collect_local_state(..., include_buffers=True).
    assert proxy.state_dict() == {}
    restored = _ShardedHostEmbeddingProxy([torch.zeros_like(s) for s in splits])
    with pytest.raises(RuntimeError, match='shape or dtype does not match'):
        restored.load_state_dict({'weight': torch.zeros(3, dim, dtype=torch.bfloat16)}, strict=True)
    with pytest.raises(RuntimeError, match='shape or dtype does not match'):
        restored.load_state_dict({'weight': torch.zeros(total_rows, dim, dtype=torch.float32)}, strict=True)
    restored.load_state_dict({'weight': proxy.weight}, strict=True)
    torch.testing.assert_close(restored(ids), expected)

    bad = tmp_path / 'sub'
    bad.mkdir()
    (bad / 'model.safetensors.index.json').write_text(
        json.dumps({'weight_map': {
            f'{prefix}.weight': '../s1.st'
        }}), encoding='utf-8')
    assert _open_qwen4_exp_ple_shards_from_checkpoint(str(bad), prefix, (total_rows, dim), torch.bfloat16) is None


def test_fast_flash_qsa_within_budget_parity_and_fallbacks(monkeypatch):

    def _apply_rope(q, k, cos, sin):
        return q * cos + k[:, :1] * 0.0, k * cos + sin * 0.0

    class _MockQSAAttn(nn.Module):

        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(_attn_implementation='sdpa')
            self.head_dim, self.num_key_value_groups = 8, 2
            self.scaling, self.attention_dropout, self.is_causal = 8**-0.5, 0.0, True
            self.q_proj = nn.Linear(32, 4 * 8 * 2, bias=False)
            self.k_proj = nn.Linear(32, 2 * 8, bias=False)
            self.v_proj = nn.Linear(32, 2 * 8, bias=False)
            self.o_proj = nn.Linear(4 * 8, 32, bias=False)
            self.q_norm = nn.RMSNorm(8)
            self.k_norm = nn.RMSNorm(8)
            self.indexer_calls = 0
            self.indexer = SimpleNamespace(token_budget=6)

        def forward(self, hidden_states, position_embeddings=None, attention_mask=None, cache=None, **kwargs):
            self.indexer_calls += 1
            b, s, _ = hidden_states.shape
            q, gate = torch.chunk(self.q_proj(hidden_states).view(b, s, -1, 16), 2, dim=-1)
            q = self.q_norm(q.view(b, s, -1, 8)).transpose(1, 2)
            k = self.k_norm(self.k_proj(hidden_states).view(b, s, -1, 8)).transpose(1, 2)
            v = self.v_proj(hidden_states).view(b, s, -1, 8).transpose(1, 2)
            q, k = _apply_rope(q, k, *position_embeddings)
            k_rep = k.repeat_interleave(2, dim=1)
            v_rep = v.repeat_interleave(2, dim=1)
            scores = torch.matmul(q, k_rep.transpose(-1, -2)) * self.scaling
            causal = torch.triu(torch.full((s, s), float('-inf'), device=q.device), diagonal=1)
            probs = torch.softmax((scores + causal).float(), dim=-1).to(q.dtype)
            out = torch.matmul(probs, v_rep).transpose(1, 2).reshape(b, s, -1)
            return self.o_proj(out * torch.sigmoid(gate.reshape(b, s, -1))), probs

    _patch_qwen4_attn_cls(_MockQSAAttn, _apply_rope)
    torch.manual_seed(0)
    attn = _MockQSAAttn().eval()
    x0 = torch.randn(2, 5, 32)
    dy = torch.randn(2, 5, 32)
    pe = (torch.ones(1, 1, 5, 8), torch.zeros(1, 1, 5, 8))
    unpadded_cm = torch.arange(6).unsqueeze(0).expand(2, -1)

    # Fast path must dispatch via ALL_ATTENTION_FUNCTIONS (honoring SP / custom attention wrappers)
    orig_sdpa = ALL_ATTENTION_FUNCTIONS['sdpa']
    sp_calls = []

    def _spy_sdpa(module, query, key, value, attention_mask, **kw):
        sp_calls.append((module, query.shape, attention_mask))
        return orig_sdpa(module, query, key, value, attention_mask, **kw)

    monkeypatch.setitem(ALL_ATTENTION_FUNCTIONS._global_mapping, 'sdpa', _spy_sdpa)
    monkeypatch.setenv('SWIFT_QWEN4_FAST_QSA', '1')
    xf = x0.clone().requires_grad_(True)
    yf, wf = attn(xf, position_embeddings=pe, attention_mask=unpadded_cm)
    (yf * dy).sum().backward()
    assert attn.indexer_calls == 0 and wf is None and len(sp_calls) == 1
    fast_grads = {n: p.grad.clone() for n, p in attn.named_parameters()}

    monkeypatch.setenv('SWIFT_QWEN4_FAST_QSA', '0')
    attn.zero_grad(set_to_none=True)
    xr = x0.clone().requires_grad_(True)
    yr, _ = attn(xr, position_embeddings=pe, attention_mask=unpadded_cm)
    (yr * dy).sum().backward()
    assert attn.indexer_calls == 1
    torch.testing.assert_close(yf, yr, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(xf.grad, xr.grad, rtol=1e-4, atol=1e-5)
    for n, gf in fast_grads.items():
        torch.testing.assert_close(gf, dict(attn.named_parameters())[n].grad, rtol=1e-4, atol=1e-5)

    # Padded, packed-jump, over-budget, cached, and output_attentions calls must fall back to indexer
    monkeypatch.setenv('SWIFT_QWEN4_FAST_QSA', '1')
    for bad_cm, extra, slen in (
        (torch.tensor([[0, 0, 1, 2, 3, 4], [0, 1, 2, 3, 4, 5]]), {}, 5),
        (torch.tensor([[0, 1, 2, 3, 4, 4], [0, 1, 2, 3, 4, 5]]), {}, 5),
        (torch.tensor([[0, 1, 2, 4, 5, 6], [0, 1, 2, 3, 4, 5]]), {}, 5),
        (unpadded_cm, {
            'cu_seq_lens_q': torch.tensor([0, 2, 5])
        }, 5),
        (None, {
            'position_ids': torch.tensor([[0, 1, 2, 0, 1], [0, 1, 2, 3, 4]])
        }, 5),
        (unpadded_cm, {
            'output_attentions': True
        }, 5),
        (torch.arange(9).unsqueeze(0).expand(2, -1), {}, 8),
    ):
        before = attn.indexer_calls
        pe_cur = (torch.ones(1, 1, slen, 8), torch.zeros(1, 1, slen, 8))
        _ = attn(torch.randn(2, slen, 32), position_embeddings=pe_cur, attention_mask=bad_cm, **extra)
        assert attn.indexer_calls == before + 1

    # Sequence-parallel awareness: global sequence length and global SP mask/packing govern fast-path eligibility
    sp_ok = SimpleNamespace(
        seq_world_size=2,
        extra_kwargs={'attention_mask': torch.ones(2, 6, dtype=torch.long)},
        real_position_ids=torch.arange(6).unsqueeze(0).expand(2, -1),
    )
    monkeypatch.setattr(qwen4_exp_mod, '_resolve_sp_context', lambda _m: sp_ok)
    before_sp_calls, before_idx = len(sp_calls), attn.indexer_calls
    pe3 = (torch.ones(1, 1, 3, 8), torch.zeros(1, 1, 3, 8))
    _ = attn(torch.randn(2, 3, 32), position_embeddings=pe3, attention_mask=None)
    assert len(sp_calls) == before_sp_calls + 1 and attn.indexer_calls == before_idx

    # Local len=4 <= budget=6, but global len=4*2=8 > budget=6 -> must fall back to indexer
    pe4 = (torch.ones(1, 1, 4, 8), torch.zeros(1, 1, 4, 8))
    _ = attn(torch.randn(2, 4, 32), position_embeddings=pe4, attention_mask=None)
    assert attn.indexer_calls == before_idx + 1

    # Packed, padded, or unverified global SP batch within budget must also fall back
    for bad_sp in (
            SimpleNamespace(seq_world_size=2, extra_kwargs={}, real_position_ids=None),
            SimpleNamespace(seq_world_size=2, extra_kwargs={'padding_free': True}, real_position_ids=None),
            SimpleNamespace(
                seq_world_size=2,
                extra_kwargs={'attention_mask': torch.tensor([[1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1]])},
                real_position_ids=None,
            ),
            SimpleNamespace(
                seq_world_size=2,
                extra_kwargs={},
                real_position_ids=torch.tensor([[0, 1, 2, 0, 1, 2], [0, 1, 2, 3, 4, 5]]),
            ),
            SimpleNamespace(
                seq_world_size=2,
                extra_kwargs={},
                real_position_ids=torch.tensor([[0, 1, 2, 3, 4, -1], [0, 1, 2, 3, 4, 5]]),
            ),
    ):
        monkeypatch.setattr(qwen4_exp_mod, '_resolve_sp_context', lambda _m, _sp=bad_sp: _sp)
        before = attn.indexer_calls
        _ = attn(torch.randn(2, 3, 32), position_embeddings=pe3, attention_mask=None)
        assert attn.indexer_calls == before + 1
