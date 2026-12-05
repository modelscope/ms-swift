# Copyright (c) ModelScope Contributors. All rights reserved.
"""CPU contract tests and real Ascend NPU parity tests for expanded NPU model patches."""
from __future__ import annotations

import os
import pytest
import subprocess
import sys
import textwrap
import torch
import torch.nn as nn
import torch.nn.functional as F
from types import SimpleNamespace


def _npu_available() -> bool:
    try:
        import torch_npu  # noqa: F401
        return hasattr(torch, 'npu') and torch.npu.is_available()
    except Exception:
        return False


def _eager_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 1) -> torch.Tensor:
    cos, sin = cos.unsqueeze(unsqueeze_dim), sin.unsqueeze(unsqueeze_dim)
    d = cos.shape[-1]
    xr, xp = x[..., :d], x[..., d:]
    rot = torch.cat((-xr[..., d // 2:], xr[..., :d // 2]), dim=-1)
    out = ((xr * cos) + (rot * sin)).to(x.dtype)
    return torch.cat((out, xp), dim=-1) if d < x.shape[-1] else out


def _eager_mlp(mlp: nn.Module, x: torch.Tensor) -> torch.Tensor:
    act = getattr(mlp, 'act_fn', None) or mlp.activation_fn
    if hasattr(mlp, 'gate_up_proj'):
        g, u = mlp.gate_up_proj(x).chunk(2, dim=-1)
    else:
        g, u = mlp.gate_proj(x), mlp.up_proj(x)
    return mlp.down_proj(act(g) * u)


def _eager_rms(x: torch.Tensor,
               weight,
               eps: float,
               zero_centered: bool = False,
               group_size: int | None = None) -> torch.Tensor:
    xf = x.float().reshape(*x.shape[:-1], -1, group_size) if group_size is not None else x.float()
    out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    if group_size is not None:
        out = out.flatten(-2)
    if weight is None:
        return out.type_as(x)
    return (out * ((1.0 + weight.float()) if zero_centered else weight.float())).type_as(x)


def _eager_experts(mod: nn.Module, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    mask = F.one_hot(ids, num_classes=mod.num_experts).permute(2, 1, 0)
    for i in range(mod.num_experts):
        pos, tok = torch.where(mask[i])
        if tok.numel() == 0:
            continue
        g, u = F.linear(x[tok], mod.gate_up_proj[i]).chunk(2, dim=-1)
        h = F.linear(mod.act_fn(g) * u, mod.down_proj[i])
        out.index_add_(0, tok, (h * weights[tok, pos, None]).to(out.dtype))
    return out


def _assert_fwd_bwd_parity(mod: nn.Module, ref_fn, npu_fn, x: torch.Tensor, rtol: float, atol: float) -> None:
    dy = torch.randn_like(x)
    xr = x.clone().requires_grad_(True)
    yr = ref_fn(xr)
    yr.backward(dy)
    ref_pgrads = [p.grad.clone() if p.grad is not None else None for p in mod.parameters()]
    mod.zero_grad()

    xn = x.clone().requires_grad_(True)
    yn = npu_fn(xn)
    yn.backward(dy)
    torch.testing.assert_close(yn, yr, rtol=rtol, atol=atol)
    torch.testing.assert_close(xn.grad, xr.grad, rtol=rtol, atol=atol)
    for p, gref in zip(mod.parameters(), ref_pgrads):
        if gref is not None:
            assert p.grad is not None
            torch.testing.assert_close(p.grad, gref, rtol=rtol, atol=atol)


def test_activation_resolvers_cpu():
    pytest.importorskip('torch_npu')
    from swift.model.npu_patch import model as npu_model

    for name, expected in (('GELUTanh', 1), ('PytorchGELUTanh', 1), ('NewGELUActivation', 1), ('GELUActivation', 0)):
        act = type(name, (), {})()
        assert npu_model._resolve_geglu_approximate(SimpleNamespace(act_fn=act)) == expected
    assert npu_model._resolve_geglu_approximate(SimpleNamespace()) == 1
    assert npu_model._resolve_geglu_approximate(SimpleNamespace(act_fn=nn.GELU(approximate='tanh'))) == 1
    assert npu_model._resolve_geglu_approximate(SimpleNamespace(act_fn=nn.GELU(approximate='none'))) == 0
    assert npu_model._resolve_geglu_approximate(SimpleNamespace(act_fn=nn.ReLU())) is None

    assert npu_model._is_silu_activation(SimpleNamespace()) is True
    assert npu_model._is_silu_activation(SimpleNamespace(act_fn=type('SiLUActivation', (), {})())) is True
    assert npu_model._is_silu_activation(SimpleNamespace(activation_fn=nn.SiLU())) is True
    assert npu_model._is_silu_activation(SimpleNamespace(act_fn=nn.GELU())) is False


@pytest.mark.parametrize('enabled', [False, True])
def test_npu_model_patch_switch_and_registry_cpu(enabled):
    """Verify --enable_npu_model_patch switch, family dispatch, GLM4 RoPE exclusion, and idempotence."""
    pytest.importorskip('torch_npu')
    code = textwrap.dedent('''
        import importlib, sys, types, torch
        import torch_npu  # noqa: F401
        import transformers.utils as tf_utils

        torch.npu.is_available = lambda: False
        torch.cuda.is_available = lambda: False
        enabled = sys.argv[1] == 'true'
        sys.argv = ['swift', 'sft', '--enable_npu_model_patch', str(enabled).lower()]

        q4_name = 'transformers.models.qwen4_moe.modeling_qwen4_moe'
        try:
            q4 = importlib.import_module(q4_name)
        except ImportError:
            q4 = types.ModuleType(q4_name)
            for c in ('Qwen4MoeTextRMSNorm', 'Qwen4MoeTextRMSNormGated', 'Qwen4MoeTextMLP', 'Qwen4MoeTextExperts'):
                setattr(q4, c, type(c, (torch.nn.Module, ), {'forward': lambda self, x, *a, **k: x}))
            q4.apply_rotary_pos_emb = lambda q, k=None, cos=None, sin=None, unsqueeze_dim=1: q
            sys.modules[q4_name] = q4

        import transformers.models.gemma.modeling_gemma as m_gemma
        import transformers.models.gemma4.modeling_gemma4 as m_gemma4
        import transformers.models.glm4.modeling_glm4 as m_glm4
        import transformers.models.llama.modeling_llama as m_llama
        import transformers.models.phi3.modeling_phi3 as m_phi3

        orig_glm4_rope, orig_gemma_mlp = m_glm4.apply_rotary_pos_emb, m_gemma.GemmaMLP.forward
        orig_gemma4_norm, orig_q4_exp = m_gemma4.Gemma4RMSNorm.forward, q4.Qwen4MoeTextExperts.forward

        import swift.model.npu_patch as entry
        assert not entry._APPLIED
        tf_utils.is_torch_npu_available = lambda *a, **k: True
        import swift.model.npu_patcher  # noqa: F401
        assert entry._APPLIED
        assert m_glm4.apply_rotary_pos_emb is orig_glm4_rope

        if not enabled:
            assert m_gemma.GemmaMLP.forward is orig_gemma_mlp
            assert m_gemma4.Gemma4RMSNorm.forward is orig_gemma4_norm
            assert q4.Qwen4MoeTextExperts.forward is orig_q4_exp
        else:
            from swift.model.npu_patch import model as nm
            assert m_gemma.GemmaRMSNorm.forward is nm.npu_zero_centered_rms_norm_forward
            assert m_gemma.GemmaMLP.forward is nm.npu_geglu_forward
            assert m_gemma4.Gemma4RMSNorm.forward is nm.npu_rms_norm_forward
            assert m_gemma4.Gemma4TextMLP.forward is nm.npu_geglu_forward
            assert m_gemma4.apply_rotary_pos_emb is nm.npu_apply_rotary_pos_emb_single
            assert m_llama.LlamaRMSNorm.forward is nm.npu_rms_norm_forward
            assert m_llama.LlamaMLP.forward is nm.npu_swiglu_forward
            assert m_llama.apply_rotary_pos_emb is nm.npu_apply_rotary_pos_emb
            assert m_phi3.Phi3MLP.forward is nm.npu_swiglu_forward
            assert m_glm4.Glm4RMSNorm.forward is nm.npu_rms_norm_forward
            assert m_glm4.Glm4MLP.forward is nm.npu_swiglu_forward
            assert q4.Qwen4MoeTextRMSNorm.forward is nm.npu_zero_centered_rms_norm_forward
            assert q4.Qwen4MoeTextRMSNormGated.forward is nm.npu_gated_rms_norm_forward
            assert q4.Qwen4MoeTextMLP.forward is nm.npu_swiglu_forward
            assert q4.apply_rotary_pos_emb is nm.npu_apply_rotary_pos_emb
            wrapped = q4.Qwen4MoeTextExperts.forward
            assert wrapped.__wrapped__ is orig_q4_exp
            nm.apply_patch()
            assert q4.Qwen4MoeTextExperts.forward is wrapped
            cpu_x = torch.randn(2, 4)
            assert wrapped(type('E', (), {'_is_expert_parallel': True})(), cpu_x) is cpu_x
    ''')
    env = {**os.environ, 'TORCH_DEVICE_BACKEND_AUTOLOAD': '0'}
    res = subprocess.run([sys.executable, '-c', code, str(enabled).lower()],
                         env=env,
                         stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT,
                         text=True,
                         timeout=60)
    assert res.returncode == 0, res.stdout


def test_cpu_fallbacks_and_expert_weight_layout():
    """Verify CPU fallbacks and explicit is_transposed layout handling for square expert weights."""
    pytest.importorskip('torch_npu')
    from swift.model.npu_patch import model as nm

    torch.manual_seed(0)
    x = torch.randn(2, 4, 32)
    w = torch.randn(32) * 0.1
    torch.testing.assert_close(
        nm.npu_rms_norm_forward(SimpleNamespace(weight=w, variance_epsilon=1e-6), x),
        _eager_rms(x, w, 1e-6),
        rtol=1e-5,
        atol=1e-6)
    torch.testing.assert_close(
        nm.npu_rms_norm_forward(SimpleNamespace(with_scale=False, eps=1e-6), x),
        _eager_rms(x, None, 1e-6),
        rtol=1e-5,
        atol=1e-6)
    torch.testing.assert_close(
        nm.npu_zero_centered_rms_norm_forward(SimpleNamespace(weight=w, eps=1e-6, group_size=8), x),
        _eager_rms(x, w, 1e-6, zero_centered=True, group_size=8),
        rtol=1e-5,
        atol=1e-6)

    gate = torch.randn_like(x)
    gated = SimpleNamespace(weight=w, variance_epsilon=1e-6, activation='sigmoid')
    torch.testing.assert_close(
        nm.npu_gated_rms_norm_forward(gated, x, gate),
        _eager_rms(x, w, 1e-6) * torch.sigmoid(gate),
        rtol=1e-5,
        atol=1e-6)

    m_fused = SimpleNamespace(
        gate_up_proj=nn.Linear(32, 64, bias=False), down_proj=nn.Linear(32, 32, bias=False), act_fn=nn.SiLU())
    torch.testing.assert_close(nm.npu_swiglu_forward(m_fused, x), _eager_mlp(m_fused, x))
    m_geglu = SimpleNamespace(
        gate_proj=nn.Linear(32, 64, bias=False),
        up_proj=nn.Linear(32, 64, bias=False),
        down_proj=nn.Linear(64, 32, bias=False),
        act_fn=nn.GELU(approximate='tanh'))
    torch.testing.assert_close(nm.npu_geglu_forward(m_geglu, x), _eager_mlp(m_geglu, x))

    q, cos, sin = torch.randn(2, 4, 8, 32), torch.randn(2, 8, 16), torch.randn(2, 8, 16)
    torch.testing.assert_close(nm.npu_apply_rotary_pos_emb(q, cos=cos, sin=sin), _eager_rope(q, cos, sin))
    torch.testing.assert_close(
        nm.npu_apply_rotary_pos_emb_single(q.transpose(1, 2), cos, sin, unsqueeze_dim=2),
        _eager_rope(q.transpose(1, 2), cos, sin, unsqueeze_dim=2))

    gu, dn = torch.randn(4, 32, 32), torch.randn(4, 32, 32)
    gu_w, dn_w = nm._normalize_packed_expert_weights(
        SimpleNamespace(gate_up_proj=gu, down_proj=dn, is_transposed=False), torch.float32, 32)
    torch.testing.assert_close(gu_w, gu.transpose(1, 2))
    torch.testing.assert_close(dn_w, dn.transpose(1, 2))
    gu_t, dn_t = nm._normalize_packed_expert_weights(
        SimpleNamespace(gate_up_proj=gu, down_proj=dn, is_transposed=True), torch.float32, 32)
    torch.testing.assert_close(gu_t, gu)
    torch.testing.assert_close(dn_t, dn)


@pytest.mark.skipif(not _npu_available(), reason='Ascend NPU is not available')
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_npu_geglu_and_rmsnorm_parity(dtype):
    """Forward + backward parity for GeGLU (Gemma 1-4, erf, fallback) and RMSNorm variants."""
    from transformers import Gemma2Config, Gemma3TextConfig, Gemma4TextConfig, GemmaConfig
    from transformers.models.gemma2.modeling_gemma2 import Gemma2MLP
    from transformers.models.gemma3.modeling_gemma3 import Gemma3MLP
    from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm, Gemma4TextMLP
    from transformers.models.gemma.modeling_gemma import GemmaMLP, GemmaRMSNorm
    from transformers.models.llama.modeling_llama import LlamaRMSNorm
    from transformers.models.olmo2.modeling_olmo2 import Olmo2RMSNorm

    from swift.model.npu_patch import model as nm

    rtol, atol = (1e-4, 1e-4) if dtype == torch.float32 else (3e-2, 3e-2)
    g4_cfg = Gemma4TextConfig(
        hidden_size=64, intermediate_size=128, num_hidden_layers=1, layer_types=['full_attention'])
    for mlp in (GemmaMLP(GemmaConfig(hidden_size=64, intermediate_size=128)),
                Gemma2MLP(Gemma2Config(hidden_size=64, intermediate_size=128)),
                Gemma3MLP(Gemma3TextConfig(hidden_size=64, intermediate_size=128)), Gemma4TextMLP(g4_cfg, layer_idx=0)):
        assert nm._resolve_geglu_approximate(mlp) == 1
        torch.manual_seed(0)
        mlp = mlp.to(device='npu', dtype=dtype)
        x = torch.randn(2, 8, 64, device='npu', dtype=dtype)
        _assert_fwd_bwd_parity(
            mlp, lambda t, m=mlp: _eager_mlp(m, t), lambda t, m=mlp: nm.npu_geglu_forward(m, t), x, rtol, atol)

    if dtype == torch.float32:

        class _Mlp(nn.Module):

            def __init__(self, act):
                super().__init__()
                self.gate_proj, self.up_proj = nn.Linear(32, 64, bias=False), nn.Linear(32, 64, bias=False)
                self.down_proj, self.act_fn = nn.Linear(64, 32, bias=False), act

        torch.manual_seed(1)
        m_erf, x_cpu = _Mlp(nn.GELU(approximate='none')), torch.randn(2, 32)
        ref_erf = m_erf.down_proj(F.gelu(m_erf.gate_proj(x_cpu), approximate='none') * m_erf.up_proj(x_cpu))
        x_npu = x_cpu.to('npu').requires_grad_(True)
        out_erf = nm.npu_geglu_forward(m_erf.to('npu'), x_npu)
        torch.testing.assert_close(out_erf.cpu(), ref_erf, rtol=1e-4, atol=1e-5)
        out_erf.sum().backward()
        assert x_npu.grad is not None and torch.isfinite(x_npu.grad).all()
        m_relu = _Mlp(nn.ReLU()).to('npu')
        xr = torch.randn(2, 32, device='npu')
        torch.testing.assert_close(nm.npu_geglu_forward(m_relu, xr), _eager_mlp(m_relu, xr), rtol=1e-5, atol=1e-6)

    # RMSNorm: Gemma (+1), Gemma4 (offset=0 + unscaled), Llama, Olmo2, Qwen4 grouped, and Gated (sigmoid)
    grouped = nn.Module()
    grouped.eps, grouped.group_size = 1e-6, 64
    grouped.weight = nn.Parameter(torch.randn(256) * 0.1)
    norm_cases = [
        (GemmaRMSNorm(64), nm.npu_zero_centered_rms_norm_forward, True, None, (2, 8, 64)),
        (Gemma4RMSNorm(64, with_scale=True), nm.npu_rms_norm_forward, False, None, (2, 8, 4, 64)),
        (Gemma4RMSNorm(64, with_scale=False), nm.npu_rms_norm_forward, False, None, (2, 8, 4, 64)),
        (LlamaRMSNorm(64), nm.npu_rms_norm_forward, False, None, (2, 8, 64)),
        (Olmo2RMSNorm(64), nm.npu_rms_norm_forward, False, None, (2, 8, 64)),
        (grouped, nm.npu_zero_centered_rms_norm_forward, True, 64, (2, 8, 256)),
    ]
    for mod, fn, zero_c, gsize, shape in norm_cases:
        torch.manual_seed(0)
        if getattr(mod, 'weight', None) is not None:
            with torch.no_grad():
                mod.weight.normal_(0, 0.2)
        mod = mod.to(device='npu', dtype=dtype)
        eps = getattr(mod, 'eps', getattr(mod, 'variance_epsilon', 1e-6))
        x = torch.randn(*shape, device='npu', dtype=dtype)
        _assert_fwd_bwd_parity(
            mod,
            lambda t, m=mod, e=eps, z=zero_c, g=gsize: _eager_rms(t, getattr(m, 'weight', None), e, z, g),
            lambda t, m=mod, f=fn: f(m, t),
            x,
            rtol,
            atol)

    if dtype == torch.bfloat16:
        for mod, fn, zero_c in ((LlamaRMSNorm(64), nm.npu_rms_norm_forward, False),
                                (GemmaRMSNorm(64), nm.npu_zero_centered_rms_norm_forward, True)):
            mod = mod.to(device='npu', dtype=torch.float32)
            with torch.no_grad():
                mod.weight.normal_(0, 0.2)
            eps = getattr(mod, 'eps', getattr(mod, 'variance_epsilon', 1e-6))
            x = torch.randn(2, 8, 64, device='npu', dtype=torch.bfloat16)
            _assert_fwd_bwd_parity(
                mod,
                lambda t, m=mod, e=eps, z=zero_c: _eager_rms(t, m.weight, e, z),
                lambda t, m=mod, f=fn: f(m, t),
                x,
                rtol,
                atol)
            assert mod.weight.grad.dtype == torch.float32

    gated = nn.Module()
    gated.variance_epsilon, gated.activation = 1e-6, 'sigmoid'
    gated.weight = nn.Parameter(torch.ones(64, device='npu', dtype=dtype))
    xh, gate = torch.randn(2, 8, 64, device='npu', dtype=dtype), torch.randn(2, 8, 64, device='npu', dtype=dtype)
    dh = torch.randn_like(xh)
    xhr, gr = xh.clone().requires_grad_(True), gate.clone().requires_grad_(True)
    yhr = (_eager_rms(xhr, gated.weight, 1e-6) * torch.sigmoid(gr.float())).to(dtype)
    yhr.backward(dh)
    ref_gw = gated.weight.grad.clone()
    gated.zero_grad()
    xhn, gn = xh.clone().requires_grad_(True), gate.clone().requires_grad_(True)
    yhn = nm.npu_gated_rms_norm_forward(gated, xhn, gn)
    yhn.backward(dh)
    torch.testing.assert_close(yhn, yhr, rtol=rtol, atol=atol)
    torch.testing.assert_close(xhn.grad, xhr.grad, rtol=rtol, atol=atol)
    torch.testing.assert_close(gn.grad, gr.grad, rtol=rtol, atol=atol)
    torch.testing.assert_close(gated.weight.grad, ref_gw, rtol=rtol, atol=atol)


@pytest.mark.skipif(not _npu_available(), reason='Ascend NPU is not available')
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_npu_swiglu_rotary_and_moe_parity(dtype):
    """Forward + backward parity for SwiGLU (6 families), RoPE (full/partial/k=None/broadcast/Gemma4), and MoE."""
    import transformers.models.gemma4.modeling_gemma4 as mg4
    from transformers import (Gemma4TextConfig, Glm4Config, GraniteConfig, LlamaConfig, MistralConfig, MixtralConfig,
                              Olmo2Config, Phi3Config)
    from transformers.models.glm4.modeling_glm4 import Glm4MLP
    from transformers.models.granite.modeling_granite import GraniteMLP
    from transformers.models.llama.modeling_llama import LlamaMLP
    from transformers.models.mistral.modeling_mistral import MistralMLP
    from transformers.models.mixtral.modeling_mixtral import MixtralExperts
    from transformers.models.olmo2.modeling_olmo2 import Olmo2MLP
    from transformers.models.phi3.modeling_phi3 import Phi3MLP

    from swift.model.npu_patch import model as nm

    rtol, atol = (1e-4, 1e-4) if dtype == torch.float32 else (3e-2, 3e-2)
    for mlp in (LlamaMLP(LlamaConfig(hidden_size=64, intermediate_size=128)),
                MistralMLP(MistralConfig(hidden_size=64, intermediate_size=128)),
                Olmo2MLP(Olmo2Config(hidden_size=64, intermediate_size=128)),
                GraniteMLP(GraniteConfig(hidden_size=64, intermediate_size=128)),
                Phi3MLP(Phi3Config(hidden_size=64,
                                   intermediate_size=128)), Glm4MLP(Glm4Config(hidden_size=64, intermediate_size=128))):
        torch.manual_seed(0)
        mlp = mlp.to(device='npu', dtype=dtype)
        x = torch.randn(2, 8, 64, device='npu', dtype=dtype)
        _assert_fwd_bwd_parity(
            mlp, lambda t, m=mlp: _eager_mlp(m, t), lambda t, m=mlp: nm.npu_swiglu_forward(m, t), x, rtol, atol)

    # RoPE: full (with FP32 cos/sin), partial, batch=1 broadcast unaligned D=16/48, k=None, Gemma4 single & 2D
    torch.manual_seed(0)
    for b_cos, d_head, d_rot in ((2, 64, 64), (2, 64, 32), (1, 16, 16), (1, 96, 48)):
        q = torch.randn(2, 8, 4, d_head, device='npu', dtype=dtype).transpose(1, 2)
        k = torch.randn(2, 8, 2, d_head, device='npu', dtype=dtype).transpose(1, 2)
        cos = torch.randn(b_cos, 8, d_rot, device='npu', dtype=torch.float32)
        sin = torch.randn(b_cos, 8, d_rot, device='npu', dtype=torch.float32)
        dq, dk = torch.randn_like(q), torch.randn_like(k)
        qr, kr = q.clone().requires_grad_(True), k.clone().requires_grad_(True)
        qor, kor = _eager_rope(qr, cos, sin), _eager_rope(kr, cos, sin)
        ((qor * dq).sum() + (kor * dk).sum()).backward()
        qn, kn = q.clone().requires_grad_(True), k.clone().requires_grad_(True)
        qon, kon = nm.npu_apply_rotary_pos_emb(qn, kn, cos, sin)
        ((qon * dq).sum() + (kon * dk).sum()).backward()
        torch.testing.assert_close(qon, qor, rtol=rtol, atol=atol)
        torch.testing.assert_close(kon, kor, rtol=rtol, atol=atol)
        torch.testing.assert_close(qn.grad, qr.grad, rtol=rtol, atol=atol)
        torch.testing.assert_close(kn.grad, kr.grad, rtol=rtol, atol=atol)

    qs = torch.randn(2, 8, 4, 64, device='npu', dtype=dtype)
    cos_s, sin_s = torch.randn(2, 8, 64, device='npu', dtype=dtype), torch.randn(2, 8, 64, device='npu', dtype=dtype)
    dqs = torch.randn_like(qs)
    for fn, c_in, s_in in (
        (lambda t: nm.npu_apply_rotary_pos_emb(
            t, cos=cos_s[..., :32].contiguous(), sin=sin_s[..., :32].contiguous(), unsqueeze_dim=2), cos_s[..., :32],
         sin_s[..., :32]),
        (lambda t: nm.npu_apply_rotary_pos_emb_single(t, cos_s, sin_s, unsqueeze_dim=2), cos_s, sin_s),
    ):
        qsr, qsn = qs.clone().requires_grad_(True), qs.clone().requires_grad_(True)
        qsor, qson = _eager_rope(qsr, c_in, s_in, unsqueeze_dim=2), fn(qsn)
        (qsor * dqs).sum().backward()
        (qson * dqs).sum().backward()
        torch.testing.assert_close(qson, qsor, rtol=rtol, atol=atol)
        torch.testing.assert_close(qsn.grad, qsr.grad, rtol=rtol, atol=atol)
    multi_rope = getattr(mg4, 'apply_multidimensional_rotary_pos_emb', None)
    if multi_rope is not None:
        vis_out = multi_rope(qs, cos_s, sin_s, torch.zeros(2, 8, 2, device='npu', dtype=torch.long), unsqueeze_dim=2)
        assert vis_out.shape == qs.shape and torch.isfinite(vis_out).all()

    # Packed MoE experts: Mixtral (SwiGLU), Gemma4 (GeGLU), and Qwen4Exp (square H==2I and H==I)
    experts = [
        MixtralExperts(
            MixtralConfig(
                hidden_size=64, intermediate_size=128, num_local_experts=4, num_experts_per_tok=2,
                num_hidden_layers=1)),
        mg4.Gemma4TextExperts(
            Gemma4TextConfig(
                hidden_size=64,
                intermediate_size=128,
                moe_intermediate_size=64,
                num_experts=4,
                top_k_experts=2,
                enable_moe_block=True,
                num_hidden_layers=1,
                layer_types=['full_attention'])),
    ]
    try:
        from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
        from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextExperts
        for inter in (32, 64):
            experts.append(
                Qwen4ExpTextExperts(
                    Qwen4ExpTextConfig(
                        hidden_size=64,
                        moe_intermediate_size=inter,
                        num_experts=4,
                        num_experts_per_tok=2,
                        num_hidden_layers=1)))
    except ImportError:
        pass

    for mod in experts:
        torch.manual_seed(0)
        mod = mod.to(device='npu', dtype=dtype)
        with torch.no_grad():
            mod.gate_up_proj.normal_(0, 0.05)
            mod.down_proj.normal_(0, 0.05)
        x = torch.randn(5, 64, device='npu', dtype=dtype)
        ids = torch.tensor([[1, 0], [2, 0], [0, 1], [0, 2], [1, 0]], device='npu')  # expert 3 empty
        ws = torch.softmax(torch.randn(5, 2, device='npu', dtype=dtype), dim=-1)
        dy = torch.randn_like(x)
        xr, wr = x.clone().requires_grad_(True), ws.clone().requires_grad_(True)
        yr = _eager_experts(mod, xr, ids, wr)
        yr.backward(dy)
        ref = [xr.grad.clone(), wr.grad.clone(), mod.gate_up_proj.grad.clone(), mod.down_proj.grad.clone()]
        mod.zero_grad()
        xn, wn = x.clone().requires_grad_(True), ws.clone().requires_grad_(True)
        yn = nm.npu_packed_moe_experts_forward(mod, xn, ids, wn)
        yn.backward(dy)
        torch.testing.assert_close(yn, yr, rtol=rtol, atol=atol)
        torch.testing.assert_close(xn.grad, ref[0], rtol=rtol, atol=atol)
        torch.testing.assert_close(wn.grad, ref[1], rtol=rtol, atol=atol)
        torch.testing.assert_close(mod.gate_up_proj.grad, ref[2], rtol=rtol, atol=atol)
        torch.testing.assert_close(mod.down_proj.grad, ref[3], rtol=rtol, atol=atol)
        assert mod.gate_up_proj.grad[3].abs().max().item() == 0.0
        assert mod.down_proj.grad[3].abs().max().item() == 0.0


@pytest.mark.skipif(not _npu_available(), reason='Ascend NPU is not available')
def test_npu_end_to_end_tiny_models_unpatched_vs_patched_bf16(tmp_path):
    """Compare native unpatched (--enable_npu_model_patch false) vs patched tiny Llama & Gemma4 models on NPU."""
    runner = textwrap.dedent('''
        import sys, torch
        import torch_npu  # noqa: F401
        from transformers import Gemma4ForCausalLM, Gemma4TextConfig, LlamaConfig, LlamaForCausalLM

        enabled, out_path = sys.argv[1], sys.argv[2]
        sys.argv = ['swift', 'sft', '--enable_npu_model_patch', enabled]
        import swift.model  # noqa: F401

        results = {}
        for name, make_model in [
            ('llama', lambda: LlamaForCausalLM(LlamaConfig(
                vocab_size=64, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=32))),
            ('gemma4', lambda: Gemma4ForCausalLM(Gemma4TextConfig(
                vocab_size=64, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                num_attention_heads=4, num_key_value_heads=2, head_dim=64, global_head_dim=64,
                max_position_embeddings=32, layer_types=['sliding_attention', 'full_attention'],
                sliding_window=8))),
        ]:
            torch.manual_seed(7)
            m = make_model().to(device='npu:0', dtype=torch.bfloat16)
            ids = torch.randint(0, 64, (2, 12), device='npu:0')
            out = m(input_ids=ids, labels=ids)
            out.loss.backward()
            torch.npu.synchronize()
            results[name] = {
                'loss': out.loss.detach().float().cpu(),
                'logits': out.logits.detach().float().cpu(),
                'grad_norm': torch.stack([p.grad.detach().float().norm() for p in m.parameters()
                                          if p.grad is not None]).cpu(),
            }
        torch.save(results, out_path)
    ''')
    ref_path, npu_path = tmp_path / 'ref.pt', tmp_path / 'npu.pt'
    for flag, path in (('false', ref_path), ('true', npu_path)):
        res = subprocess.run([sys.executable, '-c', runner, flag, str(path)],
                             stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT,
                             text=True,
                             timeout=180)
        assert res.returncode == 0, res.stdout
    ref, npu = torch.load(ref_path, weights_only=True), torch.load(npu_path, weights_only=True)
    for name in ('llama', 'gemma4'):
        torch.testing.assert_close(npu[name]['loss'], ref[name]['loss'], rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(npu[name]['logits'], ref[name]['logits'], rtol=5e-2, atol=5e-2)
        torch.testing.assert_close(npu[name]['grad_norm'], ref[name]['grad_norm'], rtol=5e-2, atol=5e-2)
