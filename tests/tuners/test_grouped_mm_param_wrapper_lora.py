# Copyright (c) ModelScope Contributors. All rights reserved.
import copy
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import unittest
from torch.utils.checkpoint import checkpoint
from types import SimpleNamespace
from unittest.mock import patch

try:
    import peft as peft_mod
    from peft.tuners.lora.layer import ParamWrapper
    from transformers.integrations import moe as transformers_moe
    _HAS_GROUPED_MM_DEPS = all(
        hasattr(transformers_moe, attr)
        for attr in ('ALL_EXPERTS_FUNCTIONS', 'use_experts_implementation', 'grouped_mm_experts_forward'))
except ImportError:
    peft_mod = None
    ParamWrapper = None
    transformers_moe = None
    _HAS_GROUPED_MM_DEPS = False


def _build_experts_cls(is_transposed: bool = False, has_gate: bool = True):
    use_experts_implementation = transformers_moe.use_experts_implementation

    @use_experts_implementation(is_transposed=is_transposed, has_gate=has_gate)
    class _ToyExperts(nn.Module):

        def __init__(self, config):
            super().__init__()
            self.num_experts = config.num_experts
            self.hidden_dim = config.hidden_size
            self.intermediate_dim = config.moe_intermediate_size
            up_out = (2 * self.intermediate_dim) if has_gate else self.intermediate_dim
            if is_transposed:
                up_shape = (self.num_experts, self.hidden_dim, up_out)
                down_shape = (self.num_experts, self.intermediate_dim, self.hidden_dim)
            else:
                up_shape = (self.num_experts, up_out, self.hidden_dim)
                down_shape = (self.num_experts, self.hidden_dim, self.intermediate_dim)

            if has_gate:
                self.gate_up_proj = nn.Parameter(torch.empty(*up_shape))
            else:
                self.up_proj = nn.Parameter(torch.empty(*up_shape))
            self.down_proj = nn.Parameter(torch.empty(*down_shape))
            self.act_fn = nn.SiLU()

        def forward(self, hidden_states, top_k_index, top_k_weights):
            out = torch.zeros_like(hidden_states)
            for tok_i in range(hidden_states.size(0)):
                for k_i in range(top_k_index.size(1)):
                    e = int(top_k_index[tok_i, k_i].item())
                    x_i = hidden_states[tok_i:tok_i + 1]
                    up_p = self.gate_up_proj[e] if has_gate else self.up_proj[e]
                    dn_p = self.down_proj[e]
                    u = (x_i @ up_p) if is_transposed else F.linear(x_i, up_p)
                    if has_gate:
                        g, v = u.chunk(2, dim=-1)
                        h = self.act_fn(g) * v
                    else:
                        h = self.act_fn(u)
                    d = (h @ dn_p) if is_transposed else F.linear(h, dn_p)
                    out[tok_i:tok_i + 1] += d * top_k_weights[tok_i, k_i]
            return out

    return _ToyExperts


class _ToyMoEBlock(nn.Module):

    def __init__(self,
                 num_experts=4,
                 hidden_dim=16,
                 intermediate_dim=8,
                 impl='grouped_mm',
                 is_transposed=False,
                 has_gate=True):
        super().__init__()
        cfg = SimpleNamespace(
            num_experts=num_experts,
            hidden_size=hidden_dim,
            moe_intermediate_size=intermediate_dim,
            _experts_implementation=impl,
        )
        cls = _build_experts_cls(is_transposed=is_transposed, has_gate=has_gate)
        self.experts = cls(cfg)

    def forward(self, x, top_k_index, top_k_weights):
        return self.experts(x, top_k_index, top_k_weights)


def _make_peft_moe(
    num_experts=4,
    hidden_dim=16,
    intermediate_dim=8,
    rank=4,
    impl='grouped_mm',
    is_transposed=False,
    has_gate=True,
    target_which='both',
    dtype=torch.float32,
    lora_fp32=False,
    device='cpu',
):
    from swift.tuners.grouped_mm_lora import patch_grouped_mm_param_wrapper
    assert patch_grouped_mm_param_wrapper()

    torch.manual_seed(123)
    base = _ToyMoEBlock(
        num_experts=num_experts,
        hidden_dim=hidden_dim,
        intermediate_dim=intermediate_dim,
        impl=impl,
        is_transposed=is_transposed,
        has_gate=has_gate,
    ).to(
        device=device, dtype=dtype)
    with torch.no_grad():
        for p in base.parameters():
            p.normal_(0.0, 0.08)

    up_name = 'experts.gate_up_proj' if has_gate else 'experts.up_proj'
    if target_which == 'both':
        t_params = [up_name, 'experts.down_proj']
    elif target_which == 'up':
        t_params = [up_name]
    else:
        t_params = ['experts.down_proj']

    model = peft_mod.get_peft_model(
        base,
        peft_mod.LoraConfig(
            r=rank,
            lora_alpha=rank * 2,
            lora_dropout=0.0,
            target_modules=[],
            target_parameters=t_params,
        ),
    )
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                if lora_fp32:
                    p.data = p.data.to(dtype=torch.float32)
                p.normal_(0.0, 0.05)
    return model


def _run_dense_reference(peft_model, x, top_k_index, top_k_weights):
    wrappers = [m for m in peft_model.modules() if isinstance(m, ParamWrapper)]
    base_experts = wrappers[-1].get_base_layer()
    orig_grouped_fn = transformers_moe.grouped_mm_experts_forward

    deltas = {}
    for w in wrappers:
        if w.disable_adapters or w.merged:
            continue
        d_total = None
        for a in w.active_adapters:
            if a in w.lora_A:
                dw = w.get_delta_weight(a).to(w.get_param().dtype)
                d_total = dw if d_total is None else (d_total + dw)
        if d_total is not None:
            deltas[w.parameter_name] = d_total

    proxy = SimpleNamespace(
        num_experts=base_experts.num_experts,
        hidden_dim=base_experts.hidden_dim,
        intermediate_dim=base_experts.intermediate_dim,
        has_gate=base_experts.has_gate,
        has_bias=base_experts.has_bias,
        is_transposed=base_experts.is_transposed,
        has_post_expert_norm=getattr(base_experts, 'has_post_expert_norm', False),
        _is_expert_parallel=getattr(base_experts, '_is_expert_parallel', False),
        act_fn=base_experts.act_fn,
        _apply_gate=base_experts._apply_gate,
    )
    if hasattr(base_experts, '_apply_post_expert_norm'):
        proxy._apply_post_expert_norm = base_experts._apply_post_expert_norm
    if base_experts.has_gate:
        proxy.gate_up_proj = base_experts.gate_up_proj.detach() + deltas.get('gate_up_proj', 0)
    else:
        proxy.up_proj = base_experts.up_proj.detach() + deltas.get('up_proj', 0)
    proxy.down_proj = base_experts.down_proj.detach() + deltas.get('down_proj', 0)
    return orig_grouped_fn(proxy, x, top_k_index, top_k_weights)


@unittest.skipUnless(_HAS_GROUPED_MM_DEPS, 'Requires transformers>=5.0 grouped_mm MoE and peft>=0.17.0')
class TestGroupedMmParamWrapperLora(unittest.TestCase):

    def test_cpu_parity_and_zero_weight_materialization(self):
        for is_transposed in (False, True):
            for has_gate in (True, False):
                for target_which in ('both', 'up', 'down'):
                    for rank, hidden_dim, inter_dim in ((8, 16, 8), (3, 16, 8), (1, 32, 16)):
                        with self.subTest(
                                is_transposed=is_transposed,
                                has_gate=has_gate,
                                target_which=target_which,
                                rank=rank,
                                dims=(hidden_dim, inter_dim)):
                            cand = _make_peft_moe(
                                num_experts=4,
                                hidden_dim=hidden_dim,
                                intermediate_dim=inter_dim,
                                rank=rank,
                                is_transposed=is_transposed,
                                has_gate=has_gate,
                                target_which=target_which,
                                dtype=torch.float32,
                                device='cpu',
                            )
                            ref = copy.deepcopy(cand)

                            ids = torch.tensor([[1, 0], [2, 0], [0, 1], [0, 2], [2, 1]], dtype=torch.long)
                            x0 = torch.randn(5, hidden_dim, dtype=torch.float32)
                            w0 = torch.softmax(torch.randn(5, 2, dtype=torch.float32), dim=-1)
                            grad_out = torch.randn(5, hidden_dim, dtype=torch.float32)

                            x_c = x0.clone().requires_grad_(True)
                            w_c = w0.clone().requires_grad_(True)
                            with patch.object(
                                    nn.utils.parametrize,
                                    'register_parametrization',
                                    wraps=nn.utils.parametrize.register_parametrization) as spy_reg, patch.object(
                                        ParamWrapper,
                                        'get_delta_weight',
                                        autospec=True,
                                        side_effect=ParamWrapper.get_delta_weight) as spy_dw:
                                y_c = cand(x_c, ids, w_c)
                                (y_c * grad_out).sum().backward()
                                self.assertEqual(spy_reg.call_count, 0)
                                self.assertEqual(spy_dw.call_count, 0)

                            base_experts = next(m for m in cand.modules()
                                                if hasattr(m, 'down_proj') and not isinstance(m, ParamWrapper))
                            self.assertFalse(hasattr(base_experts, 'parametrizations'))

                            x_r = x0.clone().requires_grad_(True)
                            w_r = w0.clone().requires_grad_(True)
                            y_r = _run_dense_reference(ref, x_r, ids, w_r)
                            (y_r * grad_out).sum().backward()

                            torch.testing.assert_close(y_c, y_r, rtol=1e-4, atol=1e-5)
                            torch.testing.assert_close(x_c.grad, x_r.grad, rtol=1e-4, atol=1e-5)
                            torch.testing.assert_close(w_c.grad, w_r.grad, rtol=1e-4, atol=1e-5)
                            for (n1, p1), (n2, p2) in zip(cand.named_parameters(), ref.named_parameters()):
                                self.assertEqual(n1, n2)
                                if p1.requires_grad:
                                    self.assertIsNotNone(p1.grad)
                                    self.assertIsNotNone(p2.grad)
                                    torch.testing.assert_close(p1.grad, p2.grad, rtol=1e-4, atol=1e-5)

    def test_lifecycle_disable_merge_multi_adapter_checkpointing_and_fallback(self):
        model = _make_peft_moe(num_experts=4, hidden_dim=16, intermediate_dim=8, rank=4, dtype=torch.float32)
        ids = torch.tensor([[0, 2], [1, 3], [2, 0], [3, 1]], dtype=torch.long)
        x = torch.randn(4, 16)
        w = torch.softmax(torch.randn(4, 2), dim=-1)

        base_experts = next(m for m in model.modules() if hasattr(m, 'down_proj') and not isinstance(m, ParamWrapper))
        with torch.no_grad():
            y_base = transformers_moe.grouped_mm_experts_forward(base_experts, x, ids, w)
            y_active = model(x, ids, w)
            self.assertFalse(torch.allclose(y_active, y_base))

            with model.disable_adapter():
                y_disabled = model(x, ids, w)
            torch.testing.assert_close(y_disabled, y_base, rtol=0.0, atol=0.0)

            model.merge_adapter()
            y_merged = model(x, ids, w)
            torch.testing.assert_close(y_merged, y_active, rtol=1e-4, atol=1e-5)
            model.unmerge_adapter()
            y_unmerged = model(x, ids, w)
            torch.testing.assert_close(y_unmerged, y_active, rtol=1e-5, atol=1e-6)

            model.add_adapter(
                'second',
                peft_mod.LoraConfig(
                    r=3,
                    lora_alpha=6,
                    lora_dropout=0.0,
                    target_modules=[],
                    target_parameters=['experts.gate_up_proj', 'experts.down_proj'],
                ),
            )
            for name, p in model.named_parameters():
                if 'second' in name:
                    p.normal_(0.0, 0.04)
            model.base_model.set_adapter(['default', 'second'])
            y_multi = model(x, ids, w)
            y_multi_ref = _run_dense_reference(model, x, ids, w)
            torch.testing.assert_close(y_multi, y_multi_ref, rtol=1e-4, atol=1e-5)

        # Activation checkpointing recomputation parity (no nested parametrization conflict)
        ckpt_model = _make_peft_moe(num_experts=4, hidden_dim=16, intermediate_dim=8, rank=3, dtype=torch.float32)
        ref_model = copy.deepcopy(ckpt_model)
        grad_out = torch.randn(4, 16)
        x_ckpt = x.clone().requires_grad_(True)
        y_ckpt = checkpoint(lambda inp: ckpt_model(inp, ids, w), x_ckpt, use_reentrant=False)
        (y_ckpt * grad_out).sum().backward()
        x_ref = x.clone().requires_grad_(True)
        y_ref = _run_dense_reference(ref_model, x_ref, ids, w)
        (y_ref * grad_out).sum().backward()
        torch.testing.assert_close(y_ckpt, y_ref, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(x_ckpt.grad, x_ref.grad, rtol=1e-4, atol=1e-5)

        # Non-grouped_mm (`eager`) must seamlessly fall back to stock ParamWrapper across all PEFT versions
        eager_model = _make_peft_moe(impl='eager', rank=4)
        with patch.object(
                nn.utils.parametrize, 'register_parametrization',
                wraps=nn.utils.parametrize.register_parametrization) as spy_reg:
            y_eager = eager_model(x, ids, w)
            self.assertGreater(spy_reg.call_count, 0)
        torch.testing.assert_close(y_eager, _run_dense_reference(eager_model, x, ids, w), rtol=1e-4, atol=1e-5)

    def test_factor_layout_compat_across_peft_swap_conventions(self):
        # Verify both peft >= 0.19.1 (_did_swap_in_out_features = not is_transposed) and peft <= 0.19.0
        # (_did_swap_in_out_features = is_transposed / False), including square projections (in_dim == out_dim).
        for is_transposed in (False, True):
            for hidden_dim, inter_dim, has_gate in ((16, 8, True), (16, 16, False)):
                for legacy_swap in (False, True):
                    with self.subTest(
                            is_transposed=is_transposed,
                            dims=(hidden_dim, inter_dim),
                            has_gate=has_gate,
                            legacy_swap=legacy_swap):
                        cand = _make_peft_moe(
                            num_experts=4,
                            hidden_dim=hidden_dim,
                            intermediate_dim=inter_dim,
                            rank=4,
                            is_transposed=is_transposed,
                            has_gate=has_gate,
                            dtype=torch.float32,
                            device='cpu',
                        )
                        if legacy_swap:
                            for m in cand.modules():
                                if isinstance(m, ParamWrapper):
                                    w_a = m.lora_A['default'].weight
                                    w_b = m.lora_B['default'].weight
                                    new_a = nn.Linear(w_b.shape[0], m.num_experts * 4, bias=False)
                                    new_b = nn.Linear(m.num_experts * 4, w_a.shape[1], bias=False)
                                    with torch.no_grad():
                                        new_a.weight.normal_(0.0, 0.05)
                                        new_b.weight.normal_(0.0, 0.05)
                                    m.lora_A['default'] = new_a
                                    m.lora_B['default'] = new_b
                                    m._did_swap_in_out_features = not bool(
                                        getattr(m, '_did_swap_in_out_features', False))
                        ref = copy.deepcopy(cand)
                        ids = torch.tensor([[0, 2], [1, 3], [2, 1], [3, 0]], dtype=torch.long)
                        x = torch.randn(4, hidden_dim)
                        w = torch.softmax(torch.randn(4, 2), dim=-1)
                        grad_out = torch.randn(4, hidden_dim)

                        x_c = x.clone().requires_grad_(True)
                        y_c = cand(x_c, ids, w)
                        (y_c * grad_out).sum().backward()

                        x_r = x.clone().requires_grad_(True)
                        y_r = _run_dense_reference(ref, x_r, ids, w)
                        (y_r * grad_out).sum().backward()

                        torch.testing.assert_close(y_c, y_r, rtol=1e-4, atol=1e-5)
                        torch.testing.assert_close(x_c.grad, x_r.grad, rtol=1e-4, atol=1e-5)
                        for (_, p1), (_, p2) in zip(cand.named_parameters(), ref.named_parameters()):
                            if p1.requires_grad:
                                torch.testing.assert_close(p1.grad, p2.grad, rtol=1e-4, atol=1e-5)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_cuda_dtypes_mixed_fp32_lora_and_unaligned_ranks(self):
        cuda_dtypes = [torch.float16, torch.float32]
        if torch.cuda.is_bf16_supported():
            cuda_dtypes.insert(0, torch.bfloat16)

        for dtype in cuda_dtypes:
            for rank, lora_fp32 in ((8, False), (4, False), (2, False), (1, True)):
                with self.subTest(dtype=dtype, rank=rank, lora_fp32=lora_fp32):
                    cand = _make_peft_moe(
                        num_experts=8,
                        hidden_dim=64,
                        intermediate_dim=32,
                        rank=rank,
                        dtype=dtype,
                        lora_fp32=lora_fp32,
                        device='cuda',
                    )
                    ref = copy.deepcopy(cand)

                    ids = torch.randint(0, 7, (24, 2), device='cuda')
                    x0 = torch.randn(24, 64, device='cuda', dtype=dtype)
                    w0 = torch.softmax(torch.randn(24, 2, device='cuda', dtype=torch.float32), dim=-1)
                    grad_out = torch.randn(24, 64, device='cuda', dtype=dtype)

                    x_c = x0.clone().requires_grad_(True)
                    with patch.object(
                            ParamWrapper, 'get_delta_weight', autospec=True,
                            side_effect=ParamWrapper.get_delta_weight) as spy_dw:
                        y_c = cand(x_c, ids, w0)
                        (y_c * grad_out).sum().backward()
                        self.assertEqual(spy_dw.call_count, 0)

                    x_r = x0.clone().requires_grad_(True)
                    y_r = _run_dense_reference(ref, x_r, ids, w0)
                    (y_r * grad_out).sum().backward()

                    rtol, atol = (2e-2, 2e-2) if dtype != torch.float32 else (1e-4, 1e-5)
                    torch.testing.assert_close(y_c, y_r, rtol=rtol, atol=atol)
                    torch.testing.assert_close(x_c.grad, x_r.grad, rtol=rtol, atol=atol)
                    for (n1, p1), (_, p2) in zip(cand.named_parameters(), ref.named_parameters()):
                        if p1.requires_grad:
                            if lora_fp32:
                                self.assertEqual(p1.grad.dtype, torch.float32)
                            cos = F.cosine_similarity(
                                p1.grad.float().flatten(), p2.grad.float().flatten(), dim=0).item()
                            self.assertGreater(cos, 0.999, f'Low grad cosine {cos} on {n1}')

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_cuda_wide_bmm_custom_autograd_parity_odd_tokens_and_zero_saved_3d_delta(self):
        from swift.tuners import grouped_mm_lora as gmm_mod

        cuda_dtypes = [torch.float16]
        if torch.cuda.is_bf16_supported():
            cuda_dtypes.insert(0, torch.bfloat16)

        with patch.dict(os.environ, {'SWIFT_GROUPED_MM_WIDE_BMM_THRESHOLD': '2'}):
            for dtype in cuda_dtypes:
                for is_transposed in (False, True):
                    for rank, lora_fp32, unfreeze_base in ((8, False, False), (3, True, False), (4, False, True)):
                        with self.subTest(
                                dtype=dtype,
                                is_transposed=is_transposed,
                                rank=rank,
                                lora_fp32=lora_fp32,
                                unfreeze_base=unfreeze_base):
                            cand = _make_peft_moe(
                                num_experts=4,
                                hidden_dim=64,
                                intermediate_dim=32,
                                rank=rank,
                                is_transposed=is_transposed,
                                dtype=dtype,
                                lora_fp32=lora_fp32,
                                device='cuda',
                            )
                            cand.add_adapter(
                                'second',
                                peft_mod.LoraConfig(
                                    r=2,
                                    lora_alpha=4,
                                    lora_dropout=0.0,
                                    target_modules=[],
                                    target_parameters=['experts.gate_up_proj', 'experts.down_proj'],
                                ),
                            )
                            with torch.no_grad():
                                for name, p in cand.named_parameters():
                                    if 'second' in name:
                                        p.normal_(0.0, 0.04)
                            cand.base_model.set_adapter(['default', 'second'])

                            if unfreeze_base:
                                for name, p in cand.named_parameters():
                                    if name.endswith(('gate_up_proj', 'down_proj')):
                                        p.requires_grad_(True)

                            ref = copy.deepcopy(cand)
                            base_ptrs = {
                                p.data_ptr()
                                for name, p in cand.named_parameters() if name.endswith(('gate_up_proj', 'down_proj'))
                            }

                            # Odd token count (T=23 -> 46 routed tokens across 4 experts, M_avg=11.5 >= 2)
                            # exercises 2D x 2D -> 3D grouped_mm stride alignment and non-contiguous `.sum()` backward.
                            ids = torch.randint(0, 4, (23, 2), device='cuda')
                            x0 = torch.randn(23, 64, device='cuda', dtype=dtype)
                            w0 = torch.softmax(torch.randn(23, 2, device='cuda', dtype=torch.float32), dim=-1)

                            with torch.no_grad():
                                y_ng = cand(x0, ids, w0)
                                y_ng_ref = _run_dense_reference(ref, x0, ids, w0)
                                torch.testing.assert_close(y_ng, y_ng_ref, rtol=2e-2, atol=2e-2)

                            saved_3d_non_param = []

                            def _pack_hook(t):
                                if t.ndim == 3 and t.shape[1] >= 32 and t.shape[2] >= 32:
                                    if t.data_ptr() not in base_ptrs:
                                        saved_3d_non_param.append(tuple(t.shape))
                                return t

                            x_c = x0.clone().requires_grad_(True)
                            with patch.object(
                                    gmm_mod._WideBmmGroupedLinearFn, 'apply',
                                    wraps=gmm_mod._WideBmmGroupedLinearFn.apply) as spy_wide:
                                with torch.autograd.graph.saved_tensors_hooks(_pack_hook, lambda x: x):
                                    y_c = cand(x_c, ids, w0)
                                self.assertEqual(spy_wide.call_count, 2)
                                self.assertEqual(saved_3d_non_param, [])
                                y_c.sum().backward()

                            # Compare against activation-side path (`THRESHOLD=0`) on identical model/inputs
                            act_model = copy.deepcopy(ref)
                            x_a = x0.clone().requires_grad_(True)
                            with patch.dict(os.environ, {'SWIFT_GROUPED_MM_WIDE_BMM_THRESHOLD': '0'}):
                                y_a = act_model(x_a, ids, w0)
                                y_a.sum().backward()

                            torch.testing.assert_close(y_c, y_a, rtol=2e-2, atol=2e-2)
                            torch.testing.assert_close(x_c.grad, x_a.grad, rtol=2e-2, atol=2e-2)
                            for (n1, p1), (_, p2) in zip(cand.named_parameters(), act_model.named_parameters()):
                                if p1.requires_grad:
                                    self.assertIsNotNone(p1.grad, f'Missing grad on {n1}')
                                    if lora_fp32 and 'lora_' in n1:
                                        self.assertEqual(p1.grad.dtype, torch.float32)
                                    cos = F.cosine_similarity(
                                        p1.grad.float().flatten(), p2.grad.float().flatten(), dim=0).item()
                                    self.assertGreater(cos, 0.999, f'Low grad cosine {cos} on {n1}')


if __name__ == '__main__':
    unittest.main()
