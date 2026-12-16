# Copyright (c) ModelScope Contributors. All rights reserved.
import torch

from swift.rl_core.advantage import compute_reference_kl_per_token


def test_reference_kl_preserves_small_fp32_differences():
    # Values from #10823: exp(d) - d - 1 rounds every token to 0 in FP32.
    policy_logps = torch.full((4, ), -8.0, dtype=torch.float32)
    ref_logps = (policy_logps + torch.tensor([1e-4, -1e-4, 2e-4, -2e-4])).requires_grad_()

    kl = compute_reference_kl_per_token(ref_logps, policy_logps)

    d = (ref_logps.detach() - policy_logps).double()
    expected = torch.expm1(d) - d
    assert (kl > 0).all()
    torch.testing.assert_close(kl.double(), expected, rtol=1e-2, atol=0)
    gradient, = torch.autograd.grad(kl.sum(), ref_logps)
    torch.testing.assert_close(gradient.double(), torch.expm1(d), rtol=1e-2, atol=0)


def test_reference_kl_keeps_clamps():
    policy_logps = torch.zeros(2)
    ref_logps = torch.tensor([100.0, -100.0])

    kl = compute_reference_kl_per_token(ref_logps, policy_logps)

    torch.testing.assert_close(kl, torch.tensor([10.0, 10.0]))
