from types import SimpleNamespace
from unittest.mock import patch

import torch

from swift.model.npu_patch import model as npu_model


def test_gmm_backward_skips_weight_grad_when_frozen():
    calls = []

    def fake_gmm(xs, ws, **kwargs):
        calls.append(kwargs.get('group_type'))
        return [torch.zeros(2, 4)]

    ctx = SimpleNamespace(
        saved_tensors=(torch.zeros(2, 4), torch.zeros(1, 4, 4)),
        group_list=[2],
        needs_input_grad=(True, False, False),
    )
    with patch.object(npu_model, 'torch_npu', SimpleNamespace(npu_grouped_matmul=fake_gmm)):
        grad_in, grad_w, grad_gl = npu_model.GmmFunction.backward(ctx, torch.zeros(2, 4))

    assert grad_in is not None
    assert grad_w is None
    assert grad_gl is None
    assert calls == [0]
