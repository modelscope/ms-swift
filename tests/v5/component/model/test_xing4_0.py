# Copyright (c) ModelScope Contributors. All rights reserved.
import copy
import os
import pytest
import torch
from unittest.mock import patch


@pytest.fixture
def load_experts(tmp_path, monkeypatch):
    pytest.importorskip('transformers', minversion='5.14')
    from transformers import AutoModelForCausalLM, PretrainedConfig
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    from swift.dev.model.loader import xing4_0
    from swift.dev.model.loader.base import LoaderModelInfo

    # Supply only the remote class surface. The loader installs the real stacked MoE constructor.
    (tmp_path / 'modeling_xing4_0.py').write_text(
        """
from torch import nn

class Xing4_0PreTrainedModel(nn.Module):
    def _init_weights(self, module):
        pass

class Xing4_0MoE(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.experts = nn.ModuleList()

Xing4_0ForCausalLM = Xing4_0PreTrainedModel
Xing4_0TopkRouter = Xing4_0MLP = nn.Identity
""",
        encoding='utf-8')
    directory = str(tmp_path)
    moe = get_class_from_dynamic_module('modeling_xing4_0.Xing4_0MoE', directory)
    config = PretrainedConfig(
        n_routed_experts=4, hidden_size=32, moe_intermediate_size=16, hidden_act='silu', n_shared_experts=1)
    loader = xing4_0.Xing4_0Loader(
        LoaderModelInfo(model_type='xing4_0', model_dir=directory, torch_dtype=torch.float32))

    def construct(*args, experts_implementation, **kwargs):
        config._experts_implementation = experts_implementation
        return moe(config)

    monkeypatch.setattr(xing4_0, 'register_checkpoint_conversion_mapping', lambda *a, **kw: None)
    if xing4_0.XING4_EXPERTS is not None:
        monkeypatch.setattr(xing4_0.XING4_EXPERTS, '_local_mapping', {})

    def load(entry):
        method = 'from_config' if entry == 'from_config' else 'from_pretrained'
        monkeypatch.setattr(AutoModelForCausalLM, method, construct)
        if entry == 'from_config':
            return loader.build_model_from_config(config, None, experts_implementation='grouped_mm')
        key = 'experts_impl' if entry == 'sampler' else 'experts_implementation'
        return loader.build_model(directory, config, None, **{key: 'grouped_mm'})

    return load


@pytest.mark.parametrize('entry', ['training', 'sampler', 'from_config'])
def test_xing4_stacked_experts(load_experts, entry):
    from swift.dev.model.loader.xing4_0 import Xing4_0Experts
    model = load_experts(entry)
    assert type(model.experts) is Xing4_0Experts
    assert model.config._experts_implementation == 'grouped_mm'


@pytest.mark.skipif(os.getenv('SWIFT_RUN_NPU_E2E') != '1', reason='requires NPU')
def test_xing4_grouped_mm(load_experts):
    from transformers.integrations.moe import grouped_mm_experts_forward
    from twinkle.kernel.ops.moe.npu import GmmFunction

    torch.manual_seed(42)
    experts = load_experts('training').experts
    for p in experts.parameters():
        torch.nn.init.normal_(p, std=0.1)
    experts.to('npu', torch.bfloat16)
    ref = copy.deepcopy(experts)
    ids = torch.tensor([[1, 0], [2, 0], [0, 1], [0, 2], [1, 0]], device='npu')
    x = torch.randn(5, 32).to('npu', torch.bfloat16).requires_grad_()
    w = torch.rand(5, 2, device='npu', requires_grad=True)
    y = grouped_mm_experts_forward(ref, x, ids, w)
    expected = torch.autograd.grad(y.float().square().sum(), (x, w, *ref.parameters()))
    with patch.object(GmmFunction, 'apply', wraps=GmmFunction.apply) as gmm:
        z = experts(x, ids, w)
        actual = torch.autograd.grad(z.float().square().sum(), (x, w, *experts.parameters()))
    gmm.assert_called()
    for a, b in zip((y, *expected), (z, *actual)):
        a, b = a.detach().float().cpu(), b.detach().float().cpu()
        assert torch.isfinite(a).all() and torch.isfinite(b).all()
        assert (a - b).norm() <= .02 * a.norm().clamp_min(1e-12)
