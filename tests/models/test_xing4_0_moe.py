# Copyright (c) ModelScope Contributors. All rights reserved.
import copy
import os
import pytest
import subprocess
import sys
import textwrap
import torch
from types import SimpleNamespace

from swift.model.models.xing4_0 import Xing4_0Loader, transformers_5

MODEL_ID = 'XingChen-AGI/Xing4.0-29B-A4B'
# Only the remote code and the config are needed: every module below is built from scratch, so the
# 29B checkpoint itself is never downloaded.
CODE_FILES = ['config.json', 'generation_config.json', 'configuration_xing4_0.py', 'modeling_xing4_0.py']

pytestmark = pytest.mark.skipif(not transformers_5, reason='the stacked experts need transformers>=5')


@pytest.fixture(scope='module')
def model_dir():
    from modelscope.hub.snapshot_download import snapshot_download
    return snapshot_download(MODEL_ID, allow_patterns=CODE_FILES)


@pytest.fixture(scope='module')
def modeling_module(model_dir):
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    model_cls = get_class_from_dynamic_module('modeling_xing4_0.Xing4_0ForCausalLM', model_dir)
    return sys.modules[model_cls.__module__]


@pytest.fixture(scope='module')
def config(model_dir):
    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
    # The MLA head dims have to stay self-consistent, so only the MoE / depth / vocab are shrunk.
    for key, value in dict(
            intermediate_size=48,
            moe_intermediate_size=16,
            n_routed_experts=4,
            num_experts_per_tok=2,
            first_k_dense_replace=0,
            num_hidden_layers=1,
            num_nextn_predict_layers=0,
            vocab_size=64,
            max_position_embeddings=64,
    ).items():
        setattr(config, key, value)
    return config


@pytest.fixture(scope='module')
def official_moe_impl(modeling_module):
    """The unpatched `Xing4_0MoE.__init__` / `Xing4_0MoE.moe`, captured before any test patches them."""
    return modeling_module.Xing4_0MoE.__init__, modeling_module.Xing4_0MoE.moe


def _make_tiny_model(modeling_module, config):
    from transformers.initialization import no_init_weights
    torch.manual_seed(0)
    with no_init_weights():
        model = modeling_module.Xing4_0ForCausalLM(config).to(torch.float32)
    with torch.no_grad():
        for param in model.parameters():
            param.normal_(0, 0.02)
    return model.eval()


def test_stacked_experts_match_the_official_loop(modeling_module, config, official_moe_impl):
    """`Xing4_0Experts` must compute exactly what the official 64-iteration python loop computes."""
    moe_cls = modeling_module.Xing4_0MoE
    # Put the unpatched implementation back first, so that the comparison does not depend on the order
    # in which the tests of this module run.
    moe_cls.__init__, moe_cls.moe = official_moe_impl
    torch.manual_seed(0)
    official = modeling_module.Xing4_0MoE(config).to(torch.float32)
    with torch.no_grad():
        for expert in official.experts:
            for param in expert.parameters():
                param.mul_(0.05)
        official.gate.weight.mul_(0.05)

    hidden_states = torch.randn(7, config.hidden_size)
    with torch.no_grad():
        _, topk_weights, topk_indices = official.gate(hidden_states)
        official_moe = official.moe(hidden_states, topk_indices, topk_weights)
        official_output = official(hidden_states)

    Xing4_0Loader._stack_experts(modeling_module)
    stacked = modeling_module.Xing4_0MoE(config).to(torch.float32)
    num_experts, intermediate_size = config.n_routed_experts, config.moe_intermediate_size
    with torch.no_grad():
        for i in range(num_experts):
            stacked.experts.gate_up_proj[i].copy_(
                torch.cat([official.experts[i].gate_proj.weight, official.experts[i].up_proj.weight], dim=0))
            stacked.experts.down_proj[i].copy_(official.experts[i].down_proj.weight)
        stacked.gate.load_state_dict(official.gate.state_dict())
        stacked.shared_experts.load_state_dict(official.shared_experts.state_dict())
        stacked_moe = stacked.moe(hidden_states, topk_indices, topk_weights)
        stacked_output = stacked(hidden_states)

    assert stacked.experts.gate_up_proj.shape == (num_experts, 2 * intermediate_size, config.hidden_size)
    assert stacked.experts.down_proj.shape == (num_experts, config.hidden_size, intermediate_size)
    # Fusing gate_proj/up_proj into one GEMM changes the rounding, not the math.
    assert torch.allclose(official_moe, stacked_moe, rtol=1e-5, atol=1e-6)
    assert torch.allclose(official_output, stacked_output, rtol=1e-5, atol=1e-6)


def test_checkpoint_weight_names_round_trip(modeling_module, config, tmp_path):
    """An exported checkpoint must keep the official `mlp.experts.{i}.{gate,up,down}_proj.weight` names.

    `save_pretrained` reverts the conversion mapping, so a model trained with the stacked experts still
    loads with the unpatched remote code (vLLM / SGLang), and reloading it here gives the same logits.
    """
    from safetensors import safe_open
    Xing4_0Loader._stack_experts(modeling_module)
    model = _make_tiny_model(modeling_module, config)
    input_ids = torch.randint(0, config.vocab_size, (1, 5))
    with torch.no_grad():
        expected = model(input_ids).logits

    export_dir = str(tmp_path / 'export')
    # `AutoModelForCausalLM.from_pretrained` does this for us; the model above was built directly.
    modeling_module.Xing4_0ForCausalLM.register_for_auto_class('AutoModelForCausalLM')
    model.save_pretrained(export_dir)
    with safe_open(os.path.join(export_dir, 'model.safetensors'), framework='pt') as f:
        exported = {key: f.get_tensor(key) for key in f.keys()}
    assert not any('gate_up_proj' in key for key in exported)

    experts = model.model.layers[0].mlp.experts
    intermediate_size = config.moe_intermediate_size
    for i in range(config.n_routed_experts):
        prefix = f'model.layers.0.mlp.experts.{i}.'
        assert torch.equal(exported[prefix + 'gate_proj.weight'], experts.gate_up_proj[i, :intermediate_size])
        assert torch.equal(exported[prefix + 'up_proj.weight'], experts.gate_up_proj[i, intermediate_size:])
        assert torch.equal(exported[prefix + 'down_proj.weight'], experts.down_proj[i])

    from transformers import AutoModelForCausalLM
    reloaded = AutoModelForCausalLM.from_pretrained(export_dir, trust_remote_code=True, dtype=torch.float32).eval()
    with torch.no_grad():
        assert torch.allclose(reloaded(input_ids).logits, expected, rtol=1e-4, atol=1e-5)


@pytest.fixture
def npu_model_cpu(monkeypatch):
    pytest.importorskip('torch_npu')
    from swift.model.npu_patch import model

    class CpuGmm:

        @staticmethod
        def apply(x, weight, sizes):
            return torch.cat([part @ w for part, w in zip(torch.split(x, sizes.tolist()), weight)])

    monkeypatch.setattr(model, 'GmmFunction', CpuGmm)
    return model


def _tiny_experts(hidden_dim, intermediate_dim, implementation='eager'):
    from swift.model.models.xing4_0 import Xing4_0Experts
    return Xing4_0Experts(
        SimpleNamespace(
            n_routed_experts=4,
            hidden_size=hidden_dim,
            moe_intermediate_size=intermediate_dim,
            hidden_act='silu',
            _experts_implementation=implementation))


@pytest.mark.parametrize('enabled', [False, True])
def test_xing4_npu_patch_switch_and_dispatch_cpu(enabled):
    """Test NPU patch installation and dispatch without executing NPU kernels."""
    pytest.importorskip('torch_npu')
    code = textwrap.dedent('''
        import sys
        import torch
        import torch_npu
        from types import SimpleNamespace

        torch.npu.is_available = lambda: False
        torch.cuda.is_available = lambda: False
        enabled = sys.argv[1] == 'true'
        sys.argv = ['swift', 'sft', '--enable_npu_model_patch', str(enabled).lower()]
        from swift.model.models.xing4_0 import Xing4_0Experts
        import swift.model.npu_patch as entry
        from transformers.integrations import moe
        assert not entry._APPLIED
        grouped_forward = moe.ALL_EXPERTS_FUNCTIONS['grouped_mm']
        original_marker, helper_marker = object(), object()

        def original(*args, **kwargs):
            return original_marker

        Xing4_0Experts.forward = original
        import swift.model.npu_patcher
        current = Xing4_0Experts.forward
        assert entry._APPLIED and (current is not original) == enabled
        if enabled:
            from swift.model.npu_patch import model
            assert current.__wrapped__ is original
            model.npu_xing4_0_experts_forward = lambda *args, **kwargs: helper_marker
        for device, implementation, num_experts in [
                ('npu', 'grouped_mm', 4), ('npu', 'grouped_mm', 2), ('npu', 'eager', 4),
                ('npu', 'batched_mm', 4), ('cpu', 'grouped_mm', 4)]:
            owner = SimpleNamespace(
                num_experts=num_experts,
                config=SimpleNamespace(_experts_implementation=implementation, n_routed_experts=4))
            hidden = SimpleNamespace(device=SimpleNamespace(type=device))
            expected = (helper_marker if enabled and device == 'npu' and implementation == 'grouped_mm'
                        and num_experts == 4 else original_marker)
            assert current(owner, hidden, None, None) is expected
        if enabled:
            model.apply_patch()
            assert Xing4_0Experts.forward is current
        assert moe.ALL_EXPERTS_FUNCTIONS['grouped_mm'] is grouped_forward
    ''')
    env = {**os.environ, 'TORCH_DEVICE_BACKEND_AUTOLOAD': '0'}
    result = subprocess.run([sys.executable, '-c', code, str(enabled).lower()],
                            env=env,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT,
                            text=True,
                            timeout=60)
    assert result.returncode == 0, result.stdout


def _lora_experts(hidden_dim, intermediate_dim):
    from peft import LoraConfig, get_peft_model

    class Tiny(torch.nn.Module):

        def __init__(self):
            super().__init__()
            self.experts = _tiny_experts(hidden_dim, intermediate_dim)

        def forward(self, x, ids, weights):
            return self.experts(x, ids, weights)

    torch.manual_seed(42)
    base = Tiny()
    with torch.no_grad():
        for p in base.parameters():
            p.normal_(0, .1)
    reference = get_peft_model(
        base,
        LoraConfig(
            r=2,
            lora_alpha=8,
            lora_dropout=0,
            target_modules=[],
            target_parameters=['experts.gate_up_proj', 'experts.down_proj']))
    # Nonzero B ensures the reference checks both A and B gradients.
    with torch.no_grad():
        for p in reference.parameters():
            if p.requires_grad:
                p.normal_(0, .03)
    return reference


@pytest.mark.parametrize('hidden_dim,intermediate_dim,input_dtype', [(8, 4, torch.float32), (7, 3, torch.float32),
                                                                     (8, 4, torch.bfloat16)])
def test_xing4_npu_grouped_layout_and_lora_cpu(npu_model_cpu, hidden_dim, intermediate_dim, input_dtype):
    pytest.importorskip('peft', minversion='0.17')
    reference = _lora_experts(hidden_dim, intermediate_dim)
    candidate = copy.deepcopy(reference)
    expert = next(m for m in candidate.modules() if type(m).__name__ == 'Xing4_0Experts')
    expert.forward = lambda x, ids, weights: npu_model_cpu.npu_xing4_0_experts_forward(expert, x, ids, weights)
    # Uneven expert assignment, including an empty expert.
    ids = torch.tensor([[1, 0], [2, 0], [0, 1], [0, 2], [1, 0]])
    x = torch.randn(5, hidden_dim).to(input_dtype)
    # Independent weights exercise expert weighting, without testing Router normalization.
    weights = torch.rand(5, 2)
    if input_dtype != torch.float32:
        # Compare the original grouped path's activation-to-weight dtype contract.
        from transformers.integrations.moe import grouped_mm_experts_forward
        original = next(m for m in reference.modules() if type(m).__name__ == 'Xing4_0Experts')
        original.forward = lambda x, ids, weights: grouped_mm_experts_forward(original, x, ids, weights)
    xs = [x.clone().requires_grad_(), x.clone().requires_grad_()]
    ws = [weights.clone().requires_grad_(), weights.clone().requires_grad_()]
    outputs = [model(inp, ids, w) for model, inp, w in zip((reference, candidate), xs, ws)]
    torch.testing.assert_close(*outputs, rtol=1e-5, atol=1e-6)
    for y in outputs:
        y.square().sum().backward()
    torch.testing.assert_close(xs[0].grad, xs[1].grad, rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(ws[0].grad, ws[1].grad, rtol=1e-4, atol=1e-6)
    for (name, p), (other_name, q) in zip(reference.named_parameters(), candidate.named_parameters()):
        assert name == other_name
        if p.requires_grad:
            assert p.grad is not None and q.grad is not None
            torch.testing.assert_close(p.grad, q.grad, rtol=1e-4, atol=1e-6)


def test_xing4_npu_grouped_keeps_fp32_router_gradient(npu_model_cpu, monkeypatch):
    # BF16 activations must not round routing weights/gradients to BF16.
    torch.manual_seed(0)
    experts = _tiny_experts(2, 1)
    x = torch.randn(1, 2, dtype=torch.bfloat16)
    ids = torch.tensor([[1, 0]])
    weights = torch.tensor([[.1234567, 1.8765433]], requires_grad=True)
    values = torch.tensor([[1.234375, .703125], [-.74609375, .4296875]], dtype=torch.bfloat16)

    class PresetGmm:
        calls = 0

        @classmethod
        def apply(cls, x, weight, sizes):
            cls.calls += 1
            return torch.zeros(2, 2, dtype=x.dtype) if cls.calls == 1 else values

    monkeypatch.setattr(npu_model_cpu, 'GmmFunction', PresetGmm)
    output = npu_model_cpu.npu_xing4_0_experts_forward(experts, x, ids, weights)
    expected = (values.float()[1] * weights[0, 0] + values.float()[0] * weights[0, 1]).to(x.dtype)
    torch.testing.assert_close(output[0], expected, rtol=0, atol=0)
    dy = torch.tensor([[1.0390625, -.7421875]], dtype=x.dtype)
    output.backward(dy)
    expected_grad = torch.stack([(values.float()[i] * dy.float()[0]).sum() for i in (1, 0)])[None]
    torch.testing.assert_close(weights.grad, expected_grad, rtol=0, atol=0)


def test_xing4_npu_grouped_packed_lora():
    # Run NPU integration tests only when explicitly enabled.
    if os.environ.get('SWIFT_RUN_NPU_E2E') != '1':
        pytest.skip('set SWIFT_RUN_NPU_E2E=1 to run the NPU integration test')
    pytest.importorskip('torch_npu')
    pytest.importorskip('peft', minversion='0.17')
    if not torch.npu.is_available():
        pytest.skip('NPU is not available')
    from transformers.integrations.moe import grouped_mm_experts_forward

    from swift.model.npu_patch import model as npu_model

    assert issubclass(npu_model.GmmFunction, torch.autograd.Function)
    # Use aligned expert dimensions for NPU grouped matmul.
    for weight_dtype, autocast in [(torch.bfloat16, False), (torch.float32, True)]:
        reference = _lora_experts(32, 16).to(device='npu', dtype=weight_dtype)
        candidate = copy.deepcopy(reference)
        original = next(m for m in reference.modules() if type(m).__name__ == 'Xing4_0Experts')
        expert = next(m for m in candidate.modules() if type(m).__name__ == 'Xing4_0Experts')
        original.forward = lambda x, ids, w: grouped_mm_experts_forward(original, x, ids, w)
        expert.forward = lambda x, ids, w: npu_model.npu_xing4_0_experts_forward(expert, x, ids, w)
        ids = torch.tensor([[1, 0], [2, 0], [0, 1], [0, 2], [1, 0]], device='npu')
        x = torch.randn(5, 32).to(device='npu', dtype=torch.bfloat16)
        weights = torch.rand(5, 2).to('npu')
        xs = [x.clone().requires_grad_(), x.clone().requires_grad_()]
        ws = [weights.clone().requires_grad_(), weights.clone().requires_grad_()]
        with torch.autocast('npu', dtype=torch.bfloat16, enabled=autocast):
            outputs = [m(inp, ids, w) for m, inp, w in zip((reference, candidate), xs, ws)]
        for output in outputs:
            assert output.device.type == 'npu'
            output.float().square().sum().backward()
        torch.npu.synchronize()
        pairs = [(outputs[0], outputs[1]), (xs[0].grad, xs[1].grad), (ws[0].grad, ws[1].grad)]
        for (name, p), (other_name, q) in zip(reference.named_parameters(), candidate.named_parameters()):
            assert name == other_name
            if p.requires_grad:
                assert p.grad is not None and q.grad is not None
                pairs.append((p.grad, q.grad))
        for expected, actual in pairs:
            expected, actual = expected.detach().float().cpu(), actual.detach().float().cpu()
            assert torch.isfinite(expected).all() and torch.isfinite(actual).all()
            assert (expected - actual).norm() <= .02 * expected.norm().clamp_min(1e-12)
