from types import SimpleNamespace
from unittest.mock import patch

from swift.model.npu_patch import model as npu_model


def test_qwen3_moe_expert_patch_honors_explicit_eager():
    calls = []

    class DummyExperts:
        def __init__(self, impl, eager_flag):
            self.config = SimpleNamespace(_experts_implementation=impl)
            self._swift_use_eager_experts = eager_flag

        def forward(self, hidden_states, *args, **kwargs):
            calls.append('eager')
            return 'eager-out'

    module = SimpleNamespace(Qwen3MoeExperts=DummyExperts)
    patched_forward = npu_model._qwen3_moe_expert_patches(module)['Qwen3MoeExperts.forward']

    with patch.object(npu_model, 'npu_packed_moe_experts_forward', return_value='npu-out') as mock_npu:
        assert patched_forward(DummyExperts('eager', True), None) == 'eager-out'
        assert calls == ['eager']
        assert mock_npu.call_count == 0

        assert patched_forward(DummyExperts('eager', False), None) == 'npu-out'
        assert mock_npu.call_count == 1
