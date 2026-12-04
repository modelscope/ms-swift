def test_moe_lora_reload_preserves_native_loader():
    from swift.model.npu_patch.vllm_ascend_lora import _patch_vllm_ascend_moe_lora_reload

    class NativeWrapper:

        def load_weights(self, weights):
            return weights

    original = NativeWrapper.load_weights
    _patch_vllm_ascend_moe_lora_reload(NativeWrapper)
    assert NativeWrapper.load_weights is original


def test_moe_lora_reload_delegates_checkpoint_expert_names():
    import torch
    from torch import nn

    from swift.model.npu_patch.vllm_ascend_lora import _patch_vllm_ascend_moe_lora_reload

    class Experts(nn.Module):

        def __init__(self):
            super().__init__()
            self.w13_weight = nn.Parameter(torch.zeros(2, 4, 3))
            self.received = []

        def load_weights(self, weights):
            self.received.extend(weights)
            self.w13_weight.data[0, :2].copy_(self.received[0][1])
            yield 'w13_weight'

    class Runner(nn.Module):

        def __init__(self):
            super().__init__()
            self.routed_experts = Experts()

        def load_weights(self, weights):
            yield from self.routed_experts.load_weights(weights)

    class Wrapper(nn.Module):
        pass

    _patch_vllm_ascend_moe_lora_reload(Wrapper)
    loader = Wrapper.load_weights
    _patch_vllm_ascend_moe_lora_reload(Wrapper)
    assert Wrapper.load_weights is loader
    # The 0.23 class owns parameters itself; 0.26 separates their owner
    # from the runner. Both must report actual registered parameter names.
    for base_layer, prefix in [(Experts(), 'base_layer.'), (Runner(), 'base_layer.routed_experts.')]:
        wrapper = Wrapper()
        wrapper.base_layer = base_layer
        owner = getattr(base_layer, 'routed_experts', base_layer)
        weight = torch.ones(2, 3)
        loaded = set(wrapper.load_weights(iter([('0.gate_proj.weight', weight)])))
        assert loaded == {prefix + 'w13_weight'}
        assert loaded <= dict(wrapper.named_parameters()).keys()
        assert owner.received[0][0] == '0.gate_proj.weight'
        assert owner.received[0][1] is weight
        torch.testing.assert_close(owner.w13_weight[0, :2], weight)


def test_moe_lora_reload_loads_nested_peft_expert_parameters():
    import torch
    from torch import nn

    from swift.model.npu_patch.vllm_ascend_lora import _patch_vllm_ascend_moe_lora_reload

    class Experts(nn.Module):

        def __init__(self):
            super().__init__()
            self.w13_weight = nn.Parameter(torch.zeros(2, 4, 3))

        def load_weights(self, weights):
            for name, weight in weights:
                # Like RoutedExperts, unmatched checkpoint names are skipped.
                if name == 'gate_up_proj':
                    self.w13_weight.data.copy_(weight)
                    yield 'w13_weight'

    class Runner(nn.Module):

        def __init__(self):
            super().__init__()
            self.routed_experts = Experts()

        def load_weights(self, weights):
            yield from self.routed_experts.load_weights(weights)

    class Wrapper(nn.Module):
        pass

    _patch_vllm_ascend_moe_lora_reload(Wrapper)
    for depth in [0, 1, 2]:
        wrapper = Wrapper()
        wrapper.base_layer = Runner()
        weight = torch.arange(24).reshape(2, 4, 3).float()
        name = 'base_layer.' * depth + 'gate_up_proj'
        loaded = set(wrapper.load_weights(iter([(name, weight)])))
        assert loaded == {'base_layer.routed_experts.w13_weight'}
        torch.testing.assert_close(wrapper.base_layer.routed_experts.w13_weight, weight)


def test_moe_factory_refresh_preserves_custom_bindings():
    import sys
    from types import ModuleType
    from unittest.mock import patch

    from swift.model.npu_patch.vllm_ascend_moe import _patch_vllm_ascend_moe_factory_bindings

    original, replacement, custom = (object() for _ in range(3))
    factory = ModuleType('vllm_ascend.patch.platform.patch_fused_moe')
    factory._original_FusedMoE, factory._ascend_FusedMoE = original, replacement
    stale = ModuleType('vllm.model_executor.models.swift_test_stale')
    stale.FusedMoE = original
    explicit = ModuleType('vllm.model_executor.models.swift_test_custom')
    explicit.FusedMoE = custom
    unrelated = ModuleType('swift_test_unrelated')
    unrelated.FusedMoE = original
    with patch.dict(sys.modules, {m.__name__: m for m in [factory, stale, explicit, unrelated]}):
        _patch_vllm_ascend_moe_factory_bindings()
        _patch_vllm_ascend_moe_factory_bindings()
    assert stale.FusedMoE is replacement
    assert explicit.FusedMoE is custom
    assert unrelated.FusedMoE is original


def test_worker_selection_preserves_native_configuration():
    from types import SimpleNamespace

    from swift.model.npu_patch.vllm_ascend_moe import _patch_vllm_ascend_worker_config

    class Platform:

        @classmethod
        def check_and_update_config(cls, config):
            parallel = config.parallel_config
            if parallel.worker_cls == 'auto':
                parallel.all2all_backend = 'native-default'
                parallel.worker_cls = config.native_worker
            return 'native-result'

    _patch_vllm_ascend_worker_config(Platform)
    method = Platform.check_and_update_config.__func__
    _patch_vllm_ascend_worker_config(Platform)
    assert Platform.check_and_update_config.__func__ is method
    default = 'vllm_ascend.worker.worker.NPUWorker'
    swift_worker = 'swift.model.npu_patch.vllm_ascend_worker.SwiftNPUWorker'
    for initial, selected, expected in [
        ('auto', default, swift_worker),
        ('user.CustomWorker', default, 'user.CustomWorker'),
        ('auto', 'vllm_ascend._310p.worker_310p.NPUWorker310', 'vllm_ascend._310p.worker_310p.NPUWorker310'),
        ('auto', 'vllm_ascend.xlite.xlite_worker.XliteWorker', 'vllm_ascend.xlite.xlite_worker.XliteWorker'),
    ]:
        parallel = SimpleNamespace(worker_cls=initial, all2all_backend='explicit')
        config = SimpleNamespace(parallel_config=parallel, native_worker=selected)
        assert Platform.check_and_update_config(config) == 'native-result'
        assert parallel.worker_cls == expected
        assert parallel.all2all_backend == ('native-default' if initial == 'auto' else 'explicit')


def test_worker_selection_accepts_both_moe_factory_exports():
    import pytest
    from types import ModuleType, SimpleNamespace
    from unittest.mock import patch

    pytest.importorskip('vllm')
    from vllm.model_executor import layers

    from swift.model.npu_patch.vllm_ascend_moe import _patch_vllm_ascend_worker_config

    def factory():
        pass

    for export in ['FusedMoE', 'FusedMoEFactory']:

        class Platform:

            @classmethod
            def check_and_update_config(cls, config):
                config.parallel_config.worker_cls = 'vllm_ascend.worker.worker.NPUWorker'

        module = ModuleType('vllm.model_executor.layers.fused_moe')
        setattr(module, export, factory)
        platform = ModuleType('vllm_ascend.platform')
        platform.NPUPlatform = Platform
        with patch.object(
                layers, 'fused_moe', module, create=True), patch.dict('sys.modules', {
                    module.__name__: module,
                    platform.__name__: platform
                }):
            _patch_vllm_ascend_worker_config()
        config = SimpleNamespace(parallel_config=SimpleNamespace(worker_cls='auto'))
        Platform.check_and_update_config(config)
        assert config.parallel_config.worker_cls == 'swift.model.npu_patch.vllm_ascend_worker.SwiftNPUWorker'


def test_native_moe_capability_in_fresh_interpreter():
    import pytest
    import subprocess
    import sys
    from importlib.metadata import version
    from packaging.version import Version

    pytest.importorskip('vllm')
    pytest.importorskip('vllm_ascend')
    if Version(version('vllm')) < Version('0.26'):
        pytest.skip('Native Ascend MoE LoRA requires the new runtime.')
    result = subprocess.run([
        sys.executable, '-c', 'from swift.model.npu_patch.vllm_ascend_lora import '
        '_supports_vllm_ascend_fused_moe_lora, _patch_vllm_ascend_moe_lora_reload; '
        'assert _supports_vllm_ascend_fused_moe_lora(); '
        '_patch_vllm_ascend_moe_lora_reload(); '
        'from vllm_ascend.lora.fused_moe import AscendFusedMoEWithLoRA, AscendFusedMoE3DWithLoRA; '
        'assert callable(AscendFusedMoEWithLoRA.load_weights); '
        'assert callable(AscendFusedMoE3DWithLoRA.load_weights)'
    ],
                            capture_output=True,
                            text=True,
                            timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
