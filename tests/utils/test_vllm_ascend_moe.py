import pytest
import torch
from types import SimpleNamespace
from unittest.mock import Mock, patch

from swift.model.npu_patch.vllm_ascend_moe import (_patch_vllm_ascend_device_op_nonquant_routing,
                                                   _patch_vllm_ascend_moe_sleep_layout,
                                                   iter_vllm_ascend_checkpoint_weights)


@pytest.mark.parametrize('wrapped', [True, False])
def test_023_checkpoint_reload_splits_experts_and_maps_wrapper_names(wrapped):
    prefix = 'model.layers.0.mlp.experts.'
    names = {prefix + 'base_layer.w13_weight'} if wrapped else None
    training_prefix = prefix + 'base_layer.base_layer.' if wrapped else prefix
    weights = [(training_prefix + '0.' + projection + '.weight', torch.randn(3, 4, 6))
               for projection in ['gate_proj', 'up_proj', 'down_proj']]
    loaded = list(iter_vllm_ascend_checkpoint_weights(iter(weights), names))
    assert len(loaded) == 9
    suffix = '.base_layer.weight' if wrapped else '.weight'
    for index, (name, weight) in enumerate(loaded):
        projection_index, expert_id = divmod(index, 3)
        projection = ['gate_proj', 'up_proj', 'down_proj'][projection_index]
        assert name == f'{prefix}{expert_id}.{projection}{suffix}'
        torch.testing.assert_close(weight, weights[projection_index][1][expert_id])


def test_checkpoint_reload_preserves_new_fused_names_and_dense_tensors():
    weights = [('model.layers.0.mlp.experts.base_layer.base_layer.gate_up_proj', torch.randn(3, 8, 6)),
               ('model.layers.0.self_attn.q_proj.base_layer.weight', torch.randn(4, 6))]
    with patch(
            'swift.model.npu_patch.vllm_ascend_moe.expand_fused_moe_expert_weight_for_vllm_ascend', return_value=None):
        loaded = list(iter_vllm_ascend_checkpoint_weights(iter(weights)))
    assert [name for name, _ in loaded] == [name for name, _ in weights]
    assert all(actual is expected for (_, actual), (_, expected) in zip(loaded, weights))


def test_023_checkpoint_reload_recognizes_nested_fused_parameter_wrappers():
    prefix = 'model.layers.0.mlp.experts.'
    gate_up, down = torch.randn(3, 8, 6), torch.randn(3, 6, 4)
    weights = [(prefix + 'base_layer.base_layer.gate_up_proj', gate_up),
               (prefix + 'base_layer.base_layer.down_proj', down)]
    with patch.dict('sys.modules', {'vllm.model_executor.layers.fused_moe.routed_experts': None}):
        loaded = dict(iter_vllm_ascend_checkpoint_weights(iter(weights), {prefix + 'base_layer.w13_weight'}))
    assert len(loaded) == 9
    for expert in range(3):
        torch.testing.assert_close(loaded[f'{prefix}{expert}.gate_proj.base_layer.weight'], gate_up[expert, :4])
        torch.testing.assert_close(loaded[f'{prefix}{expert}.up_proj.base_layer.weight'], gate_up[expert, 4:])
        torch.testing.assert_close(loaded[f'{prefix}{expert}.down_proj.base_layer.weight'], down[expert])


class _NativeAdaptor:

    @staticmethod
    def npu_moe_init_routing(hidden_states,
                             topk_ids,
                             *,
                             scale=None,
                             active_num=0,
                             expert_num=1,
                             expert_tokens_num_type=1,
                             expert_tokens_num_flag=True,
                             active_expert_range=None,
                             quant_mode=-1):

        def npu_moe_init_routing_v2(*args):
            return args

        return npu_moe_init_routing_v2(hidden_states, topk_ids)


class _CustomAdaptor:

    @staticmethod
    def npu_moe_init_routing(hidden_states,
                             topk_ids,
                             *,
                             scale=None,
                             active_num=0,
                             expert_num=1,
                             expert_tokens_num_type=1,
                             expert_tokens_num_flag=True,
                             active_expert_range=None,
                             quant_mode=-1):

        def npu_moe_init_routing_custom(*args):
            return args

        return npu_moe_init_routing_custom(hidden_states, topk_ids)


def _install_routing_patch(adaptor, native):
    device = SimpleNamespace(device_op=SimpleNamespace(BaseDeviceAdaptor=adaptor))
    with patch.dict('sys.modules', {'vllm_ascend.device': device, 'torch_npu': native}):
        _patch_vllm_ascend_device_op_nonquant_routing()


def test_unconditional_native_routing_is_not_wrapped():
    original = _NativeAdaptor.npu_moe_init_routing
    _install_routing_patch(_NativeAdaptor, SimpleNamespace())
    assert _NativeAdaptor.npu_moe_init_routing is original
    assert _NativeAdaptor.npu_moe_init_routing('hidden', 'topk') == ('hidden', 'topk')


def test_023_custom_routing_keeps_nonquant_patch_and_other_modes():

    class Adaptor(_CustomAdaptor):
        pass

    native = SimpleNamespace(npu_moe_init_routing_v2=Mock(return_value='native-result'))
    _install_routing_patch(Adaptor, native)
    assert Adaptor.npu_moe_init_routing('hidden', 'topk', active_num=8, expert_num=4) == 'native-result'
    native.npu_moe_init_routing_v2.assert_called_once_with(
        'hidden',
        'topk',
        scale=None,
        offset=None,
        active_num=8,
        expert_capacity=-1,
        expert_num=4,
        drop_pad_mode=0,
        expert_tokens_num_type=1,
        expert_tokens_num_flag=True,
        active_expert_range=[0, 4],
        quant_mode=-1,
        row_idx_type=0)
    assert Adaptor.npu_moe_init_routing('hidden', 'topk', quant_mode=1) == ('hidden', 'topk')
    assert native.npu_moe_init_routing_v2.call_count == 1


def test_023_wake_transpose_is_restored():

    class Worker:

        def wake_up(self, tags=None):
            self.calls += 1
            if tags is None or 'weights' in tags:
                parent_module = self.model_runner.model
                for param_name, param in list(parent_module.named_parameters()):
                    if 'w13_weight' in param_name or 'w2_weight' in param_name:
                        setattr(parent_module, param_name, torch.nn.Parameter(param.transpose(1, 2)))
            return 'woke'

    model = torch.nn.Module()
    model.w13_weight = torch.nn.Parameter(torch.arange(24).reshape(2, 3, 4).float())
    model.w2_weight = torch.nn.Parameter(torch.arange(30).reshape(2, 5, 3).float())
    original = dict(model.named_parameters())
    _patch_vllm_ascend_moe_sleep_layout(Worker)
    worker = Worker()
    worker.model_runner = SimpleNamespace(model=model)
    worker.calls = 0
    assert worker.wake_up() == 'woke'
    assert worker.wake_up(tags=['kv_cache']) == 'woke'
    assert worker.calls == 2
    assert all(model.get_parameter(name) is param for name, param in original.items())


def test_native_wake_without_transpose_is_not_wrapped():

    class Worker:

        def wake_up(self, tags=None):
            return tags

    original = Worker.wake_up
    _patch_vllm_ascend_moe_sleep_layout(Worker)
    assert Worker.wake_up is original


@pytest.mark.parametrize('npu', [True, False])
def test_rope_compatibility_preserves_native_ascend_and_old_gpu(npu):
    pytest.importorskip('vllm')
    from transformers import PretrainedConfig

    from swift.infer_engine.vllm_engine import _patch_rope_validation_ignore_keys

    def original(self, ignore_keys_at_rope_validation=None, **kwargs):
        return ignore_keys_at_rope_validation

    with patch.object(PretrainedConfig, 'convert_rope_params_to_dict', original, create=True):
        with patch('swift.infer_engine.vllm_engine.is_torch_npu_available', return_value=npu):
            with _patch_rope_validation_ignore_keys():
                assert (PretrainedConfig.convert_rope_params_to_dict is original) == npu
                config = object.__new__(PretrainedConfig)
                result = config.convert_rope_params_to_dict(ignore_keys_at_rope_validation=['mrope_section'])
                assert result == (['mrope_section'] if npu else {'mrope_section'})
        assert PretrainedConfig.convert_rope_params_to_dict is original
