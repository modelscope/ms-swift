import sys
import torch
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

from swift.rlhf_trainers.rollout_mixin import RolloutTrainerMixin
from swift.rlhf_trainers.utils import (TensorLoRARequest, add_base_layer_suffix_by_param_names,
                                       expand_vllm_param_name_aliases, patch_vllm_load_adapter,
                                       patch_vllm_moe_model_weight_loader)


class TestRolloutVllmLora(unittest.TestCase):

    def test_raw_lora_sync_removes_nested_peft_wrappers(self):
        tensor = torch.arange(48).reshape(2, 4, 6)
        raw_name = 'model.layers.0.mlp.experts.gate_up_proj'
        for depth in range(4):
            name = raw_name.replace('.experts.', '.experts.' + 'base_layer.' * depth)
            for raw_names in (False, True):
                with patch('swift.rlhf_trainers.utils.vllm_lora_uses_raw_param_names', return_value=raw_names):
                    mapped = list(add_base_layer_suffix_by_param_names([(name, tensor)], set()))
                self.assertEqual(mapped[0][0], raw_name if raw_names else name)
                self.assertIs(mapped[0][1], tensor)

    def test_legacy_fused_expert_expansion_is_retained(self):
        from swift.model.npu_patch.vllm_ascend_moe import expand_fused_moe_expert_weight_for_vllm_ascend

        name = 'model.layers.0.mlp.experts.gate_up_proj'
        weight = torch.randn(3, 8, 6)
        with patch.dict(sys.modules, {'vllm.model_executor.layers.fused_moe.routed_experts': None}):
            expanded = expand_fused_moe_expert_weight_for_vllm_ascend(name, weight)
        self.assertEqual(
            [n for n, _ in expanded],
            [name.replace('gate_up_proj', '0.gate_proj.weight'),
             name.replace('gate_up_proj', '0.up_proj.weight')])
        torch.testing.assert_close(expanded[0][1], weight[:, :4])
        torch.testing.assert_close(expanded[1][1], weight[:, 4:])

    def test_native_fused_expert_loader_receives_unsplit_tensor(self):
        try:
            from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
        except ImportError:
            self.skipTest('vLLM uses the legacy expert loader')
        from swift.model.npu_patch.vllm_ascend_moe import (expand_fused_moe_expert_weight_for_vllm_ascend,
                                                           patch_vllm_ascend_moe_expert_weight_loader)

        name = 'model.layers.0.mlp.experts.gate_up_proj'
        weight = torch.randn(2, 8, 6)
        self.assertIsNone(expand_fused_moe_expert_weight_for_vllm_ascend(name, weight))
        # Retain native loader helpers without initializing distributed groups.
        owner = object.__new__(RoutedExperts)
        torch.nn.Module.__init__(owner)
        owner.layer_name = 'model.layers.0.mlp.experts'
        owner.quant_method = SimpleNamespace()
        owner.weight_loader = Mock()
        owner.moe_config = SimpleNamespace(tp_rank=1, hidden_dim_unpadded=6)
        owner.is_fused_checkpoint_transposed = False
        owner._map_global_expert_id_to_local_expert_id = lambda expert: expert
        owner.get_expert_mapping = lambda include_fused: [('w13_weight', 'gate_up_proj', 0, 'w1'),
                                                          ('w13_weight', 'gate_up_proj', 1, 'w3')]
        owner.w13_weight = torch.nn.Parameter(torch.zeros(2, 6, 4))
        with patch(
                'swift.model.npu_patch.vllm_ascend_moe._is_vllm_ascend_unquantized_fused_moe_method',
                return_value=True):
            patch_vllm_ascend_moe_expert_weight_loader(
                owner, 'w13_weight', owner.w13_weight, load_preprocessed_weight=True)
        with torch.no_grad():
            loaded = set(RoutedExperts.load_weights(owner, [('gate_up_proj', weight)]))
        self.assertEqual(loaded, {'w13_weight'})
        torch.testing.assert_close(owner.w13_weight, torch.cat([weight[:, 2:4], weight[:, 6:8]], dim=1))

    def test_server_expert_loader_preserves_tp_shards_before_post_load(self):
        from swift.model.npu_patch.vllm_ascend_moe import patch_vllm_ascend_moe_expert_weight_loader

        gate, up = torch.randn(2, 4, 6), torch.randn(2, 4, 6)
        down = torch.randn(2, 6, 4)
        for split_runner in (False, True):
            owner = SimpleNamespace(
                quant_method=SimpleNamespace(),
                weight_loader=Mock(),
                _map_global_expert_id_to_local_expert_id=lambda expert: expert)
            if split_runner:
                owner.moe_config = SimpleNamespace(tp_rank=1)
            else:
                owner.tp_rank = 1
            w13, w2 = torch.nn.Parameter(torch.zeros(2, 6, 4)), torch.nn.Parameter(torch.zeros(2, 2, 6))
            with patch(
                    'swift.model.npu_patch.vllm_ascend_moe._is_vllm_ascend_unquantized_fused_moe_method',
                    return_value=True):
                patch_vllm_ascend_moe_expert_weight_loader(owner, 'w13_weight', w13, load_preprocessed_weight=True)
                patch_vllm_ascend_moe_expert_weight_loader(owner, 'w2_weight', w2, load_preprocessed_weight=True)
            with torch.no_grad():
                w13.weight_loader(w13, gate, 'w13_weight', 'w1', 0)
                w13.weight_loader(w13, up, 'w13_weight', 'w3', 0)
                w2.weight_loader(w2, down, 'w2_weight', 'w2', 0)
            torch.testing.assert_close(w13, torch.cat([gate[:, 2:], up[:, 2:]], dim=1))
            torch.testing.assert_close(w2, down[:, :, 2:])
            # Ascend's post-load transpose must produce the GMM runtime axes.
            self.assertEqual(tuple(w13.transpose(1, 2).shape), (2, 6, 4))
            self.assertEqual(tuple(w2.transpose(1, 2).shape), (2, 2, 6))

    def test_ascend_server_patches_routed_expert_parameter_owner(self):

        class Model(torch.nn.Module):

            def __init__(self, split_runner):
                super().__init__()
                owner = torch.nn.Module()
                owner.w13_weight = torch.nn.Parameter(torch.zeros(2, 4, 6))
                owner.weight_loader = Mock()
                runner = torch.nn.Module()
                runner.routed_experts = owner
                mlp = torch.nn.Module()
                mlp.experts = runner if split_runner else owner
                block = torch.nn.Module()
                block.mlp = mlp
                self.model = torch.nn.Module()
                self.model.layers = torch.nn.ModuleList([block])
                self.owner = owner

        for split_runner in (False, True):
            model = Model(split_runner)
            loader_path = 'swift.model.npu_patch.vllm_ascend.patch_vllm_ascend_moe_expert_weight_loader'
            with patch('swift.rlhf_trainers.utils._get_moe_model_registry', return_value=([Model], {})), \
                    patch('swift.rlhf_trainers.utils.is_torch_npu_available', return_value=True), \
                    patch(loader_path) as patch_loader:
                patch_vllm_moe_model_weight_loader(model, load_preprocessed_weight=True)
            patch_loader.assert_called_once()
            self.assertIs(patch_loader.call_args.args[0], model.owner)
            self.assertIs(patch_loader.call_args.args[2], model.owner.w13_weight)
            self.assertTrue(patch_loader.call_args.kwargs['load_preprocessed_weight'])

    def test_tensor_adapter_preserves_fused_expert_format(self):
        if not hasattr(TensorLoRARequest, 'is_3d_lora_weight'):
            self.skipTest('vLLM does not expose mixed MoE adapter formats')
        from vllm.config import LoRAConfig
        from vllm.lora.lora_model import LoRAModel
        from vllm.lora.model_manager import LoRAModelManager
        from vllm.lora.worker_manager import LRUCacheWorkerLoRAManager

        experts, rank, hidden, intermediate = 3, 2, 4, 5
        prefix = 'base_model.model.model.layers.0.mlp.experts'
        tensors = {
            prefix + '.base_layer.lora_A.weight': torch.randn(experts * rank, hidden),
            prefix + '.base_layer.lora_B.weight': torch.randn(2 * intermediate, rank * experts),
            prefix + '.lora_A.weight': torch.randn(experts * rank, intermediate),
            prefix + '.lora_B.weight': torch.randn(hidden, rank * experts),
        }
        request = TensorLoRARequest(
            lora_name='test',
            lora_int_id=1,
            lora_path='unused',
            is_3d_lora_weight=True,
            peft_config={
                'r': rank,
                'lora_alpha': rank,
                'target_modules': ['experts']
            },
            lora_tensors=tensors)
        worker = SimpleNamespace(
            _adapter_manager=SimpleNamespace(
                supported_lora_modules=['experts'], packed_modules_mapping={}, model=SimpleNamespace()),
            _lora_model_cls=LoRAModel,
            lora_config=LoRAConfig(max_lora_rank=8, lora_dtype=torch.float32),
            vocab_size=100)
        had_old_loader = hasattr(LRUCacheWorkerLoRAManager, '_old_load_adapter')
        try:
            with patch.object(LRUCacheWorkerLoRAManager, '_load_adapter'):
                patch_vllm_load_adapter()
                loaded = LRUCacheWorkerLoRAManager._load_adapter(worker, request)
        finally:
            if not had_old_loader:
                del LRUCacheWorkerLoRAManager._old_load_adapter
        self.assertTrue(loaded.is_3d_lora_weight)

        module_name = 'model.layers.0.mlp.experts'
        manager = SimpleNamespace(
            _get_lora_layer_weights=lambda model, name: model.loras.get(name),
            model=SimpleNamespace(config=SimpleNamespace(architectures=['Qwen3MoeForCausalLM'])))
        module = SimpleNamespace(global_num_experts=experts, local_num_experts=experts, ep_rank=0)
        # vLLM 0.23 reads these properties through the wrapper's base layer.
        module.base_layer = module
        LoRAModelManager._convert_3d_to_2d_moe_lora(manager, loaded, module, module_name)
        packed = loaded.loras[module_name]
        expected_gate_up = torch.einsum(
            'ore,eri->eoi', tensors[prefix + '.base_layer.lora_B.weight'].reshape(2 * intermediate, rank, experts),
            tensors[prefix + '.base_layer.lora_A.weight'].reshape(experts, rank, hidden))
        expected_down = torch.einsum('ore,eri->eoi', tensors[prefix + '.lora_B.weight'].reshape(hidden, rank, experts),
                                     tensors[prefix + '.lora_A.weight'].reshape(experts, rank, intermediate))
        expected_slices = (expected_gate_up[:, :intermediate], expected_down, expected_gate_up[:, intermediate:])
        for index, expected in enumerate(expected_slices):
            torch.testing.assert_close(packed.lora_b[index] @ packed.lora_a[index], expected)

    def test_packed_gdn_projection_names_map_to_lora_base_layers(self):
        runtime_names = {'language_model.model.layers.0.linear_attn.in_proj_qkvz.base_layer.weight'}
        aliases = expand_vllm_param_name_aliases(runtime_names)
        checkpoint_prefix = 'model.language_model.layers.0.linear_attn.'
        weights = [(checkpoint_prefix + name + '.weight', object()) for name in ('in_proj_qkv', 'in_proj_z')]
        with patch('swift.rlhf_trainers.utils.vllm_lora_uses_raw_param_names', return_value=False):
            mapped = dict(add_base_layer_suffix_by_param_names(weights, aliases))
        for name, tensor in weights:
            self.assertIs(mapped[name.replace('.weight', '.base_layer.weight')], tensor)
        self.assertEqual(runtime_names, {'language_model.model.layers.0.linear_attn.in_proj_qkvz.base_layer.weight'})

    def test_ascend_native_reload_maps_unwrapped_training_parameters(self):
        trainer = object.__new__(RolloutTrainerMixin)
        trainer.model = object()
        trainer.engine = object()
        trainer._is_fsdp2 = True
        trainer.rollout_enable_lora = True
        trainer.vllm_mode = 'colocate'
        trainer.parameter_groups = [None]
        trainer.parameter_groups_no_lora = [None]
        # HF uses Conv1d for this weight, while vLLM wraps its corresponding
        # linear module with LoRA even though HF did not target the Conv1d.
        hf_name = 'model.layers.0.linear_attn.conv1d.weight'
        runtime_name = 'model.layers.0.linear_attn.conv1d.base_layer.weight'
        weight = torch.ones(2, 3)
        trainer._collect_state_dict_for_vllm = Mock(return_value={hf_name: weight})
        trainer._get_vllm_param_names_for_mapping = Mock(return_value={runtime_name})
        loaded = {}

        def reload_weights(*, weights_iterator, is_checkpoint_format):
            self.assertTrue(is_checkpoint_format)
            for name, tensor in weights_iterator:
                self.assertEqual(name, runtime_name)
                loaded[name] = tensor

        runner = SimpleNamespace(reload_weights=reload_weights)
        with patch('swift.rlhf_trainers.rollout_mixin.is_peft_model', return_value=False), \
                patch('swift.rlhf_trainers.rollout_mixin.is_torch_npu_available', return_value=True), \
                patch('swift.rlhf_trainers.rollout_mixin.get_gather_if_zero3_context',
                      return_value=lambda parameters: nullcontext()), \
                patch('swift.model.npu_patch.vllm_ascend.get_vllm_ascend_reload_runner', return_value=runner), \
                patch('swift.rlhf_trainers.utils.vllm_lora_uses_raw_param_names', return_value=False):
            trainer._move_full_model_to_vllm()
        self.assertIs(loaded[runtime_name], weight)

    def test_lora_uses_model_multimodal_metadata(self):
        for is_multimodal in (False, True):
            with self.subTest(is_multimodal=is_multimodal):
                # GKD does not initialize the GRPO-specific is_multimodal attribute.
                trainer = object.__new__(RolloutTrainerMixin)
                trainer.args = SimpleNamespace(
                    per_device_train_batch_size=1,
                    vllm_max_num_seqs=None,
                    tuner_type='lora',
                    vllm_enable_lora=True,
                    lora_rank=8,
                    vllm_engine_kwargs=None,
                    vllm_enable_prefix_caching=False,
                    vllm_enforce_eager=True,
                    vllm_limit_mm_per_prompt=None,
                    sleep_level=1,
                    vllm_max_model_len=128,
                    vllm_disable_cascade_attn=False,
                    vllm_mm_processor_cache_gb=0,
                )
                trainer.model = SimpleNamespace(
                    model_dir='unused-model',
                    model_info=SimpleNamespace(is_moe_model=False, quant_method=None, torch_dtype='bfloat16'),
                    model_meta=SimpleNamespace(is_multimodal=is_multimodal, model_type='test-model'),
                )
                trainer.template = SimpleNamespace(processor=None)
                trainer.accelerator = SimpleNamespace(process_index=0)
                trainer.vllm_tensor_parallel_size = 1
                trainer.vllm_gpu_memory_utilization = 0.3
                trainer.vllm_version_ge_0_10_2 = True
                logger = Mock()
                self.assertFalse(hasattr(trainer, 'is_multimodal'))

                with patch('swift.infer_engine.GRPOVllmEngine') as engine_cls, \
                        patch('swift.rlhf_trainers.rollout_mixin.Swift.grpo_context', return_value=nullcontext()), \
                        patch('swift.rlhf_trainers.rollout_mixin.set_expandable_segments'), \
                        patch('swift.rlhf_trainers.rollout_mixin.patch_vllm_load_adapter') as patch_adapter, \
                        patch('swift.rlhf_trainers.rollout_mixin.logger', logger):
                    engine = trainer._prepare_vllm_engine()

                self.assertIs(engine, engine_cls.return_value)
                engine_cls.assert_called_once()
                self.assertTrue(engine_cls.call_args.kwargs['enable_lora'])
                self.assertEqual(engine_cls.call_args.kwargs['max_lora_rank'], 8)
                self.assertTrue(trainer.rollout_enable_lora)
                patch_adapter.assert_called_once_with()
                if is_multimodal:
                    logger.warning.assert_called_once()
                    self.assertIn('multimodal model', logger.warning.call_args.args[0])
                else:
                    logger.warning.assert_not_called()


if __name__ == '__main__':
    unittest.main()
