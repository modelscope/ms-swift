import asyncio
import copy
import torch
import torch.nn as nn
import unittest
from contextlib import nullcontext
from multiprocessing import Pipe
from peft import LoraConfig, get_peft_model
from peft.utils.save_and_load import get_peft_model_state_dict
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
from types import SimpleNamespace
from unittest.mock import Mock, patch

from swift.pipelines.infer.rollout import SwiftRolloutDeploy, _get_engine_lora_dtype
from swift.rlhf_trainers.rollout_mixin import RolloutTrainerMixin
from swift.rlhf_trainers.utils import FlattenedTensorBucket, patch_lora_merge, patch_lora_unmerge
from swift.rlhf_trainers.vllm_client import VLLMClient
from swift.utils import is_vllm_available


class TestRolloutVllmLora(unittest.TestCase):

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

                with patch('swift.infer_engine.GRPOVllmEngine') as engine_cls, patch(
                        'swift.rlhf_trainers.rollout_mixin.Swift.grpo_context', return_value=nullcontext()), patch(
                            'swift.rlhf_trainers.rollout_mixin.set_expandable_segments'), patch(
                                'swift.rlhf_trainers.rollout_mixin.patch_vllm_load_adapter') as patch_adapter, patch(
                                    'swift.rlhf_trainers.rollout_mixin.logger', logger):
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


class _FakeTensorLoRARequest:

    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)


class _TinyModel(nn.Module):

    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(16, 4)
        self.q_proj = nn.Linear(4, 4, bias=False)
        self.k_proj = nn.Linear(4, 4, bias=False)
        self.lm_head = nn.Linear(4, 16, bias=False)

    def forward(self, x):
        return self.lm_head(self.k_proj(self.q_proj(self.embed(x))))


class _WrappedBlockModel(nn.Module):

    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(16, 4)
        self.block = nn.Sequential()
        self.block.add_module('q_proj', nn.Linear(4, 4, bias=False))

    def forward(self, x):
        return self.block(self.embed(x))


def _build_trainer(model,
                   *,
                   vllm_mode='colocate',
                   is_fsdp2=False,
                   parameter_groups=None,
                   lora_dtype=torch.bfloat16,
                   enable_flattened_weight_sync=True,
                   is_main_process=True,
                   model_adapter_name=None):
    trainer = object.__new__(RolloutTrainerMixin)
    trainer.model = model
    trainer.vllm_mode = vllm_mode
    trainer._is_fsdp2 = is_fsdp2
    trainer.model_adapter_name = model_adapter_name
    trainer.args = SimpleNamespace(enable_flattened_weight_sync=enable_flattened_weight_sync)
    trainer.accelerator = SimpleNamespace(
        is_main_process=is_main_process,
        state=SimpleNamespace(deepspeed_plugin=None),
        unwrap_model=lambda m: getattr(m, '_orig_mod', m),
    )
    unwrapped = trainer.accelerator.unwrap_model(model)
    if parameter_groups is None:
        parameter_groups = [[name for name, _ in unwrapped.named_parameters()]]
    trainer.parameter_groups = parameter_groups

    captured = []
    if vllm_mode == 'colocate':
        engine_obj = SimpleNamespace(add_lora=captured.append)
        if lora_dtype is not None:
            engine_obj.vllm_config = SimpleNamespace(lora_config=SimpleNamespace(lora_dtype=lora_dtype))
        trainer.engine = SimpleNamespace(engine=engine_obj)
    else:
        trainer.vllm_client = SimpleNamespace(
            lora_dtype=lora_dtype,
            update_adapter_flattened_param=lambda peft_config, metadatas, flat: captured.append(
                ('flattened', peft_config, metadatas, flat)),
            update_adapter_param=lambda peft_config, params: captured.append(('unflattened', peft_config, params)),
        )
    return trainer, captured


def _sync_adapter(trainer, repeat: int = 1):
    with patch('swift.rlhf_trainers.rollout_mixin.TensorLoRARequest', _FakeTensorLoRARequest), patch(
            'swift.rlhf_trainers.rollout_mixin.vllm_supports_lora_load_inplace', return_value=True):
        for _ in range(repeat):
            trainer._move_adapter_to_vllm()


class TestMoveAdapterToVllm(unittest.TestCase):

    def test_preserves_frozen_bf16_base_and_matches_legacy_payload(self):
        torch.manual_seed(127)
        base = _TinyModel().to(torch.bfloat16)
        with torch.no_grad():
            base.q_proj.weight.fill_(1.0)
        model = get_peft_model(base, LoraConfig(r=1, lora_alpha=1, target_modules=['q_proj', 'k_proj']))
        q_layer = model.base_model.model.q_proj
        k_layer = model.base_model.model.k_proj
        with torch.no_grad():
            q_layer.lora_A['default'].weight.fill_(1.0 / 16.0)
            q_layer.lora_B['default'].weight.fill_(1.0 / 16.0)
            k_layer.lora_A['default'].weight.normal_()
            k_layer.lora_B['default'].weight.normal_()

        legacy_model = copy.deepcopy(model)
        q_before = q_layer.base_layer.weight.clone()
        k_before = k_layer.base_layer.weight.clone()

        with torch.no_grad():
            legacy_group = [name for name, _ in legacy_model.named_parameters()]
            with patch_lora_merge(legacy_model, legacy_group):
                legacy_model.merge_adapter()
                legacy_payload = {
                    name: tensor.detach().clone()
                    for name, tensor in get_peft_model_state_dict(
                        legacy_model, dict(legacy_model.named_parameters()), save_embedding_layers=False).items()
                }
                with patch_lora_unmerge(legacy_model):
                    legacy_model.unmerge_adapter()
        self.assertGreater(legacy_model.base_model.model.q_proj.base_layer.weight.ne(q_before).sum().item(), 0)

        trainer, captured = _build_trainer(model)
        with patch.object(
                model, 'merge_adapter', side_effect=AssertionError('merge_adapter must not run')), patch.object(
                    model, 'unmerge_adapter', side_effect=AssertionError('unmerge_adapter must not run')):
            _sync_adapter(trainer, repeat=50)

        self.assertEqual(len(captured), 50)
        self.assertTrue(torch.equal(q_layer.base_layer.weight, q_before))
        self.assertTrue(torch.equal(k_layer.base_layer.weight, k_before))
        self.assertFalse(q_layer.merged)

        exported = captured[0].lora_tensors
        self.assertEqual(list(exported.keys()), list(legacy_payload.keys()))
        for key, expected in legacy_payload.items():
            actual = exported[key]
            self.assertEqual((actual.dtype, actual.shape), (expected.dtype, expected.shape))
            self.assertTrue(actual.is_cpu and actual.is_contiguous())
            self.assertTrue(torch.equal(actual, expected))

        if is_vllm_available():
            from vllm.config.lora import LoRAConfig as VllmLoRAConfig
            from vllm.lora.peft_helper import PEFTHelper
            from vllm.lora.utils import parse_fine_tuned_lora_name

            PEFTHelper.from_dict(captured[0].peft_config).validate_legal(VllmLoRAConfig(max_lora_rank=8))
            for key in exported:
                module_name, _ = parse_fine_tuned_lora_name(key)
                self.assertTrue(module_name)

        # Exported snapshots must not alias live parameters even when dtypes match.
        bf16_model = get_peft_model(
            _TinyModel().to(torch.bfloat16),
            LoraConfig(r=1, lora_alpha=1, target_modules=['q_proj']),
            autocast_adapter_dtype=False,
        )
        bf16_trainer, bf16_captured = _build_trainer(bf16_model)
        _sync_adapter(bf16_trainer)
        snap_key = 'base_model.model.q_proj.lora_A.weight'
        snap_before = bf16_captured[0].lora_tensors[snap_key].clone()
        with torch.no_grad():
            bf16_model.base_model.model.q_proj.lora_A['default'].weight.add_(5.0)
        self.assertTrue(torch.equal(bf16_captured[0].lora_tensors[snap_key], snap_before))

    def test_preserves_fp32_param_and_adamw_continuation(self):
        torch.manual_seed(7)
        model = get_peft_model(
            _TinyModel().to(torch.bfloat16),
            LoraConfig(r=2, lora_alpha=4, target_modules=['q_proj']),
        )
        control_model = copy.deepcopy(model)
        trainable = [p for p in model.parameters() if p.requires_grad]
        control_trainable = [p for p in control_model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=1e-3, foreach=True)
        control_optimizer = torch.optim.AdamW(control_trainable, lr=1e-3, foreach=True)

        for p, cp in zip(trainable, control_trainable):
            p.grad = torch.full_like(p, 0.25)
            cp.grad = torch.full_like(cp, 0.25)
        optimizer.step()
        optimizer.zero_grad()
        control_optimizer.step()
        control_optimizer.zero_grad()

        trainer, _ = _build_trainer(model)
        _sync_adapter(trainer)

        for p in trainable:
            self.assertEqual(p.dtype, torch.float32)
            self.assertEqual(optimizer.state[p]['exp_avg'].dtype, torch.float32)

        for p, cp in zip(trainable, control_trainable):
            p.grad = torch.full_like(p, -0.5)
            cp.grad = torch.full_like(cp, -0.5)
        optimizer.step()
        control_optimizer.step()
        for p, cp in zip(trainable, control_trainable):
            self.assertTrue(torch.equal(p.data, cp.data))

    def test_zero3_gathers_only_adapter_params_by_group(self):
        model = get_peft_model(
            _TinyModel().to(torch.bfloat16),
            LoraConfig(r=2, lora_alpha=2, target_modules=['q_proj', 'k_proj']),
        )
        q_group = [n for n, _ in model.named_parameters() if 'q_proj' in n]
        embed_only_group = [n for n, _ in model.named_parameters() if 'embed' in n]
        k_group = [n for n, _ in model.named_parameters() if 'k_proj' in n]

        gathered_batches = []
        trainer, captured = _build_trainer(model, parameter_groups=[q_group, embed_only_group, k_group])
        with patch(
                'swift.rlhf_trainers.rollout_mixin.get_gather_if_zero3_context',
                return_value=lambda params: (gathered_batches.append(list(params)), nullcontext())[1]):
            _sync_adapter(trainer)

        self.assertEqual(len(gathered_batches), 2)
        gathered_ids = {id(p) for batch in gathered_batches for p in batch}
        expected_ids = {id(p) for name, p in model.named_parameters() if 'lora_' in name}
        self.assertEqual(gathered_ids, expected_ids)
        self.assertEqual(
            set(captured[0].lora_tensors.keys()),
            {
                'base_model.model.q_proj.lora_A.weight',
                'base_model.model.q_proj.lora_B.weight',
                'base_model.model.k_proj.lora_A.weight',
                'base_model.model.k_proj.lora_B.weight',
            },
        )

        # Partial parameter_groups still export remaining adapter entries in a trailing batch.
        partial_trainer, partial_captured = _build_trainer(model, parameter_groups=[q_group])
        _sync_adapter(partial_trainer)
        self.assertEqual(set(partial_captured[0].lora_tensors.keys()), set(captured[0].lora_tensors.keys()))

    def test_fsdp2_cpu_dtensor_and_server_worker_collectives(self):
        model = get_peft_model(
            _TinyModel().to(torch.bfloat16),
            LoraConfig(r=2, lora_alpha=2, target_modules=['q_proj']),
        )
        events = []

        class _FakeCpuDTensor:

            def __init__(self, tensor, name, on_cpu=True):
                self._tensor = tensor
                self._name = name
                self.is_cpu = on_cpu

            def to(self, device):
                events.append(('to', self._name, device))
                return _FakeCpuDTensor(self._tensor, self._name, on_cpu=False)

            def full_tensor(self):
                if self.is_cpu:
                    raise AssertionError('full_tensor called on CPU DTensor before moving to device')
                events.append(('full_tensor', self._name))
                return self._tensor.clone()

        fake_sd = {name: _FakeCpuDTensor(param.detach(), name) for name, param in model.named_parameters()}
        fsdp_trainer, fsdp_captured = _build_trainer(model, is_fsdp2=True)
        with patch.object(
                model, 'state_dict', return_value=fake_sd), patch(
                    'swift.rlhf_trainers.rollout_mixin.get_current_device', return_value=torch.device('cpu')):
            _sync_adapter(fsdp_trainer)

        full_tensor_names = [ev[1] for ev in events if ev[0] == 'full_tensor']
        self.assertEqual([ev[1] for ev in events if ev[0] == 'to'], full_tensor_names)
        self.assertEqual(
            set(full_tensor_names),
            {
                'base_model.model.q_proj.lora_A.default.weight',
                'base_model.model.q_proj.lora_B.default.weight',
            },
        )
        self.assertTrue(all(t.is_cpu for t in fsdp_captured[0].lora_tensors.values()))

        # Non-main FSDP2 and ZeRO-3 server ranks execute collectives without sending.
        events.clear()
        worker_fsdp, worker_captured = _build_trainer(model, vllm_mode='server', is_fsdp2=True, is_main_process=False)
        with patch.object(
                model, 'state_dict', return_value=fake_sd), patch(
                    'swift.rlhf_trainers.rollout_mixin.get_current_device', return_value=torch.device('cpu')):
            worker_fsdp._move_adapter_to_vllm()
        self.assertEqual([ev[1] for ev in events if ev[0] == 'full_tensor'], full_tensor_names)
        self.assertEqual(worker_captured, [])

        zero3_batches = []
        worker_zero3, zero3_captured = _build_trainer(model, vllm_mode='server', is_fsdp2=False, is_main_process=False)
        with patch(
                'swift.rlhf_trainers.rollout_mixin.get_gather_if_zero3_context',
                return_value=lambda params: (zero3_batches.append(list(params)), nullcontext())[1]):
            worker_zero3._move_adapter_to_vllm()
        self.assertEqual(len(zero3_batches), 1)
        self.assertEqual(zero3_captured, [])

    def test_multi_adapter_checkpoint_wrapper_and_compiled_model(self):
        torch.manual_seed(11)
        base = _WrappedBlockModel().to(torch.bfloat16)
        base.block = checkpoint_wrapper(base.block)
        model = get_peft_model(
            base,
            LoraConfig(r=2, lora_alpha=2, target_modules=['embed', 'q_proj']),
            adapter_name='policy',
        )
        model.add_adapter('policy_ref', LoraConfig(r=2, lora_alpha=2, target_modules=['embed', 'q_proj']))
        q_layer = model.base_model.model.block._checkpoint_wrapped_module.q_proj
        with torch.no_grad():
            q_layer.lora_B['policy'].weight.fill_(0.5)
            q_layer.lora_B['policy_ref'].weight.fill_(-0.25)

        compiled_wrapper = nn.Module()
        compiled_wrapper._orig_mod = model
        expected_keys = {
            'base_model.model.embed.lora_embedding_A',
            'base_model.model.embed.lora_embedding_B',
            'base_model.model.block.q_proj.lora_A.weight',
            'base_model.model.block.q_proj.lora_B.weight',
        }

        for is_fsdp2 in (False, True):
            with self.subTest(is_fsdp2=is_fsdp2):
                trainer, captured = _build_trainer(
                    compiled_wrapper,
                    is_fsdp2=is_fsdp2,
                    model_adapter_name='policy',
                )
                _sync_adapter(trainer)
                exported = captured[0].lora_tensors
                self.assertEqual(set(exported.keys()), expected_keys)
                self.assertTrue(
                    torch.equal(
                        exported['base_model.model.block.q_proj.lora_B.weight'],
                        q_layer.lora_B['policy'].weight.detach().to(torch.bfloat16),
                    ))

        model.set_adapter('policy_ref')
        active_trainer, active_captured = _build_trainer(compiled_wrapper, model_adapter_name=None)
        _sync_adapter(active_trainer)
        self.assertTrue(
            torch.equal(
                active_captured[0].lora_tensors['base_model.model.block.q_proj.lora_B.weight'],
                q_layer.lora_B['policy_ref'].weight.detach().to(torch.bfloat16),
            ))

    def test_lora_dtype_negotiation_colocate_and_server(self):
        model = get_peft_model(
            _TinyModel().to(torch.bfloat16),
            LoraConfig(r=2, lora_alpha=2, target_modules=['q_proj']),
        )
        for configured_dtype, expected_dtype in (
            (torch.float16, torch.float16),
            ('bfloat16', torch.bfloat16),
            ('auto', torch.float32),
            (None, torch.float32),
        ):
            with self.subTest(lora_dtype=configured_dtype):
                trainer, captured = _build_trainer(model, lora_dtype=configured_dtype)
                _sync_adapter(trainer)
                self.assertEqual(captured[0].lora_tensors['base_model.model.q_proj.lora_A.weight'].dtype,
                                 expected_dtype)

        fake_engine = SimpleNamespace(
            engine=SimpleNamespace(vllm_config=SimpleNamespace(lora_config=SimpleNamespace(lora_dtype=torch.float16))))
        self.assertEqual(_get_engine_lora_dtype(fake_engine), 'float16')

        parent_conn, child_conn = Pipe()
        deploy = object.__new__(SwiftRolloutDeploy)
        deploy.num_connections = 1
        deploy.connections = [parent_conn]
        deploy.processes = [SimpleNamespace(is_alive=lambda: False, join=lambda timeout=None: None)]
        deploy.lora_dtype = None
        deploy.use_async_engine = False
        deploy.use_gym_env = False
        deploy.args = SimpleNamespace(
            multi_turn_scheduler=None,
            vllm_enable_lora=True,
            vllm_engine_kwargs={'lora_dtype': 'auto'},
            torch_dtype=torch.bfloat16,
            max_length=512,
            truncation_strategy='right',
        )

        async def _query_deploy():
            async with deploy.lifespan(None):
                return await deploy.get_engine_type()

        child_conn.send({'status': 'ready', 'lora_dtype': _get_engine_lora_dtype(fake_engine)})
        try:
            engine_info = asyncio.run(_query_deploy())
        finally:
            parent_conn.close()
            child_conn.close()
        self.assertEqual(engine_info['lora_dtype'], 'float16')

        client = object.__new__(VLLMClient)
        client.base_urls = ['http://127.0.0.1:8000']
        client.sessions = [
            SimpleNamespace(post=lambda _url: SimpleNamespace(status_code=200, json=lambda: engine_info))
        ]
        client.get_engine_type()
        self.assertEqual(client.lora_dtype, 'float16')

        for flatten in (True, False):
            with self.subTest(flatten=flatten):
                srv_trainer, sent = _build_trainer(
                    model,
                    vllm_mode='server',
                    lora_dtype=client.lora_dtype,
                    enable_flattened_weight_sync=flatten,
                )
                srv_trainer._move_adapter_to_vllm()
                if flatten:
                    _, _, metadatas, flat = sent[0]
                    exported = FlattenedTensorBucket(metadata=metadatas, flattened_tensor=flat).reconstruct_tensors()
                else:
                    _, _, exported = sent[0]
                self.assertEqual(exported['base_model.model.q_proj.lora_A.weight'].dtype, torch.float16)
                self.assertEqual(exported['base_model.model.q_proj.lora_B.weight'].dtype, torch.float16)


if __name__ == '__main__':
    unittest.main()
