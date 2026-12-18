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

from swift.rlhf_trainers.rollout_mixin import RolloutTrainerMixin
from swift.rlhf_trainers.utils import FlattenedTensorBucket, patch_lora_merge, patch_lora_unmerge
from swift.rlhf_trainers.vllm_client import VLLMClient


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


class _FakeTensorLoRARequest:

    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)


class _TinyModel(nn.Module):

    def __init__(self, q_in=4, q_out=4, score_buffer=False):
        super().__init__()
        self.q_proj = nn.Linear(q_in, q_out, bias=False)
        self.k_proj = nn.Linear(q_out, q_out, bias=False)
        self.embed = nn.Linear(q_in, q_in, bias=False)
        self.score = nn.Linear(q_out, 2, bias=False)
        if score_buffer:
            self.score.register_buffer('scale', torch.tensor([1.0, 2.0]))

    def forward(self, x):
        return self.score(self.k_proj(self.q_proj(self.embed(x))))


class _WrappedBlockModel(nn.Module):

    def __init__(self):
        super().__init__()
        self.block = nn.Sequential()
        self.block.add_module('q_proj', nn.Linear(4, 4, bias=False))
        self.score = nn.Linear(4, 2, bias=False)

    def forward(self, x):
        return self.score(self.block.q_proj(x))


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
    )
    if parameter_groups is None:
        parameter_groups = [[name for name, _ in model.named_parameters()]]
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
    with patch('swift.rlhf_trainers.rollout_mixin.TensorLoRARequest', _FakeTensorLoRARequest), \
            patch('swift.rlhf_trainers.rollout_mixin.vllm_supports_lora_load_inplace', return_value=True):
        for _ in range(repeat):
            trainer._move_adapter_to_vllm()


class TestMoveAdapterToVllm(unittest.TestCase):

    def test_preserves_frozen_bf16_base_and_matches_legacy_payload(self):
        torch.manual_seed(127)
        base = _TinyModel().to(torch.bfloat16)
        with torch.no_grad():
            # Deterministic BF16 rounding counterexample: w=1, delta=1/256 -> (1+1/256)=1, 1-1/256=255/256.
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
        with patch.object(model, 'merge_adapter', side_effect=AssertionError('merge_adapter must not run')), \
                patch.object(model, 'unmerge_adapter', side_effect=AssertionError('unmerge_adapter must not run')):
            _sync_adapter(trainer, repeat=100)

        self.assertEqual(len(captured), 100)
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
        self.assertIs(trainable[0], model.base_model.model.q_proj.lora_A['default'].weight)

        for p, cp in zip(trainable, control_trainable):
            p.grad = torch.full_like(p, -0.5)
            cp.grad = torch.full_like(cp, -0.5)
        optimizer.step()
        control_optimizer.step()
        for p, cp in zip(trainable, control_trainable):
            self.assertTrue(torch.equal(p.data, cp.data))

    def test_colocate_lora_dtype_casts_lora_only_and_keeps_modules_to_save_native(self):
        base = _TinyModel().to(torch.bfloat16)
        base.score.to(torch.float32)
        model = get_peft_model(
            base,
            LoraConfig(r=2, lora_alpha=2, target_modules=['q_proj'], modules_to_save=['score']),
        )

        for configured_dtype, expected_lora_dtype in (
            (torch.float16, torch.float16),
            (torch.bfloat16, torch.bfloat16),
            ('bfloat16', torch.bfloat16),
            ('auto', torch.float32),
            (None, torch.float32),
        ):
            with self.subTest(lora_dtype=configured_dtype):
                trainer, captured = _build_trainer(model, lora_dtype=configured_dtype)
                _sync_adapter(trainer)
                tensors = captured[0].lora_tensors
                self.assertEqual(tensors['base_model.model.q_proj.lora_A.weight'].dtype, expected_lora_dtype)
                self.assertEqual(tensors['base_model.model.q_proj.lora_B.weight'].dtype, expected_lora_dtype)
                self.assertEqual(tensors['base_model.model.score.weight'].dtype, torch.float32)

    def test_zero3_gathers_only_adapter_params_and_handles_grouped_modules_to_save(self):
        base = _TinyModel(score_buffer=True).to(torch.bfloat16)
        base.score.to(torch.float32)
        model = get_peft_model(
            base,
            LoraConfig(r=2, lora_alpha=2, target_modules=['q_proj'], modules_to_save=['score']),
        )
        q_group = [n for n, _ in model.named_parameters() if 'q_proj' in n]
        embed_only_group = [n for n, _ in model.named_parameters() if 'embed' in n]
        score_group = [n for n, _ in model.named_parameters() if 'score' in n]

        gathered_batches = []
        trainer, captured = _build_trainer(model, parameter_groups=[q_group, embed_only_group, score_group])
        with patch('swift.rlhf_trainers.rollout_mixin.get_gather_if_zero3_context',
                   return_value=lambda params: (gathered_batches.append(list(params)), nullcontext())[1]), \
                patch('swift.rlhf_trainers.rollout_mixin.get_peft_model_state_dict',
                      wraps=get_peft_model_state_dict) as wrapped_export:
            _sync_adapter(trainer)

        self.assertEqual(len(gathered_batches), 2)
        gathered_ids = {id(p) for batch in gathered_batches for p in batch}
        expected_ids = {
            id(p)
            for name, p in model.named_parameters() if 'lora_' in name or '.modules_to_save.default.' in name
        }
        self.assertEqual(gathered_ids, expected_ids)
        wrapped_export.assert_called_once()
        self.assertIs(wrapped_export.call_args.kwargs.get('save_embedding_layers'), False)

        exported = captured[0].lora_tensors
        self.assertEqual(
            set(exported.keys()),
            {
                'base_model.model.q_proj.lora_A.weight',
                'base_model.model.q_proj.lora_B.weight',
                'base_model.model.score.weight',
                'base_model.model.score.scale',
            },
        )
        # Buffer snapshot must not alias live buffer.
        buf_before = exported['base_model.model.score.scale'].clone()
        model.base_model.model.score.modules_to_save['default'].scale.add_(9.0)
        self.assertTrue(torch.equal(exported['base_model.model.score.scale'], buf_before))

    def test_multi_adapter_active_fallback_and_checkpoint_wrapper(self):
        torch.manual_seed(11)
        base = _WrappedBlockModel()
        base.block.to(torch.bfloat16)
        base.score.to(torch.float32)
        base.block = checkpoint_wrapper(base.block)
        model = get_peft_model(
            base,
            LoraConfig(r=2, lora_alpha=2, target_modules=['q_proj'], modules_to_save=['score']),
            adapter_name='policy',
        )
        model.add_adapter('policy_ref', LoraConfig(r=2, lora_alpha=2, target_modules=['q_proj']))
        q_layer = model.base_model.model.block._checkpoint_wrapped_module.q_proj
        with torch.no_grad():
            q_layer.lora_B['policy'].weight.fill_(0.5)
            q_layer.lora_B['policy_ref'].weight.fill_(-0.25)

        raw_names = [n for n, _ in model.named_parameters()]
        self.assertTrue(any('_checkpoint_wrapped_module.' in n for n in raw_names))
        ref_only_group = [n for n in raw_names if 'policy_ref' in n]
        policy_group = [n for n in raw_names if 'policy_ref' not in n]

        for is_fsdp2 in (False, True):
            with self.subTest(is_fsdp2=is_fsdp2):
                trainer, captured = _build_trainer(
                    model,
                    is_fsdp2=is_fsdp2,
                    parameter_groups=[policy_group, ref_only_group],
                    model_adapter_name='policy',
                )
                _sync_adapter(trainer)
                exported = captured[0].lora_tensors
                self.assertEqual(
                    set(exported.keys()),
                    {
                        'base_model.model.block.q_proj.lora_A.weight',
                        'base_model.model.block.q_proj.lora_B.weight',
                        'base_model.model.score.weight',
                    },
                )
                self.assertTrue(
                    torch.equal(
                        exported['base_model.model.block.q_proj.lora_B.weight'],
                        q_layer.lora_B['policy'].weight.detach().to(torch.bfloat16),
                    ))
                self.assertEqual(exported['base_model.model.score.weight'].dtype, torch.float32)
                self.assertTrue(all('_checkpoint_wrapped_module.' not in k for k in exported))

        # When model_adapter_name is None, fall back to the active adapter.
        model.set_adapter('policy_ref')
        active_trainer, active_captured = _build_trainer(
            model, parameter_groups=[policy_group, ref_only_group], model_adapter_name=None)
        _sync_adapter(active_trainer)
        active_exported = active_captured[0].lora_tensors
        self.assertEqual(
            set(active_exported.keys()),
            {
                'base_model.model.block.q_proj.lora_A.weight',
                'base_model.model.block.q_proj.lora_B.weight',
            },
        )
        self.assertTrue(
            torch.equal(
                active_exported['base_model.model.block.q_proj.lora_B.weight'],
                q_layer.lora_B['policy_ref'].weight.detach().to(torch.bfloat16),
            ))

        # Adapter names starting with 'lora_' with modules_to_save must export only canonical score.weight
        # even on peft <= 0.20.0 where upstream get_peft_model_state_dict emits score.modules_to_save.weight too.
        lora_name_base = _TinyModel().to(torch.bfloat16)
        lora_name_base.score.to(torch.float32)
        lora_name_model = get_peft_model(
            lora_name_base,
            LoraConfig(r=2, lora_alpha=2, target_modules=['q_proj'], modules_to_save=['score']),
            adapter_name='lora_policy',
        )
        lora_name_trainer, lora_name_captured = _build_trainer(lora_name_model, model_adapter_name='lora_policy')
        _sync_adapter(lora_name_trainer)
        self.assertEqual(
            set(lora_name_captured[0].lora_tensors.keys()),
            {
                'base_model.model.q_proj.lora_A.weight',
                'base_model.model.q_proj.lora_B.weight',
                'base_model.model.score.weight',
            },
        )

    def test_server_mode_mixed_dtype_alignment_workers_and_empty_error(self):
        torch.manual_seed(19)
        # r=1 Linear(3, 4): BF16 lora_A (6 B) + lora_B (8 B) = 14 B (2 mod 4), followed by 4-byte aligned FP32 score.
        base = _TinyModel(q_in=3, q_out=4).to(torch.bfloat16)
        base.score.to(torch.float32)
        model = get_peft_model(
            base,
            LoraConfig(r=1, lora_alpha=1, target_modules=['q_proj'], modules_to_save=['score']),
        )

        trainer, captured = _build_trainer(
            model, vllm_mode='server', lora_dtype='bfloat16', enable_flattened_weight_sync=True)
        trainer._move_adapter_to_vllm()
        self.assertEqual(len(captured), 1)
        mode, peft_config, metadatas, flat_tensor = captured[0]
        self.assertEqual(mode, 'flattened')
        self.assertIs(peft_config, model.peft_config['default'])
        self.assertEqual(flat_tensor.numel(), 46)
        reconstructed = FlattenedTensorBucket(flattened_tensor=flat_tensor, metadata=metadatas).reconstruct_tensors()
        self.assertEqual(reconstructed['base_model.model.q_proj.lora_A.weight'].dtype, torch.bfloat16)
        self.assertEqual(reconstructed['base_model.model.score.weight'].dtype, torch.float32)
        self.assertTrue(
            torch.equal(
                reconstructed['base_model.model.score.weight'],
                model.base_model.model.score.modules_to_save['default'].weight.detach(),
            ))
        self.assertEqual(model.base_model.model.q_proj.lora_A['default'].weight.dtype, torch.float32)

        # Remote float32 or legacy server (lora_dtype=None) preserves FP32 wire precision (60 B).
        for remote_dtype in ('float32', None):
            with self.subTest(remote_dtype=remote_dtype):
                fp32_trainer, fp32_captured = _build_trainer(
                    model, vllm_mode='server', lora_dtype=remote_dtype, enable_flattened_weight_sync=True)
                fp32_trainer._move_adapter_to_vllm()
                _, _, fp32_meta, fp32_flat = fp32_captured[0]
                self.assertEqual(fp32_flat.numel(), 60)
                fp32_rec = FlattenedTensorBucket(flattened_tensor=fp32_flat, metadata=fp32_meta).reconstruct_tensors()
                self.assertEqual(fp32_rec['base_model.model.q_proj.lora_A.weight'].dtype, torch.float32)

        unflat_trainer, unflat_captured = _build_trainer(
            model, vllm_mode='server', lora_dtype='bfloat16', enable_flattened_weight_sync=False)
        unflat_trainer._move_adapter_to_vllm()
        self.assertEqual(unflat_captured[0][0], 'unflattened')
        self.assertEqual(set(unflat_captured[0][2].keys()), set(reconstructed.keys()))
        self.assertEqual(unflat_captured[0][2]['base_model.model.q_proj.lora_A.weight'].dtype, torch.bfloat16)
        self.assertEqual(unflat_captured[0][2]['base_model.model.score.weight'].dtype, torch.float32)

        # Non-main server rank joins ZeRO-3 gathers without sending.
        worker_gathers = []
        worker_trainer, worker_captured = _build_trainer(
            model, vllm_mode='server', enable_flattened_weight_sync=True, is_main_process=False)
        with patch(
                'swift.rlhf_trainers.rollout_mixin.get_gather_if_zero3_context',
                return_value=lambda params: (worker_gathers.append(list(params)), nullcontext())[1]):
            worker_trainer._move_adapter_to_vllm()
        self.assertEqual(len(worker_gathers), 1)
        self.assertTrue(worker_gathers[0])
        self.assertEqual(worker_captured, [])

        # Missing adapter or empty/partial parameter_groups must fail loudly before gathering or sending.
        q_only_group = [n for n, _ in model.named_parameters() if 'q_proj' in n]
        for bad_kwargs in (
                dict(model_adapter_name='missing_adapter'),
                dict(parameter_groups=[]),
                dict(parameter_groups=[[]]),
                dict(parameter_groups=[['nonexistent.param']]),
                dict(parameter_groups=[q_only_group]),
        ):
            with self.subTest(bad_kwargs=bad_kwargs):
                bad_gathers = []
                bad_trainer, bad_captured = _build_trainer(model, vllm_mode='server', **bad_kwargs)
                with patch(
                        'swift.rlhf_trainers.rollout_mixin.get_gather_if_zero3_context',
                        return_value=lambda params: (bad_gathers.append(list(params)), nullcontext())[1]):
                    with self.assertRaises(ValueError):
                        bad_trainer._move_adapter_to_vllm()
                self.assertEqual(bad_gathers, [])
                self.assertEqual(bad_captured, [])

    def test_server_get_engine_type_propagates_lora_dtype(self):
        from swift.pipelines.infer.rollout import SwiftRolloutDeploy, _get_engine_lora_dtype

        fp16_engine = SimpleNamespace(
            engine=SimpleNamespace(vllm_config=SimpleNamespace(lora_config=SimpleNamespace(lora_dtype=torch.float16))))
        self.assertEqual(_get_engine_lora_dtype(fp16_engine), 'float16')

        # End-to-end: worker ready (FP16) -> lifespan -> get_engine_type -> VLLMClient -> server export,
        # overriding the BF16 launch torch_dtype fallback on both flattened and per-tensor transports.
        parent_conn0, child_conn0 = Pipe()
        parent_conn1, child_conn1 = Pipe()
        deploy = object.__new__(SwiftRolloutDeploy)
        deploy.use_async_engine = False
        deploy.use_gym_env = False
        deploy.num_connections = 2
        deploy.connections = [parent_conn0, parent_conn1]
        deploy.processes = [SimpleNamespace(is_alive=lambda: False, join=lambda timeout=None: None)] * 2
        deploy.lora_dtype = None
        deploy.args = SimpleNamespace(
            multi_turn_scheduler=None,
            vllm_enable_lora=True,
            vllm_engine_kwargs=None,
            torch_dtype=torch.bfloat16,
            max_length=2048,
            truncation_strategy='delete',
        )
        child_conn0.send({'status': 'ready', 'lora_dtype': _get_engine_lora_dtype(fp16_engine)})
        child_conn1.send({'status': 'ready', 'lora_dtype': _get_engine_lora_dtype(fp16_engine)})

        async def _run_lifespan_and_query():
            async with deploy.lifespan(None):
                return await deploy.get_engine_type()

        try:
            engine_info = asyncio.run(_run_lifespan_and_query())
        finally:
            for conn in (parent_conn0, child_conn0, parent_conn1, child_conn1):
                conn.close()
        self.assertEqual(engine_info['lora_dtype'], 'float16')

        client = object.__new__(VLLMClient)
        client.base_urls = ['http://127.0.0.1:8000']
        client.sessions = [
            SimpleNamespace(post=lambda _url, p=engine_info: SimpleNamespace(status_code=200, json=lambda: p))
        ]
        client.get_engine_type()
        self.assertEqual(client.lora_dtype, 'float16')

        base = _TinyModel().to(torch.bfloat16)
        base.score.to(torch.float32)
        model = get_peft_model(
            base,
            LoraConfig(r=2, lora_alpha=2, target_modules=['q_proj'], modules_to_save=['score']),
        )
        for use_flatten in (True, False):
            with self.subTest(use_flatten=use_flatten):
                sent = []
                client.update_adapter_flattened_param = lambda cfg, metas, flat: sent.append(('flattened', metas, flat))
                client.update_adapter_param = lambda cfg, params: sent.append(('unflattened', params))
                trainer, _ = _build_trainer(model, vllm_mode='server', enable_flattened_weight_sync=use_flatten)
                trainer.vllm_client = client
                trainer._move_adapter_to_vllm()
                self.assertEqual(len(sent), 1)
                if use_flatten:
                    _, metas, flat = sent[0]
                    exported = FlattenedTensorBucket(flattened_tensor=flat, metadata=metas).reconstruct_tensors()
                else:
                    exported = sent[0][1]
                self.assertEqual(exported['base_model.model.q_proj.lora_A.weight'].dtype, torch.float16)
                self.assertEqual(exported['base_model.model.q_proj.lora_B.weight'].dtype, torch.float16)
                self.assertEqual(exported['base_model.model.score.weight'].dtype, torch.float32)

        # Conflicting worker lora_dtype values fail fast and terminate live workers during lifespan startup.
        class _FakeWorkerProcess:

            def __init__(self):
                self.alive = True
                self.terminated = False
                self.joined = False

            def is_alive(self):
                return self.alive

            def terminate(self):
                self.terminated = True
                self.alive = False

            def join(self, timeout=None):
                self.joined = True

        bad_p0, bad_c0 = Pipe()
        bad_p1, bad_c1 = Pipe()
        fake_workers = [_FakeWorkerProcess(), _FakeWorkerProcess()]
        deploy.connections = [bad_p0, bad_p1]
        deploy.processes = fake_workers
        deploy.lora_dtype = None
        bad_c0.send({'status': 'ready', 'lora_dtype': 'float16'})
        bad_c1.send({'status': 'ready', 'lora_dtype': 'bfloat16'})
        try:
            with self.assertRaisesRegex(RuntimeError, 'Inconsistent worker lora_dtype'):
                asyncio.run(_run_lifespan_and_query())
        finally:
            for conn in (bad_p0, bad_c0, bad_p1, bad_c1):
                conn.close()
        self.assertTrue(all(w.terminated and w.joined for w in fake_workers))

        # Multi-server VLLMClient validates lora_dtype consistency across all servers.
        multi_ok = object.__new__(VLLMClient)
        multi_ok.base_urls = ['http://127.0.0.1:8000', 'http://127.0.0.1:8001']
        multi_ok.sessions = [
            SimpleNamespace(post=lambda _url, p=engine_info: SimpleNamespace(status_code=200, json=lambda: p)),
            SimpleNamespace(post=lambda _url, p=engine_info: SimpleNamespace(status_code=200, json=lambda: p)),
        ]
        multi_ok.get_engine_type()
        self.assertEqual(multi_ok.lora_dtype, 'float16')

        bf16_info = dict(engine_info, lora_dtype='bfloat16')
        multi_bad = object.__new__(VLLMClient)
        multi_bad.base_urls = ['http://127.0.0.1:8000', 'http://127.0.0.1:8001']
        multi_bad.sessions = [
            SimpleNamespace(post=lambda _url, p=engine_info: SimpleNamespace(status_code=200, json=lambda: p)),
            SimpleNamespace(post=lambda _url, p=bf16_info: SimpleNamespace(status_code=200, json=lambda: p)),
        ]
        with self.assertRaisesRegex(RuntimeError, 'Inconsistent server lora_dtype'):
            multi_bad.get_engine_type()

        # Fallback before lifespan sets self.lora_dtype: explicit vllm_engine_kwargs -> torch_dtype -> None.
        deploy.lora_dtype = None
        deploy.args.vllm_engine_kwargs = {'lora_dtype': 'float32'}
        self.assertEqual(asyncio.run(deploy.get_engine_type())['lora_dtype'], 'float32')
        deploy.args.vllm_engine_kwargs = {'lora_dtype': 'auto'}
        self.assertEqual(asyncio.run(deploy.get_engine_type())['lora_dtype'], 'bfloat16')
        deploy.args.vllm_enable_lora = False
        self.assertIsNone(asyncio.run(deploy.get_engine_type())['lora_dtype'])

        # Older rollout servers omitting lora_dtype leave client.lora_dtype as None.
        legacy_client = object.__new__(VLLMClient)
        legacy_client.base_urls = ['http://127.0.0.1:8000']
        legacy_client.sessions = [
            SimpleNamespace(post=lambda _url: SimpleNamespace(
                status_code=200, json=lambda: {
                    'engine_type': 'LLMEngine',
                    'enable_lora': True
                }))
        ]
        legacy_client.get_engine_type()
        self.assertIsNone(legacy_client.lora_dtype)

    def test_older_peft_compat_and_integrity_checks(self):
        # peft 0.15.0 ModulesToSaveWrapper returns live tensors instead of looking up state_dict.
        base = _TinyModel().to(torch.bfloat16)
        base.score.to(torch.float32)
        model = get_peft_model(
            base,
            LoraConfig(r=2, lora_alpha=2, target_modules=['q_proj'], modules_to_save=['score']),
        )

        def fake_peft_0150(_model, state_dict=None, adapter_name='default', save_embedding_layers=False):
            return {
                'base_model.model.q_proj.lora_A.weight': state_dict['base_model.model.q_proj.lora_A.default.weight'],
                'base_model.model.q_proj.lora_B.weight': state_dict['base_model.model.q_proj.lora_B.default.weight'],
                'base_model.model.score.weight': model.base_model.model.score.modules_to_save[adapter_name].weight,
            }

        gathered_batches = []
        trainer, captured = _build_trainer(model, lora_dtype=torch.bfloat16)
        with patch('swift.rlhf_trainers.rollout_mixin.get_peft_model_state_dict', side_effect=fake_peft_0150), \
                patch('swift.rlhf_trainers.rollout_mixin.get_gather_if_zero3_context',
                      return_value=lambda params: (gathered_batches.append(list(params)), nullcontext())[1]):
            _sync_adapter(trainer)

        score_param = model.base_model.model.score.modules_to_save['default'].weight
        self.assertIn(id(score_param), {id(p) for batch in gathered_batches for p in batch})
        self.assertEqual(captured[0].lora_tensors['base_model.model.score.weight'].dtype, torch.float32)
        self.assertEqual(captured[0].lora_tensors['base_model.model.q_proj.lora_A.weight'].dtype, torch.bfloat16)

        # peft <=0.19.1 matches `adapter_name in k`; excluding unwanted adapters prevents prefix leakage.
        prefix_model = get_peft_model(
            _TinyModel().to(torch.bfloat16),
            LoraConfig(r=2, lora_alpha=2, target_modules=['q_proj']),
            adapter_name='policy',
        )
        prefix_model.add_adapter('policy_ref', LoraConfig(r=2, lora_alpha=2, target_modules=['q_proj']))

        def fake_peft_019(_model, state_dict=None, adapter_name='default', save_embedding_layers=False):
            return {
                k.replace(f'.{adapter_name}.', '.'): v
                for k, v in state_dict.items() if 'lora_' in k and adapter_name in k
            }

        prefix_trainer, prefix_captured = _build_trainer(prefix_model, model_adapter_name='policy')
        with patch('swift.rlhf_trainers.rollout_mixin.get_peft_model_state_dict', side_effect=fake_peft_019):
            _sync_adapter(prefix_trainer)
        self.assertEqual(
            set(prefix_captured[0].lora_tensors.keys()),
            {'base_model.model.q_proj.lora_A.weight', 'base_model.model.q_proj.lora_B.weight'},
        )

        # peft 0.21.1-0.21.2 matches checkpoint-wrapped module prefixes without raising KeyError
        # (silently dropping clean keys), while peft <=0.20 matches both wrapped and clean keys.
        wrapped_base = _WrappedBlockModel()
        wrapped_base.block.q_proj.to(torch.bfloat16)
        wrapped_base.score.to(torch.float32)
        wrapped_base.block = checkpoint_wrapper(wrapped_base.block)
        wrapped_model = get_peft_model(
            wrapped_base,
            LoraConfig(r=2, lora_alpha=2, target_modules=['q_proj'], modules_to_save=['score']),
        )
        wrapped_a = 'base_model.model.block._checkpoint_wrapped_module.q_proj.lora_A.default.weight'
        wrapped_b = 'base_model.model.block._checkpoint_wrapped_module.q_proj.lora_B.default.weight'
        clean_a = 'base_model.model.block.q_proj.lora_A.default.weight'
        clean_b = 'base_model.model.block.q_proj.lora_B.default.weight'
        score_key = 'base_model.model.score.modules_to_save.default.weight'

        def fake_peft_0212(_model, state_dict=None, adapter_name='default', save_embedding_layers=False):
            out = {}
            for k in (wrapped_a, wrapped_b):
                if k in state_dict:
                    out[k.replace(f'.{adapter_name}.', '.')] = state_dict[k]
            out['base_model.model.score.weight'] = state_dict[score_key]
            return out

        def fake_peft_020_dup(_model, state_dict=None, adapter_name='default', save_embedding_layers=False):
            out = fake_peft_0212(_model, state_dict, adapter_name, save_embedding_layers)
            out['base_model.model.block.q_proj.lora_A.weight'] = state_dict[clean_a]
            out['base_model.model.block.q_proj.lora_B.weight'] = state_dict[clean_b]
            return out

        for label, fake_fn in (('peft_0212', fake_peft_0212), ('peft_020_dup', fake_peft_020_dup)):
            with self.subTest(compat=label):
                wrapped_trainer, wrapped_captured = _build_trainer(wrapped_model, lora_dtype=torch.bfloat16)
                with patch('swift.rlhf_trainers.rollout_mixin.get_peft_model_state_dict', side_effect=fake_fn) as m:
                    _sync_adapter(wrapped_trainer)
                m.assert_called_once()
                self.assertEqual(
                    set(wrapped_captured[0].lora_tensors.keys()),
                    {
                        'base_model.model.block.q_proj.lora_A.weight',
                        'base_model.model.block.q_proj.lora_B.weight',
                        'base_model.model.score.weight',
                    },
                )
                self.assertEqual(wrapped_captured[0].lora_tensors['base_model.model.score.weight'].dtype, torch.float32)

        # Silent partial drop (e.g. score exported while wrapped LoRA omitted) and key collisions must fail fast.
        def fake_partial_drop(_model, state_dict=None, adapter_name='default', save_embedding_layers=False):
            return {'base_model.model.score.weight': state_dict[score_key]}

        def fake_collision(_model, state_dict=None, adapter_name='default', save_embedding_layers=False):
            return {
                'base_model.model.block._checkpoint_wrapped_module.q_proj.lora_A.weight': state_dict[wrapped_a],
                'base_model.model.block.q_proj.lora_A.weight': state_dict[clean_b],
                'base_model.model.block.q_proj.lora_B.weight': state_dict[clean_b],
                'base_model.model.score.weight': state_dict[score_key],
            }

        for label, bad_fn, err_re in (
            ('partial_drop', fake_partial_drop, 'missed expected parameters'),
            ('collision', fake_collision, 'Conflicting sources'),
        ):
            with self.subTest(integrity=label):
                bad_gathers = []
                bad_trainer, bad_captured = _build_trainer(wrapped_model, lora_dtype=torch.bfloat16)
                with patch('swift.rlhf_trainers.rollout_mixin.get_peft_model_state_dict', side_effect=bad_fn), \
                        patch('swift.rlhf_trainers.rollout_mixin.get_gather_if_zero3_context',
                              return_value=lambda params: (bad_gathers.append(list(params)), nullcontext())[1]):
                    with self.assertRaisesRegex(ValueError, err_re):
                        _sync_adapter(bad_trainer)
                self.assertEqual(bad_gathers, [])
                self.assertEqual(bad_captured, [])

    def test_fsdp2_dtensor_buffers_workers_and_failure_read_only(self):
        base = _TinyModel(score_buffer=True).to(torch.bfloat16)
        base.score.to(torch.float32)
        model = get_peft_model(
            base,
            LoraConfig(r=2, lora_alpha=2, target_modules=['q_proj'], modules_to_save=['score']),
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
        for name, buf in model.named_buffers():
            fake_sd[name] = buf
        fsdp_trainer, fsdp_captured = _build_trainer(model, is_fsdp2=True)
        with patch.object(model, 'state_dict', return_value=fake_sd), \
                patch('swift.rlhf_trainers.rollout_mixin.get_current_device', return_value=torch.device('cpu')):
            _sync_adapter(fsdp_trainer)

        full_tensor_names = [ev[1] for ev in events if ev[0] == 'full_tensor']
        self.assertEqual([ev[1] for ev in events if ev[0] == 'to'], full_tensor_names)
        self.assertEqual(
            set(full_tensor_names),
            {
                'base_model.model.q_proj.lora_A.default.weight',
                'base_model.model.q_proj.lora_B.default.weight',
                'base_model.model.score.modules_to_save.default.weight',
            },
        )
        exported = fsdp_captured[0].lora_tensors
        self.assertTrue(all(t.is_cpu for t in exported.values()))
        # Live CPU buffer in FSDP2 state_dict must not alias exported snapshot.
        buf_before = exported['base_model.model.score.scale'].clone()
        model.base_model.model.score.modules_to_save['default'].scale.add_(7.0)
        self.assertTrue(torch.equal(exported['base_model.model.score.scale'], buf_before))

        # Non-main FSDP2 server rank joins full_tensor() collectives without sending.
        events.clear()
        worker_fsdp, worker_captured = _build_trainer(model, vllm_mode='server', is_fsdp2=True, is_main_process=False)
        with patch.object(model, 'state_dict', return_value=fake_sd), \
                patch('swift.rlhf_trainers.rollout_mixin.get_current_device', return_value=torch.device('cpu')):
            worker_fsdp._move_adapter_to_vllm()
        self.assertEqual([ev[1] for ev in events if ev[0] == 'full_tensor'], full_tensor_names)
        self.assertEqual(worker_captured, [])

        # Engine failure propagates while leaving frozen base and live FP32 params intact.
        base_before = model.base_model.model.q_proj.base_layer.weight.clone()
        lora_a = model.base_model.model.q_proj.lora_A['default'].weight
        fail_trainer, _ = _build_trainer(model)
        fail_trainer.engine.engine.add_lora = Mock(side_effect=RuntimeError('add_lora boom'))
        with self.assertRaisesRegex(RuntimeError, 'add_lora boom'):
            _sync_adapter(fail_trainer)
        self.assertTrue(torch.equal(model.base_model.model.q_proj.base_layer.weight, base_before))
        self.assertEqual(lora_a.dtype, torch.float32)
        self.assertFalse(model.base_model.model.q_proj.merged)


if __name__ == '__main__':
    unittest.main()
