# Copyright (c) ModelScope Contributors. All rights reserved.
import numpy as np
import os
import random
import tempfile
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import types
import unittest
from unittest import mock

try:
    from megatron.core import dist_checkpointing, mpu, tensor_parallel
    from megatron.core.dist_checkpointing.mapping import ShardedObject
    from megatron.core.dist_checkpointing.strategies.fully_parallel import (FullyParallelLoadStrategyWrapper,
                                                                            FullyParallelSaveStrategyWrapper)
    from megatron.core.dist_checkpointing.strategies.torch import (TorchDistLoadShardedStrategy,
                                                                   TorchDistSaveShardedStrategy)

    import swift.megatron.utils.megatron_lm_utils as megatron_lm_utils
    MEGATRON_UNAVAILABLE = None
except Exception as e:
    megatron_lm_utils = None
    MEGATRON_UNAVAILABLE = f'Megatron dependencies not available: {e}'


def _advance_all_rngs(steps: int):
    for _ in range(steps):
        random.random()
        np.random.rand(4)
        torch.rand(4)
        torch.rand(8, device='cuda')
        with tensor_parallel.get_cuda_rng_tracker().fork():
            torch.rand(8, device='cuda')


def _distributed_save_and_roundtrip_worker(rank, world_size, init_file, ckpt_4, ckpt_legacy, draws_4_path):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        backend='nccl',
        init_method=f'file://{init_file}',
        rank=rank,
        world_size=world_size,
    )
    try:
        # Topology: TP=2, PP=1, CP=2, DP=world_size//4 -> DPxCP = world_size // 2 (e.g. 4 on 8 GPUs)
        tp_size = 2
        cp_size = 2
        mpu.initialize_model_parallel(
            tensor_model_parallel_size=tp_size,
            pipeline_model_parallel_size=1,
            context_parallel_size=cp_size,
        )
        tensor_parallel.model_parallel_cuda_manual_seed(1234)

        random.seed(1000)
        np.random.seed(2000)
        torch.manual_seed(3000)
        torch.cuda.manual_seed(4000)
        _advance_all_rngs(rank + 1)

        tp_rank = mpu.get_tensor_model_parallel_rank()
        dp_cp_size = mpu.get_data_parallel_world_size(with_context_parallel=True)
        dp_cp_rank = mpu.get_data_parallel_rank(with_context_parallel=True)
        dp_cp_group = mpu.get_data_parallel_group(with_context_parallel=True)

        # 1. Save 3D (PP, TP, DPxCP) RNG checkpoint via FullyParallelSaveStrategyWrapper
        rng_obj = megatron_lm_utils._get_rng_state(fsdp_dtensor=False, data_parallel_random_init=False)
        assert rng_obj.global_shape == (1, tp_size, dp_cp_size)
        assert rng_obj.global_offset == (0, tp_rank, dp_cp_rank)
        assert rng_obj.replica_id == 0

        save_strategy = FullyParallelSaveStrategyWrapper(TorchDistSaveShardedStrategy(), dp_cp_group)
        dist_checkpointing.save({'rng_state': rng_obj}, ckpt_4, save_strategy, validate_access_integrity=True)
        dist.barrier()

        # Also save a legacy 2D (PP, TP) checkpoint at the exact same RNG state
        legacy_obj = megatron_lm_utils._get_rng_state(
            fsdp_dtensor=False, data_parallel_random_init=False, shard_by_dp_cp=False)
        assert legacy_obj.global_shape == (1, tp_size)
        dist_checkpointing.save({'rng_state': legacy_obj}, ckpt_legacy, save_strategy, validate_access_integrity=True)
        dist.barrier()

        # Record exact ground-truth next random draws right after checkpoint point
        expected_py = random.random()
        expected_np = np.random.rand(4)
        expected_cpu = torch.rand(4)
        expected_cuda = torch.rand(16, device='cuda').clone()
        with tensor_parallel.get_cuda_rng_tracker().fork():
            expected_tracker = torch.rand(16, device='cuda').clone()

        torch.save(expected_cuda.cpu(), f'{draws_4_path}_tp{tp_rank}_dpcp{dp_cp_rank}.pt')
        dist.barrier()

        # Perturb all RNG streams heavily before restoring
        _advance_all_rngs(17)

        # Reload 3D per-rank RNG state and verify bit-exact match across all 5 RNG generators
        load_req = megatron_lm_utils._get_rng_state(
            fsdp_dtensor=False, data_parallel_random_init=False, shard_by_dp_cp=True)
        load_strategy = FullyParallelLoadStrategyWrapper(TorchDistLoadShardedStrategy(), dp_cp_group)
        loaded = dist_checkpointing.load({'rng_state': load_req}, ckpt_4, load_strategy)
        restored = loaded['rng_state'][0]
        random.setstate(restored['random_rng_state'])
        np.random.set_state(restored['np_rng_state'])
        torch.set_rng_state(restored['torch_rng_state'])
        torch.cuda.set_rng_state(restored['cuda_rng_state'])
        tensor_parallel.get_cuda_rng_tracker().set_states(restored['rng_tracker_states'])

        assert random.random() == expected_py
        np.testing.assert_array_equal(np.random.rand(4), expected_np)
        assert torch.equal(torch.rand(4), expected_cpu)
        assert torch.equal(torch.rand(16, device='cuda'), expected_cuda)
        with tensor_parallel.get_cuda_rng_tracker().fork():
            assert torch.equal(torch.rand(16, device='cuda'), expected_tracker)

        # Verify distinct DPxCP ranks did NOT collapse onto identical CUDA draws
        gathered_cuda = [torch.empty_like(expected_cuda) for _ in range(dp_cp_size)]
        dist.all_gather(gathered_cuda, expected_cuda, group=dp_cp_group)
        for i in range(dp_cp_size):
            for j in range(i + 1, dp_cp_size):
                assert not torch.equal(gathered_cuda[i], gathered_cuda[j]), (i, j)

        # Verify legacy 2D load succeeds via shard_by_dp_cp=False
        legacy_req = megatron_lm_utils._get_rng_state(
            fsdp_dtensor=False, data_parallel_random_init=False, shard_by_dp_cp=False)
        loaded_leg = dist_checkpointing.load({'rng_state': legacy_req}, ckpt_legacy, load_strategy)
        assert len(loaded_leg['rng_state']) == 1 and 'cuda_rng_state' in loaded_leg['rng_state'][0]
    finally:
        mpu.destroy_model_parallel()
        dist.destroy_process_group()


def _distributed_elastic_scaledown_worker(rank, world_size, init_file, ckpt_from_large, ckpt_small, large_dp_cp_size,
                                          draws_large_path, draws_small_path):
    """Test real dist_checkpointing scale-down (e.g. DPxCP 4 -> 2) and save a smaller 3D checkpoint."""
    torch.cuda.set_device(rank)
    dist.init_process_group(
        backend='nccl',
        init_method=f'file://{init_file}',
        rank=rank,
        world_size=world_size,
    )
    try:
        tp_size = 2
        mpu.initialize_model_parallel(
            tensor_model_parallel_size=tp_size,
            pipeline_model_parallel_size=1,
            context_parallel_size=1,
        )
        tensor_parallel.model_parallel_cuda_manual_seed(7777)
        tp_rank = mpu.get_tensor_model_parallel_rank()
        dp_cp_rank = mpu.get_data_parallel_rank(with_context_parallel=True)
        dp_cp_size = mpu.get_data_parallel_world_size(with_context_parallel=True)
        assert dp_cp_size < large_dp_cp_size

        dp_cp_group = mpu.get_data_parallel_group(with_context_parallel=True)
        load_strategy = FullyParallelLoadStrategyWrapper(TorchDistLoadShardedStrategy(), dp_cp_group)
        load_req = megatron_lm_utils._get_rng_state(
            fsdp_dtensor=False,
            data_parallel_random_init=False,
            shard_by_dp_cp=True,
            ckpt_dp_cp_size=large_dp_cp_size,
        )
        assert isinstance(load_req, dict)
        loaded = dist_checkpointing.load({'rng_state': load_req}, ckpt_from_large, load_strategy)
        rng_states = loaded['rng_state']
        if isinstance(rng_states, dict):
            rng_states = rng_states[0]
        restored = rng_states[0]
        torch.cuda.set_rng_state(restored['cuda_rng_state'])

        expected_from_large = torch.load(f'{draws_large_path}_tp{tp_rank}_dpcp{dp_cp_rank}.pt').cuda()
        assert torch.equal(torch.rand(16, device='cuda'), expected_from_large)

        # Now diverge RNG distinctly on this smaller DPxCP topology and save ckpt_small for scale-up testing
        torch.cuda.manual_seed(9000 + rank * 37)
        _advance_all_rngs(rank + 2)
        small_obj = megatron_lm_utils._get_rng_state(fsdp_dtensor=False, data_parallel_random_init=False)
        save_strategy = FullyParallelSaveStrategyWrapper(TorchDistSaveShardedStrategy(), dp_cp_group)
        dist_checkpointing.save({'rng_state': small_obj}, ckpt_small, save_strategy, validate_access_integrity=True)
        dist.barrier()

        expected_small_cuda = torch.rand(16, device='cuda').cpu()
        torch.save(expected_small_cuda, f'{draws_small_path}_tp{tp_rank}_dpcp{dp_cp_rank}.pt')
        dist.barrier()
    finally:
        mpu.destroy_model_parallel()
        dist.destroy_process_group()


def _distributed_elastic_scaleup_worker(rank, world_size, init_file, ckpt_from_small, small_dp_cp_size,
                                        draws_small_path):
    """Test real dist_checkpointing scale-up (e.g. DPxCP 2 -> 4) with modulo replica_id."""
    torch.cuda.set_device(rank)
    dist.init_process_group(
        backend='nccl',
        init_method=f'file://{init_file}',
        rank=rank,
        world_size=world_size,
    )
    try:
        tp_size = 2
        cp_size = 2
        mpu.initialize_model_parallel(
            tensor_model_parallel_size=tp_size,
            pipeline_model_parallel_size=1,
            context_parallel_size=cp_size,
        )
        tensor_parallel.model_parallel_cuda_manual_seed(8888)
        tp_rank = mpu.get_tensor_model_parallel_rank()
        dp_cp_rank = mpu.get_data_parallel_rank(with_context_parallel=True)
        dp_cp_size = mpu.get_data_parallel_world_size(with_context_parallel=True)
        assert dp_cp_size > small_dp_cp_size

        dp_cp_group = mpu.get_data_parallel_group(with_context_parallel=True)
        load_strategy = FullyParallelLoadStrategyWrapper(TorchDistLoadShardedStrategy(), dp_cp_group)
        load_req = megatron_lm_utils._get_rng_state(
            fsdp_dtensor=False,
            data_parallel_random_init=False,
            shard_by_dp_cp=True,
            ckpt_dp_cp_size=small_dp_cp_size,
        )
        assert isinstance(load_req, ShardedObject)
        assert load_req.global_offset == (0, tp_rank, dp_cp_rank % small_dp_cp_size)
        assert load_req.replica_id == dp_cp_rank // small_dp_cp_size

        loaded = dist_checkpointing.load({'rng_state': load_req}, ckpt_from_small, load_strategy)
        restored = loaded['rng_state'][0]
        torch.cuda.set_rng_state(restored['cuda_rng_state'])

        src_shard = dp_cp_rank % small_dp_cp_size
        expected_from_small = torch.load(f'{draws_small_path}_tp{tp_rank}_dpcp{src_shard}.pt').cuda()
        assert torch.equal(torch.rand(16, device='cuda'), expected_from_small)
    finally:
        mpu.destroy_model_parallel()
        dist.destroy_process_group()


@unittest.skipIf(MEGATRON_UNAVAILABLE is not None, MEGATRON_UNAVAILABLE or '')
class TestPerRankDpCpRngCheckpoint(unittest.TestCase):

    def _mock_mpu(self,
                  pp_rank=0,
                  pp_size=2,
                  tp_rank=1,
                  tp_size=2,
                  dp_cp_rank=3,
                  dp_cp_size=4,
                  dp_rank=1,
                  dp_size=2,
                  cp_size=None):
        if cp_size is None:
            cp_size = max(1, dp_cp_size // max(1, dp_size))
        fake_mpu = mock.MagicMock()
        fake_mpu.get_pipeline_model_parallel_rank.return_value = pp_rank
        fake_mpu.get_pipeline_model_parallel_world_size.return_value = pp_size
        fake_mpu.get_tensor_model_parallel_rank.return_value = tp_rank
        fake_mpu.get_tensor_model_parallel_world_size.return_value = tp_size
        fake_mpu.get_context_parallel_world_size.return_value = cp_size
        fake_mpu.get_data_parallel_rank.side_effect = (lambda with_context_parallel=False: dp_cp_rank
                                                       if with_context_parallel else dp_rank)
        fake_mpu.get_data_parallel_world_size.side_effect = (lambda with_context_parallel=False: dp_cp_size
                                                             if with_context_parallel else dp_size)
        return fake_mpu

    def test_get_rng_state_shards_across_dp_cp_and_elastic_shapes(self):
        M = megatron_lm_utils
        fake_mpu = self._mock_mpu(pp_rank=0, pp_size=2, tp_rank=1, tp_size=2, dp_cp_rank=3, dp_cp_size=4)
        fake_tracker = mock.MagicMock()
        fake_tracker.get_states.return_value = {'model-parallel-rng': 'ok'}
        with mock.patch.object(M, 'mpu', fake_mpu), \
             mock.patch.object(M.tensor_parallel, 'get_cuda_rng_tracker', return_value=fake_tracker), \
             mock.patch.object(M.torch.cuda, 'get_rng_state', return_value=torch.ByteTensor([1, 2, 3])):
            # Exact 3D match
            obj = M._get_rng_state(fsdp_dtensor=False, data_parallel_random_init=False)
            self.assertIsInstance(obj, ShardedObject)
            self.assertEqual(obj.global_shape, (2, 2, 4))
            self.assertEqual(obj.global_offset, (0, 1, 3))
            self.assertEqual(obj.replica_id, 0)

            # Elastic scale-up (ckpt_dp_cp_size=2 -> run_dp_cp_size=4, rank 3 maps to shard 1 with replica_id=1)
            up_obj = M._get_rng_state(fsdp_dtensor=False, data_parallel_random_init=False, ckpt_dp_cp_size=2)
            self.assertIsInstance(up_obj, ShardedObject)
            self.assertEqual(up_obj.global_shape, (2, 2, 2))
            self.assertEqual(up_obj.global_offset, (0, 1, 1))
            self.assertEqual(up_obj.replica_id, 1)

            # Elastic scale-down (ckpt_dp_cp_size=8 -> run_dp_cp_size=4, rank 3 covers shards 3 and 7)
            down_obj = M._get_rng_state(fsdp_dtensor=False, data_parallel_random_init=False, ckpt_dp_cp_size=8)
            self.assertIsInstance(down_obj, dict)
            self.assertEqual([down_obj[k].global_offset for k in sorted(down_obj)], [(0, 1, 3), (0, 1, 7)])
            self.assertTrue(all(v.replica_id == 0 for v in down_obj.values()))

    def test_get_rng_state_legacy_2d_layout_when_requested(self):
        M = megatron_lm_utils
        fake_mpu = self._mock_mpu()
        fake_tracker = mock.MagicMock()
        fake_tracker.get_states.return_value = {}
        with mock.patch.object(M, 'mpu', fake_mpu), \
             mock.patch.object(M.tensor_parallel, 'get_cuda_rng_tracker', return_value=fake_tracker), \
             mock.patch.object(M.torch.cuda, 'get_rng_state', return_value=torch.ByteTensor([4, 5])), \
             mock.patch.object(M.torch.distributed, 'is_initialized', return_value=False):
            obj = M._get_rng_state(fsdp_dtensor=False, data_parallel_random_init=False, shard_by_dp_cp=False)
        self.assertEqual(obj.global_shape, (2, 2))
        self.assertEqual(obj.global_offset, (0, 1))
        self.assertEqual(obj.replica_id, 3)

    def test_save_mcore_checkpoint_records_rng_sharding_in_content_metadata(self):
        M = megatron_lm_utils
        fake_mpu = self._mock_mpu(
            pp_rank=0, pp_size=1, tp_rank=0, tp_size=2, dp_cp_rank=0, dp_cp_size=4, dp_rank=0, dp_size=2, cp_size=2)
        fake_dist_ckpt = mock.MagicMock()
        fake_dist_ckpt.save.return_value = None
        fake_model = mock.MagicMock()
        fake_model.sharded_state_dict.return_value = {}
        with tempfile.TemporaryDirectory() as root:
            args = types.SimpleNamespace(
                output_dir=root,
                use_megatron_fsdp=False,
                async_save=False,
                data_parallel_random_init=False,
                dist_ckpt_save_pre_mcore_014=False,
                dist_ckpt_optim_fully_reshardable=False,
                distrib_optim_fully_reshardable_mem_efficient=False,
                no_save_optim=True,
                no_save_rng=False,
            )
            stub_rng = ShardedObject('rng_state', [{}], (1, 2, 4), (0, 0, 0))
            with mock.patch.object(M, 'mpu', fake_mpu), \
                 mock.patch.object(M, 'dist_checkpointing', fake_dist_ckpt), \
                 mock.patch.object(M, 'unwrap_model', lambda m: m), \
                 mock.patch.object(M, '_get_rng_state', return_value=stub_rng), \
                 mock.patch.object(M, '_filter_adapter_state_dict', lambda *a, **kw: None), \
                 mock.patch.object(M, 'TorchDistSaveShardedStrategy', object, create=True), \
                 mock.patch.object(M, 'FullyParallelSaveStrategyWrapper', lambda s, g: s), \
                 mock.patch.object(M, 'is_master', return_value=True), \
                 mock.patch.object(M.torch.distributed, 'is_initialized', return_value=False):
                M.save_mcore_checkpoint(args, [fake_model], iteration=3, output_dir=root)
        save_kwargs = fake_dist_ckpt.save.call_args.kwargs
        self.assertEqual(save_kwargs['content_metadata']['swift_rng_sharding'], 'dp_cp')
        self.assertEqual(save_kwargs['content_metadata']['swift_rng_dp_size'], 2)
        self.assertEqual(save_kwargs['content_metadata']['swift_rng_cp_size'], 2)

    def test_load_mcore_checkpoint_metadata_dispatch_warnings_and_no_disk_metadata_scan(self):
        M = megatron_lm_utils
        fake_mpu = self._mock_mpu(
            pp_rank=0, pp_size=1, tp_rank=0, tp_size=2, dp_cp_rank=2, dp_cp_size=4, dp_rank=3, dp_size=2, cp_size=2)
        saved_rng = {
            'random_rng_state': random.getstate(),
            'np_rng_state': np.random.get_state(),
            'torch_rng_state': torch.get_rng_state(),
            'cuda_rng_state': torch.ByteTensor([9]),
            'rng_tracker_states': {},
        }

        cases = [
            # 1. Exact 3D match (DP=2, CP=2 -> DP=2, CP=2) via swift_rng_* metadata -> no warning
            ({
                'distrib_optim_sharding_type': 'dp_reshardable',
                'swift_rng_sharding': 'dp_cp',
                'swift_rng_dp_size': 2,
                'swift_rng_cp_size': 2,
            }, {}, (True, 4), False),
            # 2. Equal DPxCP product but reshaped (DP=4, CP=1 -> DP=2, CP=2) -> loads 3D AND emits warning!
            ({
                'swift_rng_sharding': 'dp_cp',
                'swift_rng_dp_size': 4,
                'swift_rng_cp_size': 1,
            }, {}, (True, 4), True),
            # 3. Legacy checkpoint without swift_rng_sharding marker -> 2D layout (never guesses 3D)
            ({
                'distrib_optim_sharding_type': 'dp_reshardable'
            }, {}, (False, None), True),
            # 4. Legacy checkpoint with content_metadata=None -> 2D layout
            (None, {}, (False, None), True),
            # 5. Elastic 3D DPxCP change inferred from ckpt_args.world_size -> degraded 3D + warning
            ({
                'swift_rng_sharding': 'dp_cp'
            }, {
                'world_size': 16,
                'context_parallel_size': 2
            }, (True, 8), True),
            # 6. Unresolvable 3D DPxCP size -> skip RNG + warning (never guesses)
            ({
                'swift_rng_sharding': 'dp_cp'
            }, {}, None, True),
            # 7. Unknown swift_rng_sharding tag -> skip RNG + warning
            ({
                'swift_rng_sharding': 'future_format'
            }, {
                'world_size': 8
            }, None, True),
            # 8. Corrupted non-dict content_metadata -> skip RNG + warning
            ('corrupted_metadata', {}, None, True),
        ]

        for content_meta, extra_ckpt_args, expected_call, expect_warning in cases:
            with self.subTest(content_meta=content_meta, extra_ckpt_args=extra_ckpt_args), \
                 tempfile.TemporaryDirectory() as root:
                os.makedirs(os.path.join(root, 'iter_0000005'))
                with open(os.path.join(root, 'latest_checkpointed_iteration.txt'), 'w') as f:
                    f.write('5')
                args = types.SimpleNamespace(
                    mcore_model=root,
                    no_load_optim=True,
                    no_load_rng=False,
                    finetune=False,
                    tuner_type='full',
                    use_megatron_fsdp=False,
                    tensor_model_parallel_size=2,
                    pipeline_model_parallel_size=1,
                    data_parallel_random_init=True,
                    fp16=False,
                    bf16=False,
                )
                common_sd = {
                    'args':
                    types.SimpleNamespace(
                        tensor_model_parallel_size=2,
                        pipeline_model_parallel_size=1,
                        no_save_rng=False,
                        no_save_optim=True,
                        consumed_train_samples=40,
                        **extra_ckpt_args,
                    ),
                    'content_metadata':
                    content_meta,
                }
                fake_dist_ckpt = mock.MagicMock()
                fake_dist_ckpt.load_common_state_dict.return_value = common_sd
                # Ensure load_sharded_metadata is NEVER called on load
                fake_dist_ckpt.load_sharded_metadata.side_effect = AssertionError(
                    'load_mcore_checkpoint must not read .metadata on every rank')
                loaded_sd = {'model': {}, 'args': common_sd['args']}
                if expected_call is not None:
                    # For legacy 2D cases, return 2 DP states while dp_rank=3 to also verify modulo wrap warning
                    loaded_sd['rng_state'] = [saved_rng, saved_rng] if not expected_call[0] else [saved_rng]
                fake_dist_ckpt.load.return_value = loaded_sd

                recorded_calls = []
                recorded_model_metadata = []

                def spy_get_rng_state(*a, **kw):
                    recorded_calls.append((kw.get('shard_by_dp_cp', True), kw.get('ckpt_dp_cp_size')))
                    return {'stub': True}

                def spy_generate_sd(*a, **kw):
                    recorded_model_metadata.append(kw.get('model_sd_kwargs', {}).get('metadata'))
                    return {'model': {}, 'rng_state': a[4]}

                fake_model = mock.MagicMock()
                fake_tracker = mock.MagicMock()
                with mock.patch.object(M, 'mpu', fake_mpu), \
                     mock.patch.object(M, 'dist_checkpointing', fake_dist_ckpt), \
                     mock.patch.object(M, '_get_rng_state', side_effect=spy_get_rng_state), \
                     mock.patch.object(M, 'unwrap_model', lambda m: m), \
                     mock.patch.object(M, '_generate_state_dict', side_effect=spy_generate_sd), \
                     mock.patch.object(M, '_filter_adapter_state_dict', lambda *a, **kw: None), \
                     mock.patch.object(M, 'patch_merge_fn', lambda *a, **kw: None), \
                     mock.patch.object(M, 'TorchDistLoadShardedStrategy', object, create=True), \
                     mock.patch.object(M, 'FullyParallelLoadStrategyWrapper', lambda s, g: s), \
                     mock.patch.object(M.torch.cuda, 'set_rng_state'), \
                     mock.patch.object(M.tensor_parallel, 'get_cuda_rng_tracker', return_value=fake_tracker), \
                     mock.patch.object(M.torch.distributed, 'is_initialized', return_value=False), \
                     mock.patch.object(M.logger, 'warning') as mock_warn:
                    it = M.load_mcore_checkpoint(args, [fake_model])
                self.assertEqual(it, 5)
                if isinstance(content_meta, dict):
                    self.assertTrue(all(not k.startswith('swift_') for k in (recorded_model_metadata[0] or {})))
                if expected_call is None:
                    self.assertEqual(recorded_calls, [])
                else:
                    self.assertEqual(recorded_calls, [expected_call])
                self.assertEqual(mock_warn.called, expect_warning)

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.device_count() >= 8, 'Requires >= 8 CUDA GPUs')
    def test_distributed_dp_cp_per_rank_rng_roundtrip_and_elastic_resizing(self):
        with tempfile.TemporaryDirectory() as root:
            ckpt_4 = os.path.join(root, 'ckpt_dpcp4')
            ckpt_legacy = os.path.join(root, 'ckpt_legacy')
            ckpt_2 = os.path.join(root, 'ckpt_dpcp2')
            os.makedirs(ckpt_4)
            os.makedirs(ckpt_legacy)
            os.makedirs(ckpt_2)
            draws_4 = os.path.join(root, 'draws4')
            draws_2 = os.path.join(root, 'draws2')

            # Phase 1: 8 GPUs (TP=2, PP=1, CP=2, DP=2 -> DPxCP=4) save + bit-exact roundtrip + legacy 2D load
            mp.spawn(
                _distributed_save_and_roundtrip_worker,
                args=(8, os.path.join(root, 'init_p1'), ckpt_4, ckpt_legacy, draws_4),
                nprocs=8,
                join=True,
            )
            # Phase 2: 4 GPUs (TP=2, PP=1, CP=1, DP=2 -> DPxCP=2) elastic scale-down load from DPxCP=4 checkpoint
            mp.spawn(
                _distributed_elastic_scaledown_worker,
                args=(4, os.path.join(root, 'init_p2'), ckpt_4, ckpt_2, 4, draws_4, draws_2),
                nprocs=4,
                join=True,
            )
            # Phase 3: 8 GPUs (TP=2, PP=1, CP=2, DP=2 -> DPxCP=4) elastic scale-up load from DPxCP=2 checkpoint
            mp.spawn(
                _distributed_elastic_scaleup_worker,
                args=(8, os.path.join(root, 'init_p3'), ckpt_2, 2, draws_2),
                nprocs=8,
                join=True,
            )


if __name__ == '__main__':
    unittest.main()
