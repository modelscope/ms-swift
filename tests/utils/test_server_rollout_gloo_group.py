# Copyright (c) ModelScope Contributors. All rights reserved.
import os
import pytest
import time
import torch.distributed as dist
import torch.multiprocessing as mp
import unittest
from accelerate.state import PartialState
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock, patch

from swift.infer_engine.protocol import (ChatCompletionResponse, ChatCompletionResponseChoice, ChatMessage,
                                         RolloutInferRequest, RolloutOutput, UsageInfo)
from swift.rl_core.data import OnPolicySample
from swift.rlhf_trainers.rollout_mixin import RolloutTrainerMixin


def _make_rollout_output(req_id: str, text: str) -> RolloutOutput:
    resp = ChatCompletionResponse(
        model='dummy-model',
        choices=[
            ChatCompletionResponseChoice(
                index=0,
                message=ChatMessage(role='assistant', content=text),
                finish_reason='stop',
            )
        ],
        usage=UsageInfo(prompt_tokens=4, completion_tokens=4, total_tokens=8),
        id=req_id,
    )
    return RolloutOutput(response=resp)


def _init_dist_worker(rank: int, world_size: int, init_file: str, default_timeout_sec: float):
    os.environ['RANK'] = str(rank)
    os.environ['WORLD_SIZE'] = str(world_size)
    os.environ['LOCAL_RANK'] = str(rank)
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = '29521'
    dist.init_process_group(
        backend='gloo',
        init_method=init_file,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=default_timeout_sec),
    )
    PartialState._reset_state()
    state = PartialState(cpu=True)
    assert state.num_processes == world_size


def _make_server_trainer(rank: int, world_size: int, *, enable_multi_turn: bool = False, ddp_timeout: int = 30):
    trainer = object.__new__(RolloutTrainerMixin)
    trainer.args = SimpleNamespace(
        use_vllm=True,
        vllm_mode='server',
        ddp_timeout=ddp_timeout,
        use_gym_env=None,
        rollout_importance_sampling_mode=None,
        vllm_server_pass_dataset=False,
    )
    trainer.vllm_mode = 'server'
    trainer.dynamic_sample = False
    trainer.async_generate = False
    trainer.template = SimpleNamespace(padding_free=False)
    trainer.multi_turn_scheduler = None
    trainer.accelerator = SimpleNamespace(
        is_main_process=(rank == 0),
        process_index=rank,
        num_processes=world_size,
    )
    trainer.vllm_client = SimpleNamespace(
        get_engine_type=lambda: 'vllm',
        reset_mm_cache=lambda: None,
        use_async_engine=False,
        enable_multi_turn=enable_multi_turn,
        enable_lora=False,
        use_gym_env=False,
    )
    with patch('swift.rlhf_trainers.rollout_mixin.is_vllm_available', return_value=True), \
            patch('swift.rlhf_trainers.rollout_mixin.check_vllm_version_ge', return_value=True), \
            patch('swift.rlhf_trainers.utils.check_rollout_truncation_config', return_value=None):
        trainer._prepare_vllm()
    trainer.samples2requests = lambda samples: [RolloutInferRequest(messages=s.messages) for s in samples]
    return trainer


def _distributed_server_rollout_worker(rank: int, world_size: int, init_file: str):
    _init_dist_worker(rank, world_size, init_file, default_timeout_sec=2.0)
    try:
        # 1. Standard server rollout with uneven per-rank batch sizes (2 on rank 0, 1 on rank 1)
        #    and rank-0 inference sleeping 2.8s (> default 2.0s timeout, < ddp_timeout=30s).
        trainer = _make_server_trainer(rank, world_size, enable_multi_turn=False, ddp_timeout=30)
        assert trainer._rollout_gloo_group is not None
        assert trainer._rollout_gloo_group is not dist.group.WORLD

        def slow_infer(infer_requests, request_config=None, *, use_tqdm=False):
            time.sleep(2.8)
            outputs = []
            for idx, req in enumerate(infer_requests):
                msg_content = req.messages[0]['content']
                outputs.append(_make_rollout_output(f'req-{idx}', f'reply:{msg_content}'))
            return outputs

        trainer._engine_infer = slow_infer
        if rank == 0:
            local_samples = [
                OnPolicySample(messages=[{
                    'role': 'user',
                    'content': 'r0-a'
                }], request_id='r0-a'),
                OnPolicySample(messages=[{
                    'role': 'user',
                    'content': 'r0-b'
                }], request_id='r0-b'),
            ]
        else:
            local_samples = [
                OnPolicySample(messages=[{
                    'role': 'user',
                    'content': 'r1-a'
                }], request_id='r1-a'),
            ]

        outputs = trainer._server_rollout(local_samples, request_config=None, is_global_inputs=False)
        expected = ['reply:r0-a', 'reply:r0-b'] if rank == 0 else ['reply:r1-a']
        assert [o.response.choices[0].message.content for o in outputs] == expected

        # 2. Server multi-turn trajectory splitting (dynamic_num_samples=True):
        #    3 input requests expand into 5 outputs after a 2.5s sleep on rank 0.
        mt_trainer = _make_server_trainer(rank, world_size, enable_multi_turn=True, ddp_timeout=30)
        mt_trainer._rollout_gloo_group = trainer._rollout_gloo_group

        def slow_mt_infer(infer_requests, request_config=None, *, use_tqdm=False):
            time.sleep(2.5)
            # Split the first two requests into 2 rounds each and keep the last as 1 round (total 5).
            ids = ['r0-a', 'r0-a', 'r0-b', 'r0-b', 'r1-a']
            return [_make_rollout_output(rid, f'turn-{i}:{rid}') for i, rid in enumerate(ids)]

        mt_trainer._engine_infer = slow_mt_infer
        mt_outputs = mt_trainer._server_rollout(local_samples, request_config=None, is_global_inputs=False)
        assert mt_trainer.dynamic_num_samples is True
        assert len(mt_outputs) == (3 if rank == 0 else 2)
        assert mt_trainer.rollout_pad_count == (0 if rank == 0 else 1)

        postprocessed = mt_trainer._postprocess_rollout_outputs(local_samples, mt_outputs)
        assert len(postprocessed) == len(mt_outputs)

        # 3. External teacher API collectives with uneven/empty local requests (2 on rank 0, 0 on rank 1)
        #    and verifying _prepare_vllm called after _setup_teacher (GKDTrainer init order) keeps the group.
        teacher_trainer = object.__new__(RolloutTrainerMixin)
        teacher_trainer.args = SimpleNamespace(
            use_vllm=False,
            vllm_mode=None,
            ddp_timeout=30,
            offload_teacher_model=False,
            ds3_gather_for_generation=False,
            rollout_importance_sampling_mode=None,
            use_gym_env=None,
        )
        teacher_trainer.vllm_mode = None
        teacher_trainer.accelerator = SimpleNamespace(
            is_main_process=(rank == 0),
            process_index=rank,
            num_processes=world_size,
        )
        teacher_trainer.is_deepspeed_enabled = False
        teacher_trainer.is_fsdp_enabled = False
        teacher_trainer._teacher_model = None
        teacher_trainer.teacher_model_server = 'http://127.0.0.1:8000'
        teacher_trainer._teacher_use_disable_adapter = False
        teacher_trainer.template = SimpleNamespace()
        teacher_trainer.model = Mock()

        with patch('swift.rlhf_trainers.rollout_mixin.VLLMInferClient') as mock_client_cls:
            mock_client = Mock()

            def slow_teacher_infer(reqs, request_config=None, use_tqdm=False):
                time.sleep(2.5)
                return [{'req': r} for r in reqs]

            mock_client.infer.side_effect = slow_teacher_infer
            mock_client_cls.return_value = mock_client
            teacher_trainer._setup_teacher()

        teacher_group = teacher_trainer._rollout_gloo_group
        assert teacher_group is not None and teacher_group is not dist.group.WORLD

        # Calling _prepare_vllm afterwards must preserve the existing _rollout_gloo_group.
        with patch('swift.rlhf_trainers.rollout_mixin.TransformersEngine'):
            teacher_trainer._prepare_vllm()
        assert teacher_trainer._rollout_gloo_group is teacher_group

        with patch('swift.rlhf_trainers.rollout_mixin.parse_prompt_logprobs', side_effect=lambda r, topk=0: r):
            local_teacher_reqs = ['t0', 't1'] if rank == 0 else []
            teacher_res = teacher_trainer._fetch_teacher_logprobs(local_teacher_reqs, topk=0)
        assert teacher_res == ([{'req': 't0'}, {'req': 't1'}] if rank == 0 else [])
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason='Gloo is not available')
def test_server_rollout_and_teacher_api_survive_beyond_default_pg_timeout(tmp_path):
    init_file = (tmp_path / 'rendezvous').as_uri()
    mp.spawn(_distributed_server_rollout_worker, args=(2, init_file), nprocs=2, join=True)


class TestServerRolloutGlooGroupUnit(unittest.TestCase):

    def _make_bare_trainer(self, ddp_timeout=7200):
        trainer = object.__new__(RolloutTrainerMixin)
        trainer.args = SimpleNamespace(ddp_timeout=ddp_timeout)
        return trainer

    def test_init_rollout_gloo_group_passes_ddp_timeout_and_is_idempotent(self):
        fake_group = object()
        trainer = self._make_bare_trainer(ddp_timeout=7200)
        with patch('swift.rlhf_trainers.rollout_mixin.dist.is_available', return_value=True), \
                patch('swift.rlhf_trainers.rollout_mixin.dist.is_initialized', return_value=True), \
                patch('swift.rlhf_trainers.rollout_mixin.dist.is_gloo_available', return_value=True), \
                patch('swift.rlhf_trainers.rollout_mixin.dist.new_group', return_value=fake_group) as mock_new_group:
            trainer._init_rollout_gloo_group()
            trainer._init_rollout_gloo_group()

        mock_new_group.assert_called_once_with(backend='gloo', timeout=timedelta(seconds=7200))
        self.assertIs(trainer._rollout_gloo_group, fake_group)

    def test_init_rollout_gloo_group_accepts_timedelta_timeout(self):
        fake_group = object()
        trainer = self._make_bare_trainer(ddp_timeout=timedelta(minutes=45))
        with patch('swift.rlhf_trainers.rollout_mixin.dist.is_available', return_value=True), \
                patch('swift.rlhf_trainers.rollout_mixin.dist.is_initialized', return_value=True), \
                patch('swift.rlhf_trainers.rollout_mixin.dist.is_gloo_available', return_value=True), \
                patch('swift.rlhf_trainers.rollout_mixin.dist.new_group', return_value=fake_group) as mock_new_group:
            trainer._init_rollout_gloo_group()

        mock_new_group.assert_called_once_with(backend='gloo', timeout=timedelta(minutes=45))

    def test_init_rollout_gloo_group_omits_non_positive_or_none_timeout(self):
        for bad_timeout in (None, 0, -10):
            with self.subTest(ddp_timeout=bad_timeout):
                trainer = self._make_bare_trainer(ddp_timeout=bad_timeout)
                fake_group = object()
                with patch('swift.rlhf_trainers.rollout_mixin.dist.is_available', return_value=True), \
                        patch('swift.rlhf_trainers.rollout_mixin.dist.is_initialized', return_value=True), \
                        patch('swift.rlhf_trainers.rollout_mixin.dist.is_gloo_available', return_value=True), \
                        patch('swift.rlhf_trainers.rollout_mixin.dist.new_group', return_value=fake_group) as mock_ng:
                    trainer._init_rollout_gloo_group()
                mock_ng.assert_called_once_with(backend='gloo')

    def test_init_rollout_gloo_group_skips_when_dist_not_initialized(self):
        trainer = self._make_bare_trainer(ddp_timeout=7200)
        with patch('swift.rlhf_trainers.rollout_mixin.dist.is_available', return_value=True), \
                patch('swift.rlhf_trainers.rollout_mixin.dist.is_initialized', return_value=False), \
                patch('swift.rlhf_trainers.rollout_mixin.dist.new_group') as mock_new_group:
            trainer._init_rollout_gloo_group()

        mock_new_group.assert_not_called()
        self.assertIsNone(trainer._rollout_gloo_group)

    def test_init_rollout_gloo_group_warns_when_gloo_unavailable(self):
        trainer = self._make_bare_trainer(ddp_timeout=7200)
        mock_logger = Mock()
        with patch('swift.rlhf_trainers.rollout_mixin.dist.is_available', return_value=True), \
                patch('swift.rlhf_trainers.rollout_mixin.dist.is_initialized', return_value=True), \
                patch('swift.rlhf_trainers.rollout_mixin.dist.is_gloo_available', return_value=False), \
                patch('swift.rlhf_trainers.rollout_mixin.dist.new_group') as mock_new_group, \
                patch('swift.rlhf_trainers.rollout_mixin.logger', mock_logger):
            trainer._init_rollout_gloo_group()

        mock_new_group.assert_not_called()
        mock_logger.warning_once.assert_called_once()
        self.assertIsNone(trainer._rollout_gloo_group)

    def test_colocate_mode_does_not_create_rollout_gloo_group(self):
        trainer = object.__new__(RolloutTrainerMixin)
        trainer.args = SimpleNamespace(
            use_vllm=True,
            vllm_mode='colocate',
            ddp_timeout=7200,
            use_gym_env=None,
            rollout_importance_sampling_mode=None,
            offload_model=False,
            offload_optimizer=False,
            sleep_level=0,
        )
        trainer.vllm_mode = 'colocate'
        trainer.vllm_tensor_parallel_size = 1
        trainer._is_fsdp2 = False
        trainer.accelerator = SimpleNamespace(num_processes=2)
        trainer._prepare_vllm_engine = Mock(return_value=SimpleNamespace(engine=Mock()))
        trainer._disable_sp_context = Mock(return_value=patch('swift.rlhf_trainers.rollout_mixin.dist.new_group'))

        with patch('swift.rlhf_trainers.rollout_mixin.is_vllm_available', return_value=True), \
                patch('swift.rlhf_trainers.rollout_mixin.check_vllm_version_ge', return_value=True), \
                patch('swift.rlhf_trainers.rollout_mixin.dist.new_group') as mock_new_group:
            trainer._prepare_vllm()

        mock_new_group.assert_not_called()
        self.assertIsNone(trainer._rollout_gloo_group)

    def test_collectives_fallback_without_attribute_and_handle_empty_list(self):
        bare_trainer = object.__new__(RolloutTrainerMixin)
        with patch('swift.rlhf_trainers.rollout_mixin.gather_object', return_value=['a']) as mock_gather, \
                patch('swift.rlhf_trainers.rollout_mixin.broadcast_object_list', return_value=['b']) as mock_bcast:
            self.assertEqual(bare_trainer._rollout_gather_object(['a']), ['a'])
            self.assertEqual(bare_trainer._rollout_broadcast_object_list(['b'], from_process=0), ['b'])
        mock_gather.assert_called_once_with(['a'])
        mock_bcast.assert_called_once_with(['b'], from_process=0)

        # Empty object_list over active Gloo group skips dist.broadcast_object_list cleanly.
        gloo_trainer = self._make_bare_trainer()
        gloo_trainer._rollout_gloo_group = object()
        with patch('swift.rlhf_trainers.rollout_mixin.dist.is_initialized', return_value=True), \
                patch('swift.rlhf_trainers.rollout_mixin.dist.broadcast_object_list') as mock_dist_bcast:
            self.assertEqual(gloo_trainer._rollout_broadcast_object_list([], from_process=0), [])
        mock_dist_bcast.assert_not_called()

    def test_server_rollout_empty_requests_and_global_inputs_paths(self):
        trainer = object.__new__(RolloutTrainerMixin)
        trainer._rollout_gloo_group = None
        trainer.enable_server_multi_turn = False
        trainer.accelerator = SimpleNamespace(is_main_process=True, process_index=0, num_processes=2)
        trainer.samples2requests = lambda samples: list(samples)
        trainer._engine_infer = Mock(return_value=[_make_rollout_output('id-0', 'ok')])

        with patch('swift.rlhf_trainers.rollout_mixin.gather_object', side_effect=[[], [0, 0]]):
            self.assertEqual(trainer._server_rollout([], request_config=None, is_global_inputs=False), [])
        trainer._engine_infer.assert_not_called()

        # is_global_inputs=True skips gather and broadcast when enable_server_multi_turn=False.
        with patch('swift.rlhf_trainers.rollout_mixin.gather_object') as mock_gather, \
                patch('swift.rlhf_trainers.rollout_mixin.broadcast_object_list') as mock_bcast:
            res = trainer._server_rollout(['req-0'], request_config=None, is_global_inputs=True)
        self.assertEqual(len(res), 1)
        mock_gather.assert_not_called()
        mock_bcast.assert_not_called()

    def test_prepare_vllm_server_mode_broadcasts_config_via_gloo_group(self):
        fake_group = object()
        trainer = object.__new__(RolloutTrainerMixin)
        trainer.args = SimpleNamespace(
            use_vllm=True,
            vllm_mode='server',
            ddp_timeout=3600,
            use_gym_env=None,
            rollout_importance_sampling_mode=None,
        )
        trainer.vllm_mode = 'server'
        trainer.template = SimpleNamespace()
        trainer.accelerator = SimpleNamespace(is_main_process=True, process_index=0, num_processes=2)
        trainer.vllm_client = SimpleNamespace(
            get_engine_type=lambda: 'vllm',
            reset_mm_cache=lambda: None,
            use_async_engine=True,
            enable_multi_turn=True,
            enable_lora=True,
            use_gym_env=True,
        )

        with patch('swift.rlhf_trainers.rollout_mixin.is_vllm_available', return_value=True), \
                patch('swift.rlhf_trainers.rollout_mixin.check_vllm_version_ge', return_value=True), \
                patch('swift.rlhf_trainers.utils.check_rollout_truncation_config', return_value=None), \
                patch('swift.rlhf_trainers.rollout_mixin.dist.is_available', return_value=True), \
                patch('swift.rlhf_trainers.rollout_mixin.dist.is_initialized', return_value=True), \
                patch('swift.rlhf_trainers.rollout_mixin.dist.is_gloo_available', return_value=True), \
                patch('swift.rlhf_trainers.rollout_mixin.dist.new_group', return_value=fake_group) as mock_ng, \
                patch('swift.rlhf_trainers.rollout_mixin.dist.broadcast_object_list') as mock_dist_bcast, \
                patch('swift.rlhf_trainers.rollout_mixin.broadcast_object_list') as mock_acc_bcast:
            trainer._prepare_vllm()

        mock_ng.assert_called_once_with(backend='gloo', timeout=timedelta(seconds=3600))
        self.assertEqual(mock_dist_bcast.call_count, 4)
        for call in mock_dist_bcast.call_args_list:
            self.assertIs(call.kwargs['group'], fake_group)
            self.assertEqual(call.kwargs['src'], 0)
        mock_acc_bcast.assert_not_called()
        self.assertTrue(trainer.vllm_use_async_engine)
        self.assertTrue(trainer.use_gym_env)
        self.assertTrue(trainer.enable_server_multi_turn)
        self.assertTrue(trainer.rollout_enable_lora)

    def test_colocate_multi_turn_infer_uses_rollout_gather_helper(self):
        trainer = object.__new__(RolloutTrainerMixin)
        trainer.args = SimpleNamespace(max_turns=3)
        trainer.multi_turn_scheduler = object()
        trainer._postprocess_rollout_outputs = Mock(return_value=['done'])
        with patch('swift.rlhf_trainers.rollout_mixin.run_multi_turn', return_value=['out']) as mock_rmt:
            res = trainer._colocate_multi_turn_infer(['s'], ['first'], request_config=None, requests=['r'])

        self.assertEqual(res, ['done'])
        self.assertEqual(mock_rmt.call_args.kwargs['gather_fn'], trainer._rollout_gather_object)


if __name__ == '__main__':
    unittest.main()
