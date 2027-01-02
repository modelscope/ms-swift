# Copyright (c) ModelScope Contributors. All rights reserved.
import asyncio
import torch
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from swift.infer_engine.protocol import (ChatCompletionResponse, ChatCompletionResponseChoice, ChatMessage,
                                         RequestConfig, RolloutInferRequest, RolloutOutput, UsageInfo)
from swift.rl_core.data import GRPOSample
from swift.rlhf_trainers.utils import build_rollout_logps
from swift.rollout.agent_loop import run_multi_turn
from swift.rollout.multi_turn import MultiTurnScheduler, RolloutScheduler


def _response():
    choice = ChatCompletionResponseChoice(
        0,
        ChatMessage('assistant', 'last'),
        'stop',
        token_ids=[13, 14],
        logprobs={'content': [{
            'logprob': -0.3
        }, {
            'logprob': -0.4
        }]})
    return ChatCompletionResponse('test', [choice], UsageInfo(0, 2, 2))


def _samples(output):
    for value in (output, RolloutOutput.model_validate_json(output.model_dump_json())):
        sample = GRPOSample(messages=[{'role': 'user', 'content': 'question'}])
        sample.apply_rollout_output(rollout_output=value)
        yield sample


class TestRolloutLogprobs(unittest.TestCase):

    def test_single_turn_fallback(self):
        for sample in _samples(RolloutOutput(response=_response())):
            self.assertEqual(sample.rollout_logprobs, [[-0.3, -0.4]])

    def test_raw_engine_with_legacy_empty_default(self):
        # Older servers include an empty default list even on bare engine responses.
        output = RolloutOutput(response=_response(), rollout_logprobs=[])
        for sample in _samples(output):
            self.assertEqual(sample.rollout_logprobs, [[-0.3, -0.4]])

    def test_single_turn_scheduler_fallback(self):
        engine = AsyncMock()
        engine.infer_async.return_value = _response()
        request = RolloutInferRequest(messages=[{'role': 'user', 'content': 'question'}])
        output = asyncio.run(RolloutScheduler(infer_engine=engine).run(request, RequestConfig(n=1)))
        for sample in _samples(output):
            self.assertEqual(sample.rollout_logprobs, [[-0.3, -0.4]])

    def test_clear_on_first_turn(self):
        for mask in ([1, 1], [0, 1]):
            output = RolloutOutput(
                response=_response(),
                messages=[{
                    'role': 'assistant',
                    'content': 'last'
                }],
                response_token_ids=[[13, 14]],
                response_loss_mask=[mask],
                rollout_logprobs=[])
            for sample in _samples(output):
                self.assertEqual(sample.rollout_logprobs, [])

    def test_no_fallback_for_modified_tokens(self):
        for ids, mask in (([13, 14], [0, 1]), ([15, 16], [1, 1])):
            output = RolloutOutput(
                response=_response(),
                messages=[{
                    'role': 'assistant',
                    'content': 'last'
                }],
                response_token_ids=[ids],
                response_loss_mask=[mask])
            for sample in _samples(output):
                self.assertEqual(sample.rollout_logprobs, [])

    def test_reused_sample_drops_stale_logprobs(self):
        response = _response()
        response.choices[0].logprobs = None
        sample = GRPOSample(messages=[], rollout_logprobs=[[-1.]])
        sample.apply_rollout_output(rollout_output=RolloutOutput(response=response))
        self.assertEqual(sample.rollout_logprobs, [])

    def test_last_choice_must_not_stand_in_for_two_turns(self):
        # Two sampled logprobs have the right count but belong to 13 and 14, not 11 and 14.
        output = RolloutOutput(
            response=_response(),
            messages=[{
                'role': 'assistant',
                'content': 'first'
            }, {
                'role': 'user',
                'content': 'question'
            }, {
                'role': 'assistant',
                'content': 'last'
            }],
            response_token_ids=[[11, 12], [13, 14]],
            response_loss_mask=[[1, 0], [0, 1]],
            rollout_logprobs=[])
        mask = torch.tensor([[True, False, False, True]])
        for sample in _samples(output):
            self.assertIsNone(build_rollout_logps([sample.rollout_logprobs], mask, torch.device('cpu')))
        output.rollout_logprobs = [[-0.1], [-0.4]]
        for sample in _samples(output):
            self.assertEqual(sample.rollout_logprobs, [[-0.1], [-0.4]])

    def test_missing_trajectory_logprobs(self):
        for ids in ([[11, 12], [13, 14]], [[11, 12, 13, 14]], [[13, 14]], []):
            output = RolloutOutput(
                response=_response(),
                messages=[{
                    'role': 'assistant',
                    'content': 'last'
                }],
                response_token_ids=ids,
                rollout_infos={'num_turns': 2})
            for sample in _samples(output):
                self.assertEqual(sample.rollout_logprobs, [])

    def test_step_can_clear_logprobs_in_both_modes(self):

        class Scheduler(MultiTurnScheduler):

            def step(self, infer_request, response_choice, current_turn):
                infer_request.messages.append({'role': 'user', 'content': 'continue'})
                return {'infer_request': infer_request, 'rollout_logprobs': []}

        def request():
            return RolloutInferRequest(messages=[{'role': 'user', 'content': 'question'}])

        config = RequestConfig(n=1)
        tokenizer = Mock()
        tokenizer.decode.return_value = 'first'
        engine = SimpleNamespace(infer_async=AsyncMock(side_effect=[_response(), _response()]))
        server = Scheduler(infer_engine=engine, tokenizer=tokenizer, max_turns=2)
        server_output = asyncio.run(server.run(request(), config))
        colocate_output = run_multi_turn([request()], [RolloutOutput(response=_response())],
                                         Scheduler(tokenizer=tokenizer, max_turns=2),
                                         lambda requests, cfg: [RolloutOutput(response=_response()) for _ in requests],
                                         config,
                                         max_turns=2)[0]
        for output in (server_output, colocate_output):
            self.assertEqual(output.response_token_ids, [[13, 14], [13, 14]])
            self.assertEqual(output.rollout_logprobs, [])
            for sample in _samples(output):
                self.assertEqual(sample.rollout_logprobs, [])
