import asyncio
import sys
import torch
import unittest
from contextlib import ExitStack, nullcontext
from copy import deepcopy
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from swift.infer_engine.protocol import (ChatCompletionResponse, ChatCompletionResponseChoice, ChatMessage,
                                         RequestConfig, RolloutInferRequest, UsageInfo)
from swift.rl_core.data import GRPOBatch, GRPOSample
from swift.rlhf_trainers.grpo_trainer import GRPOTrainer
from swift.rollout.multi_turn import MultiTurnScheduler, RolloutScheduler
from swift.template import Template as SwiftTemplate
from swift.template.utils import get_token_backed_response_ids


class PrefixTokenizer:

    def encode(self, text, add_special_tokens=False):
        assert text == '<prefix>'
        return [9, 8]

    def decode(self, token_ids, skip_special_tokens=False):
        return f'decoded:{",".join(map(str, token_ids))}'


class SeparatorTokenizer:
    mapping = {
        '<end>\n': [9, 10],
        '<pair>\n': [7, 8, 10],
    }

    def __call__(self, text, **kwargs):
        return {'input_ids': self.mapping[text]}


class PrefixTemplate:

    def _get_response_prefix(self, inputs):
        return inputs.chat_template_kwargs.get('response_prefix', '')


class ExactTokenTemplate:
    padding_free = False
    enable_thinking = None

    def encode(self, data, **kwargs):
        content = data['messages'][-1]['content']
        if isinstance(content, dict):
            response_ids = content['token_ids']
            response_mask = content['loss_scale']
        else:
            response_ids = [13]
            response_mask = [1]
        return {
            'input_ids': [100, *response_ids],
            'labels': [-100, *[token_id if mask else -100 for token_id, mask in zip(response_ids, response_mask)]],
        }

    def data_collator(self, encoded_data, padding_to=None):
        self.encoded_data = encoded_data
        return {key: torch.tensor([item[key] for item in encoded_data]) for key in ('input_ids', 'labels')}


class AsyncTwoTurnEngine:

    def __init__(self, responses):
        self.responses = iter(responses)
        self.inference_messages = []

    async def infer_async(self, infer_request, request_config, **kwargs):
        self.inference_messages.append(deepcopy(infer_request.messages))
        return next(self.responses)


class ServerBoundaryScheduler(MultiTurnScheduler):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.hook_messages = []

    async def on_turn_end(self, infer_request, response_choice, current_turn):
        self.hook_messages.append(deepcopy(infer_request.messages))
        return {}

    def check_finished(self, infer_request, response_choice, current_turn):
        return current_turn >= 2

    def step(self, infer_request, response_choice, current_turn):
        infer_request.messages.append({'role': 'user', 'content': 'observation'})
        return {'infer_request': infer_request}


class FinalTurnOverrideScheduler(ServerBoundaryScheduler):

    def __init__(self, turn_result, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.turn_result = turn_result

    async def on_turn_end(self, infer_request, response_choice, current_turn):
        await super().on_turn_end(infer_request, response_choice, current_turn)
        return dict(self.turn_result) if current_turn >= 2 else {}


def make_response(token_ids, text, logprobs, finish_reason=None):
    choice = ChatCompletionResponseChoice(
        0,
        ChatMessage('assistant', text),
        finish_reason,
        logprobs={'content': [{
            'logprob': value
        } for value in logprobs]},
        token_ids=token_ids)
    return ChatCompletionResponse('fake-model', [choice], UsageInfo(0, len(token_ids), len(token_ids)))


def test_server_scheduler_preserves_exact_token_history():
    request = RolloutInferRequest(
        messages=[{
            'role': 'user',
            'content': 'question'
        }], chat_template_kwargs={'response_prefix': '<prefix>'})
    engine = AsyncTwoTurnEngine([
        make_response([11, 12], 'first action', [-0.2, -0.4]),
        make_response([13], 'second action', [-0.7], finish_reason='stop'),
    ])
    scheduler = ServerBoundaryScheduler(infer_engine=engine, tokenizer=PrefixTokenizer(), template=PrefixTemplate())

    result = asyncio.run(scheduler.run(request, RequestConfig(n=1)))

    assert scheduler.hook_messages[0][-1] == {'role': 'assistant', 'content': 'first action'}
    assert engine.inference_messages[1][1] == {'role': 'assistant', 'content': [9, 8, 11, 12]}
    assert scheduler.hook_messages[1][1] == {
        'role': 'assistant',
        'content': 'decoded:9,8,11,12',
    }
    assert scheduler.hook_messages[1][-1] == {'role': 'assistant', 'content': 'second action'}
    assert result.response_token_ids == [[9, 8, 11, 12], [9, 8, 13]]
    assert result.response_loss_mask == [[0, 0, 1, 1], [0, 0, 1]]
    assert result.rollout_logprobs == [[-0.2, -0.4], [-0.7]]


def run_final_turn_override(turn_result):
    request = RolloutInferRequest(
        messages=[{
            'role': 'user',
            'content': 'question'
        }], chat_template_kwargs={'response_prefix': '<prefix>'})
    engine = AsyncTwoTurnEngine([
        make_response([11, 12], 'first action', [-0.2, -0.4]),
        make_response([13], 'second action', [-0.7], finish_reason='stop'),
    ])
    scheduler = FinalTurnOverrideScheduler(
        turn_result, infer_engine=engine, tokenizer=PrefixTokenizer(), template=PrefixTemplate())
    return asyncio.run(scheduler.run(request, RequestConfig(n=1)))


def test_server_final_turn_applies_on_turn_end_token_data():
    result = run_final_turn_override({
        'response_token_ids': [13, 14],
        'response_loss_mask': [1, 0],
        'rollout_logprobs': [-0.7],
    })

    assert result.response_token_ids == [[9, 8, 11, 12], [9, 8, 13, 14]]
    assert result.response_loss_mask == [[0, 0, 1, 1], [0, 0, 1, 0]]
    assert result.rollout_logprobs == [[-0.2, -0.4], [-0.7]]


def test_server_final_turn_clears_rollout_logprobs_returned_empty():
    result = run_final_turn_override({'rollout_logprobs': []})

    assert result.response_token_ids == [[9, 8, 11, 12], [9, 8, 13]]
    assert result.response_loss_mask == [[0, 0, 1, 1], [0, 0, 1]]
    assert result.rollout_logprobs == []


def test_server_final_turn_rejects_mismatched_loss_mask():
    try:
        run_final_turn_override({'response_token_ids': [13], 'response_loss_mask': [1, 0]})
    except AssertionError as error:
        assert 'same length' in str(error)
    else:
        raise AssertionError('a mismatched response_loss_mask must not be dropped silently')


def test_multimodal_chunk_rebuild_preserves_exact_response_tokens():
    sample = GRPOSample(
        messages=[
            {
                'role': 'user',
                'content': 'question'
            },
            {
                'role': 'assistant',
                'content': 'decoded response'
            },
        ],
        images=[object()],
        response_token_ids=[[9, 8, 11, 12]],
        response_loss_mask=[[0, 0, 1, 1]])
    batch = GRPOBatch(completion_mask=torch.ones((1, 5)), truncated_mask=torch.zeros(1), seq_lengths=torch.tensor([5]))
    template = ExactTokenTemplate()
    trainer = SimpleNamespace(
        is_multimodal=True,
        template=template,
        accelerator=SimpleNamespace(device=torch.device('cpu')),
        _template_context=lambda template: nullcontext())

    model_inputs, _ = GRPOTrainer.get_chunked_inputs(
        trainer, {'input_ids': torch.zeros((1, 5), dtype=torch.long)}, batch, 0, 1, origin_data=[sample])

    assert model_inputs['input_ids'][0].tolist() == [100, 9, 8, 11, 12]
    assert template.encoded_data[0]['labels'] == [-100, -100, -100, 11, 12]


def test_token_backed_response_deduplicates_template_separator_overlap():
    template = object.__new__(SwiftTemplate)
    template.processor = SeparatorTokenizer()

    assert template._remove_response_separator_overlap({
        'token_ids': [1, 9],
        'loss_scale': [1, 1]
    }, ['<end>\n']) == [[10]]
    assert template._remove_response_separator_overlap({
        'token_ids': [1, 7, 8],
        'loss_scale': [1, 1, 1]
    }, ['<pair>\n']) == [[10]]
    assert template._remove_response_separator_overlap([1, 9, 10], ['<end>\n']) == []
    no_overlap = ['<end>\n']
    assert template._remove_response_separator_overlap({'token_ids': [1, 2]}, no_overlap) is no_overlap
    assert template._remove_response_separator_overlap('text response', no_overlap) is no_overlap


def test_shared_token_backed_response_detection():
    assert get_token_backed_response_ids([1, 2]) == [1, 2]
    assert get_token_backed_response_ids({'token_ids': [3, 4], 'loss_scale': [1, 0]}) == [3, 4]
    assert get_token_backed_response_ids({'input_ids': [5, 6]}) == [5, 6]
    assert get_token_backed_response_ids({'token_ids': ['decoded']}) is None
    assert get_token_backed_response_ids('decoded response') is None


def test_rollout_trainer_scheduler_receives_template():
    import swift.rlhf_trainers.rollout_mixin as rollout_mixin

    scheduler_name = 'rollout_trainer_exact_token_probe'
    tokenizer = PrefixTokenizer()
    template = PrefixTemplate()
    trainer = SimpleNamespace(
        args=SimpleNamespace(multi_turn_scheduler=scheduler_name, max_turns=2, gym_env=None),
        processing_class=tokenizer,
        template=template)

    with patch.dict(rollout_mixin.multi_turns, {scheduler_name: RayDriverProbeScheduler}):
        rollout_mixin.RolloutTrainerMixin._prepare_scheduler(trainer)

    assert trainer.multi_turn_scheduler.tokenizer is tokenizer
    assert trainer.multi_turn_scheduler._template is template


class RayDriverProbeScheduler(RolloutScheduler):
    pass


def test_ray_driver_scheduler_preserves_deterministic_response_prefix(trainer_name):
    fake_ray_modules = {}
    try:
        import ray  # noqa: F401
    except ModuleNotFoundError:
        ray_module = ModuleType('ray')
        ray_module.__path__ = []
        runtime_env_module = ModuleType('ray.runtime_env')
        runtime_env_module.RuntimeEnv = type('RuntimeEnv', (), {})
        util_module = ModuleType('ray.util')
        util_module.__path__ = []
        scheduling_module = ModuleType('ray.util.scheduling_strategies')
        scheduling_module.PlacementGroupSchedulingStrategy = type('PlacementGroupSchedulingStrategy', (), {})
        ray_module.util = util_module
        fake_ray_modules = {
            'ray': ray_module,
            'ray.runtime_env': runtime_env_module,
            'ray.util': util_module,
            'ray.util.scheduling_strategies': scheduling_module,
        }

    with ExitStack() as stack:
        if fake_ray_modules:
            stack.enter_context(patch.dict(sys.modules, fake_ray_modules))

        import swift.ray.megatron.gkd_trainer as gkd_module
        import swift.ray.megatron.grpo_trainer as grpo_module

        scheduler_name = 'ray_driver_exact_token_probe'
        stack.enter_context(patch.dict(grpo_module.multi_turns, {scheduler_name: RayDriverProbeScheduler}))
        stack.enter_context(patch.dict(gkd_module.multi_turns, {scheduler_name: RayDriverProbeScheduler}))

        trainer_module = grpo_module if trainer_name == 'GRPOTrainer' else gkd_module
        trainer_cls = getattr(trainer_module, trainer_name)
        tokenizer = PrefixTokenizer()
        template = PrefixTemplate()
        template.tokenizer = tokenizer

        trainer = trainer_cls.__new__(trainer_cls)
        trainer.args = SimpleNamespace(multi_turn_scheduler=scheduler_name, max_turns=2, gym_env=None)
        trainer.template = template
        trainer._prepare_multi_turn()
        scheduler = trainer._multi_turn_scheduler

        assert scheduler.infer_engine is None
        assert scheduler.tokenizer is tokenizer
        assert scheduler._template is template

        request = SimpleNamespace(chat_template_kwargs={'response_prefix': '<prefix>'}, messages=[])
        response_choice = SimpleNamespace(token_ids=[11, 12])
        token_ids, loss_mask = scheduler.get_response_token_data(request, response_choice)

        assert token_ids == [9, 8, 11, 12]
        assert loss_mask == [0, 0, 1, 1]


class TestServerExactTokenIO(unittest.TestCase):

    def test_server_scheduler_preserves_exact_token_history(self):
        test_server_scheduler_preserves_exact_token_history()

    def test_server_final_turn_applies_on_turn_end_token_data(self):
        test_server_final_turn_applies_on_turn_end_token_data()

    def test_server_final_turn_clears_rollout_logprobs_returned_empty(self):
        test_server_final_turn_clears_rollout_logprobs_returned_empty()

    def test_server_final_turn_rejects_mismatched_loss_mask(self):
        test_server_final_turn_rejects_mismatched_loss_mask()

    def test_multimodal_chunk_rebuild_preserves_exact_response_tokens(self):
        test_multimodal_chunk_rebuild_preserves_exact_response_tokens()

    def test_token_backed_response_deduplicates_template_separator_overlap(self):
        test_token_backed_response_deduplicates_template_separator_overlap()

    def test_shared_token_backed_response_detection(self):
        test_shared_token_backed_response_detection()

    def test_rollout_trainer_scheduler_receives_template(self):
        test_rollout_trainer_scheduler_receives_template()

    def test_ray_driver_scheduler_preserves_deterministic_response_prefix(self):
        for trainer_name in ('GRPOTrainer', 'GKDTrainer'):
            with self.subTest(trainer_name=trainer_name):
                test_ray_driver_scheduler_preserves_deterministic_response_prefix(trainer_name)
