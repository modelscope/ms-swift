# Copyright (c) ModelScope Contributors. All rights reserved.
import math
import pytest
import torch
from collections import defaultdict
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast
from types import SimpleNamespace
from unittest.mock import patch

from swift.rl_core.data import GRPOSample
from swift.rlhf_trainers.grpo_trainer import GRPOTrainer
from swift.template import get_template


@pytest.mark.parametrize('use_gym_env, expected', [(True, ['gym_reward']), (False, []), (None, [])])
def test_transformers_rollout_gym_reward(use_gym_env, expected):
    trainer = object.__new__(GRPOTrainer)
    trainer.args = SimpleNamespace(use_vllm=False, use_gym_env=use_gym_env, reward_weights=None)
    trainer.accelerator = SimpleNamespace(device=torch.device('cpu'))
    trainer.model = object()
    trainer.template = SimpleNamespace()
    with patch('swift.rlhf_trainers.rollout_mixin.TransformersEngine'):
        trainer._prepare_vllm()
    trainer._prepare_rewards([])
    assert trainer.reward_func_names == expected


@pytest.mark.parametrize('dynamic', [False, True])
@pytest.mark.parametrize('training', [False, True])
def test_missing_task_does_not_poison_logging_window(dynamic, training):
    trainer = object.__new__(GRPOTrainer)
    trainer.model = torch.nn.Linear(1, 1).train(training)
    trainer.accelerator = SimpleNamespace(device=torch.device('cpu'))
    trainer.num_generations = trainer.num_generations_eval = 2
    trainer.dynamic_num_samples = dynamic
    trainer.kl_in_reward = False
    trainer.beta = 0.0
    trainer.reward_weights = torch.ones(2)
    trainer.reward_func_names = ['task_a', 'task_b']
    trainer.advantage_estimator = 'grpo'
    trainer.scale_rewards = 'group'
    trainer._metrics = {'train': defaultdict(list), 'eval': defaultdict(list)}
    trainer._logs = {'rewards': defaultdict(list)}
    samples = [SimpleNamespace(prompt_id='p', request_id='a'), SimpleNamespace(prompt_id='p', request_id='b')]
    batches = [[[1., float('nan')], [3., float('nan')]], [[float('nan'), 2.], [float('nan'), 4.]],
               [[5., float('nan')], [7., float('nan')]]]
    for batch in batches:
        rewards = torch.tensor(batch)
        current_samples = samples
        if dynamic:
            rewards = rewards.repeat_interleave(2, dim=0)
            current_samples = [sample for sample in samples for _ in range(2)]
        advantages = trainer._compute_advantages(current_samples, rewards, [])
        assert torch.isfinite(advantages).all()
    metrics = trainer._metrics['train' if training else 'eval']
    assert metrics['rewards/task_a/mean'] == [2.0, 6.0], metrics
    assert metrics['rewards/task_b/mean'] == [3.0], metrics
    assert metrics['rewards/task_a/std'] == pytest.approx([math.sqrt(2), math.sqrt(2)])
    assert metrics['rewards/task_b/std'] == pytest.approx([math.sqrt(2)])
    assert all(math.isfinite(value) for values in metrics.values() for value in values), metrics
    assert math.isclose(sum(metrics['rewards/task_a/mean']) / 2, 4.0)


@pytest.fixture
def rlpr_trainer():
    words = ['<pad>', '<unk>', '<eos>', 'question', 'good', 'bad', 'a', 'b']
    backend = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token='<unk>'))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token='<pad>', eos_token='<eos>', unk_token='<unk>')
    tok.add_tokens(['<think>', '</think>', '<answer>'])
    tok.model_info = SimpleNamespace(config=SimpleNamespace(), task_type='causal_lm', max_model_len=128)
    tok.model_meta = SimpleNamespace(is_multimodal=False)

    class Policy(torch.nn.Module):
        direction = 1

        def forward(self, input_ids, attention_mask, use_cache=True, logits_to_keep=0):
            assert not self.training and not torch.is_grad_enabled() and not use_cache
            assert torch.equal(attention_mask.bool(), input_ids != tok.pad_token_id)
            ids = tok.get_vocab()
            assert (input_ids == ids['question']).sum(1).eq(1).all()
            signal = ((input_ids == ids['good']).int() - (input_ids == ids['bad']).int()).cumsum(1) * self.direction
            logits = torch.zeros(*input_ids.shape, len(tok))
            logits[:, :, ids['a']] = signal * (input_ids == ids['<answer>']) * math.log(4)
            logits[:, :, ids['b']] = signal * (input_ids == ids['a']) * math.log(9)
            return SimpleNamespace(logits=logits[:, -logits_to_keep:])

    trainer = object.__new__(GRPOTrainer)
    trainer.template = get_template(tok, template_type='default', use_chat_template=False)
    trainer.template.set_mode('train')
    trainer.model = Policy()
    trainer.model_kwarg_keys = {'use_cache', 'logits_to_keep'}
    trainer.args = SimpleNamespace(
        reward_weights=None, per_device_train_batch_size=3, per_device_eval_batch_size=1, report_to=[])
    trainer.accelerator = SimpleNamespace(device=torch.device('cpu'), is_main_process=True)
    trainer.is_multimodal = trainer.enable_server_multi_turn = trainer.use_gym_env = trainer.dynamic_num_samples = False
    trainer.multi_turn_scheduler = trainer.state = None
    return trainer


@pytest.mark.parametrize('training', [True, False])
def test_rlpr_policy_reward(rlpr_trainer, training):
    trainer = rlpr_trainer
    trainer.model.train(training)
    trainer.model.frozen = torch.nn.Dropout().eval()
    if not training:
        trainer.model_kwarg_keys.remove('logits_to_keep')
    rewards = ['rlpr', lambda completions, **kw: [1.] * len(completions)]
    trainer._prepare_rewards(rewards)
    assert rewards[0] == 'rlpr'
    responses = [
        '<think>good</think>\n<answer>bad</answer>', '<think>bad</think><answer>good</answer>',
        '<think>good</think><answer>good</answer>', '<answer>good</answer></think>', '<think></think>bad',
        'good</think><answer>bad</answer>'
    ]
    samples = []
    for i, response in enumerate(responses):
        messages = [{'role': 'user', 'content': 'question'}, {'role': 'assistant', 'content': response}]
        row = {'messages': messages, 'solution': 'a b' if i < 2 else 'a'}
        if i == 5:
            row['chat_template_kwargs'] = {'response_prefix': '<think>'}
        samples.append(GRPOSample.from_row(row))
    values = trainer._compute_rewards_per_func(samples)
    # All V logits are zero in the direct branch. The conditioned target weights are 4 and 9.
    v = len(trainer.template.tokenizer)
    one = 4 / (v + 3) - 1 / v
    two = (4 / (v + 3) + 9 / (v + 8)) / 2 - 1 / v
    assert values[:, 0].tolist() == pytest.approx([two, 0., one, 0., 0., one])
    assert values[:, 1].tolist() == [1.] * len(samples)
    trainer.model.direction = -1
    assert trainer._compute_rewards_per_func(samples)[:, 0].tolist() == pytest.approx([0., two, 0., 0., 0., 0.])
    assert trainer.model.training == training
    assert not trainer.model.frozen.training
    assert trainer.template.mode == 'train'


def test_rlpr_empty_batch(rlpr_trainer):
    rlpr_trainer._prepare_rewards(['rlpr'])
    with patch.object(rlpr_trainer.model, 'forward') as forward:
        assert rlpr_trainer._compute_rewards_per_func([]).shape == (0, 1)
        forward.assert_not_called()
    with pytest.raises(ValueError, match='messages'):
        rlpr_trainer.reward_funcs[0](['<think>good</think>'], solution=['a'])


def test_rlpr_invalid_inputs(rlpr_trainer):
    trainer = rlpr_trainer
    trainer._prepare_rewards(['rlpr'])
    messages = [{'role': 'user', 'content': 'question'}, {'role': 'assistant', 'content': '<think>good</think>'}]
    sample = GRPOSample.from_row({'messages': messages})
    with pytest.raises(ValueError, match='solution'):
        trainer._compute_rewards_per_func([sample])
    sample.extra['solution'] = 'a ' * 130
    with pytest.raises(ValueError, match='context length'):
        trainer._compute_rewards_per_func([sample])
    sample.extra['solution'] = 'a'
    with patch.object(trainer.model, 'forward', side_effect=RuntimeError('policy failed')):
        with pytest.raises(RuntimeError, match='policy failed'):
            trainer._compute_rewards_per_func([sample])
    assert trainer.model.training
    trainer.multi_turn_scheduler = object()
    with pytest.raises(ValueError, match='single-turn'):
        trainer._prepare_rewards(['rlpr'])


def test_rlpr_answer_format(rlpr_trainer):
    trainer = rlpr_trainer
    trainer._prepare_rewards(['rlpr'])
    valid = [
        '<think>good</think><answer>a</answer>', '<think>good</think> b',
        '  <think>\ngood\n</think>\n\n<answer>bad</answer>  ', '<think>good</think>0'
    ]
    invalid = [
        '<think>good</think>', '<think>good</think><answer>', '<think>good</think><answer> </answer>',
        '<think>good</think><answer>a', '<think>good</think>a</answer>',
        '<think>good</think><answer>a</answer><answer>b</answer>', '<think>good<think>b</think></think>a'
    ]
    samples = []
    for text in valid + invalid:
        messages = [{'role': 'user', 'content': 'question'}, {'role': 'assistant', 'content': text}]
        samples.append(GRPOSample.from_row({'messages': messages, 'solution': 'a'}))
    values = trainer._compute_rewards_per_func(samples)[:, 0].tolist()
    assert values[0] > 0
    assert values[:len(valid)] == pytest.approx([values[0]] * len(valid))
    assert values[len(valid):] == [0.] * len(invalid)


def test_rlpr_truncated_answer_marker(rlpr_trainer):
    trainer = rlpr_trainer
    trainer._prepare_rewards(['rlpr'])
    # A length-limited rollout may end after just the first token of the opening tag.
    cases = [('<', 'length'), ('<an', 'length'), ('<answe', 'length'), ('<', 'stop'), ('a', 'length'),
             ('<answer><</answer>', 'length'), ('<answer>a</answer>', 'length')]
    samples = []
    for answer, reason in cases:
        text = 'good</think>\n' + answer
        messages = [{'role': 'user', 'content': 'question'}, {'role': 'assistant', 'content': text}]
        samples.append(
            GRPOSample.from_row({
                'messages': messages,
                'solution': 'a',
                'finish_reason': reason,
                'chat_template_kwargs': {
                    'response_prefix': '<think>'
                }
            }))
    rewards = trainer._compute_rewards_per_func(samples)[:, 0].tolist()
    assert rewards[:3] == [0.] * 3
    assert rewards[3] > 0
    assert rewards[3:] == pytest.approx([rewards[3]] * 4)
    with pytest.raises(ValueError, match='truncation flag'):
        trainer.reward_funcs[0](['x'], messages=[[]], solution=['a'], is_truncated=[])


def test_rlpr_probability_shift(rlpr_trainer):
    # A shared logit offset should not erase a small probability difference near one.
    trainer = rlpr_trainer
    trainer._prepare_rewards(['rlpr'])
    score = trainer.reward_funcs[0]._score
    logits = torch.tensor([[[0., -14.]], [[0., -13.]]])
    expected = logits.double().softmax(-1)[:, 0, 0]
    for offset in (0., 32., 64.):
        with patch.object(trainer.model, 'forward', return_value=SimpleNamespace(logits=logits + offset)):
            values = score(trainer.model, [([1], [0]), ([1], [0])])
        assert (values[0] - values[1]).item() == pytest.approx((expected[0] - expected[1]).item(), abs=1e-7)


def test_rlpr_long_reference(rlpr_trainer):
    trainer = rlpr_trainer
    trainer._prepare_rewards(['rlpr'])
    logits = torch.zeros(1, 129, 2, dtype=torch.bfloat16)
    logits[0, -1, 1] = 5.
    expected = (128 * 0.5 + logits[0, -1].double().softmax(-1)[1].item()) / 129
    with patch.object(trainer.model, 'forward', return_value=SimpleNamespace(logits=logits)):
        value = trainer.reward_funcs[0]._score(trainer.model, [([1], [0] * 128 + [1])])
    assert value.dtype == torch.float32
    assert value.item() == pytest.approx(expected, abs=1e-7)
