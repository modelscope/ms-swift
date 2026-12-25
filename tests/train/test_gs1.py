# Copyright (c) ModelScope Contributors. All rights reserved.
import dill
import json
import pytest
import random
import torch
from types import MethodType, SimpleNamespace

from swift.dataset.preprocessor.decision import DecisionAugmentConfig, GS1Preprocessor, _subsample_options


def _record():
    return {
        'request': {
            'model': 'GS1-0.8B',
            'state': {
                'balance': 18,
                'reserve': 10
            },
            'questions': {
                'choice': {
                    'type': 'choice',
                    'instructions': 'Choose the lower-cost job.',
                    'criteria': {
                        'job_a': 'Cost 2',
                        'job_b': 'Cost 12'
                    },
                },
                'truth': {
                    'type': 'noul',
                    'instructions': 'Is the balance above reserve?'
                },
                'rating': {
                    'type': 'score',
                    'instructions': 'Rate the balance.',
                    'criteria': ['Low', 'High']
                },
            },
        },
        'targets': {
            'choice': {
                'candidate_ids': ['job_b', 'job_a'],
                'distribution': [0.0, 1.0]
            },
            'truth': {
                'candidate_ids': ['false', 'true'],
                'distribution': [0.0, 1.0]
            },
            'rating': {
                'candidate_ids': ['0', '1'],
                'distribution': [0.25, 0.75]
            },
        },
    }


def test_preprocessor_preserves_native_state_criteria_and_candidate_order():
    rows = GS1Preprocessor().preprocess(_record())
    assert len(rows) == 3
    assert rows[0]['messages'][0]['content'] == '{"balance":18,"reserve":10}'
    assert rows[0]['state'] == '{"balance":18,"reserve":10}'
    assert rows[0]['criteria'] == ['{"job_a":"Cost 2","job_b":"Cost 12"}']
    assert rows[0]['options'] == [['job_a: Cost 2', 'job_b: Cost 12']]
    assert rows[0]['target_probs'] == [[1.0, 0.0]]
    assert rows[1]['target_probs'] == [[0.0, 1.0]]
    assert rows[2]['options'] == [['Low', 'High']]
    assert rows[2]['target_probs'] == [[0.25, 0.75]]


def test_gs1_state_text_is_json_encoded_once_and_instructions_cannot_be_dropped():
    preprocessor = GS1Preprocessor(augment_config=DecisionAugmentConfig(state_as_text=1.0))
    rows = preprocessor.preprocess(_record())
    assert json.loads(rows[0]['state']) == rows[0]['messages'][0]['content']
    assert rows[0]['messages'][0]['content'] == 'Balance: 18\nReserve: 10'

    preprocessor = GS1Preprocessor(augment_config=DecisionAugmentConfig(drop_instructions=0.5))
    with pytest.raises(ValueError, match='does not support drop_instructions'):
        preprocessor.preprocess(_record())


def test_gs1_option_subsampling_keeps_criteria_and_options_aligned():
    question = {
        'kind': 'choice',
        'question': 'Pick one.',
        'options': ['a: Alpha', 'b: Beta', 'c: Gamma', 'd: Delta'],
        '_gs1_criteria': {
            'a': 'Alpha',
            'b': 'Beta',
            'c': 'Gamma',
            'd': 'Delta'
        },
    }
    sampled, gold = _subsample_options(question, 2, random.Random(7), 2)
    assert len(sampled['options']) == len(sampled['_gs1_criteria']) == 2
    assert list(sampled['_gs1_criteria']) == [option.split(':', 1)[0] for option in sampled['options']]
    assert gold == sampled['options'].index('c: Gamma')


def test_gs1_fallback_options_follow_key_text_contract():
    question = GS1Preprocessor()._normalize_question({
        'type':
        'choice',
        'instructions':
        'Choose a resolution.',
        'options': [
            {
                'key': 'refund',
                'text': 'Return the payment'
            },
            {
                'key': 'replace',
                'text': 'Send another item'
            },
        ],
    })
    assert question['options'] == ['refund: Return the payment', 'replace: Send another item']
    assert question['_gs1_criteria'] == {
        'refund': 'Return the payment',
        'replace': 'Send another item',
    }


def test_gs1_template_encodes_while_model_is_detached(monkeypatch):
    import swift.template.templates.decision as decision_template
    from swift.template.template_inputs import StdTemplateInputs

    class Branch:
        suffix = (4, 5)
        candidates = ('a', 'b')

    class Compiler:

        def __init__(self, tokenizer, **kwargs):
            self.tokenizer = tokenizer
            self.kwargs = kwargs
            tokenizer.chat_template = 'compiler-local'

        def compile(self, request):
            assert request['state'] == {'battery': 18}
            return SimpleNamespace(state=(1, 2, 3), branches=(Branch(), ))

    class NativeModel:

        def decision_compiler(self, tokenizer, *, max_context):
            return Compiler(tokenizer, max_context=max_context)

    class Request:

        @staticmethod
        def model_validate(value):
            return value

    template = object.__new__(decision_template.GS1Template)
    template.model = None
    template.model_info = SimpleNamespace(model_dir='gs1-checkpoint')
    template.config = SimpleNamespace(
        inference_limits={
            'max_context': 64,
            'max_questions': 8,
            'max_request_tokens': 128,
            'max_branches': 32,
        },
        decision={},
        _name_or_path='bigai/GS1-0.8B',
    )
    template.max_length = 48
    template.processor = SimpleNamespace(chat_template='shared-template')
    monkeypatch.setattr(decision_template, 'import_module', lambda _: SimpleNamespace(DecisionRequest=Request))
    template.model = NativeModel()
    template.model = None
    encoded = template._encode(
        StdTemplateInputs(
            messages=[{
                'role': 'user',
                'content': '{"battery":18}'
            }],
            extra_kwargs={
                'kinds': ['choice'],
                'questions': ['Choose a job.'],
                'options': [['a', 'b']],
                'state': ['{"battery":18}'],
                'criteria': ['{"a":"Job A","b":"Job B"}'],
            },
        ))
    assert encoded['input_ids'] == [1, 2, 3, 4, 5]
    assert encoded['decision_meta']['kinds'] == [1]
    assert template.processor.chat_template == 'shared-template'
    state = template.__getstate__()
    assert '_gs1_model' not in state
    assert '_gs1_compiler' not in state
    assert state['_gs1_compile_identity'] == ('bigai/GS1-0.8B', None, 48)

    class UnserializableModel:

        def __reduce__(self):
            raise AssertionError('The dataset fingerprint must not serialize the model.')

    template._gs1_model = UnserializableModel()
    dill.dumps(template)


@pytest.mark.parametrize('mode', ['train', 'transformers'])
def test_gs1_collator_aligns_labels_and_native_branches(mode):
    import swift.template.templates.decision as decision_template

    template = object.__new__(decision_template.GS1Template)
    template.mode = mode
    template.task_type = 'decision'
    template.packing = False
    template.remove_unused_columns = True
    template.padding_side = 'left'
    template.processor = SimpleNamespace(pad_token_id=0)
    template.use_megatron = False
    template.padding_free = False
    template.sequence_parallel_size = 1
    batch = [
        {
            'input_ids': [1, 2, 3],
            'decision_meta': {
                'n_options': [2],
                'kinds': [1],
                'gs1_branches': ['long']
            },
            'target_probs': [[0.75, 0.25]],
        },
        {
            'input_ids': [4, 5],
            'decision_meta': {
                'n_options': [3],
                'kinds': [2],
                'gs1_branches': ['short']
            },
            'target_probs': None,
        },
    ]
    result = template.data_collator(batch)
    assert result['input_ids'].tolist() == [[1, 2, 3], [0, 4, 5]]
    assert result['attention_mask'].tolist() == [[1, 1, 1], [0, 1, 1]]
    if mode == 'train':
        assert result['position_ids'].tolist() == [[0, 1, 2], [0, 0, 1]]
    assert result['decision_meta']['kinds'] == [1, 2]
    assert result['decision_meta']['gs1_branches'] == ['long', 'short']
    torch.testing.assert_close(result['labels'], torch.tensor([[0.75, 0.25, 0.0], [0.0, 0.0, 0.0]]))


def test_gs1_collator_requires_cli_left_padding():
    import swift.template.templates.decision as decision_template

    template = object.__new__(decision_template.GS1Template)
    template.padding_side = 'right'
    with pytest.raises(ValueError, match='padding_side=left'):
        template._data_collator([], padding_to=None)


def test_gs1_loader_preserves_native_inference_and_freezes_calibrator(monkeypatch):
    import swift.model.models.decision as decision_model

    class FakeModel(torch.nn.Module):

        def __init__(self):
            super().__init__()
            self.calibrator = torch.nn.Linear(1, 1)

        def forward(self, input_ids, labels=None, **kwargs):
            if kwargs.get('branches'):
                return SimpleNamespace(logits=torch.ones((len(kwargs['branches']), 2)))
            return {'native': input_ids}

    model = FakeModel()
    monkeypatch.setattr(decision_model.ModelLoader, 'get_model', lambda *args, **kwargs: model)
    monkeypatch.setattr(decision_model, 'get_original_forward', lambda instance: instance.forward)

    def patch_forward(instance, function):
        instance.forward = MethodType(function, instance)

    monkeypatch.setattr(decision_model, 'patch_module_forward', patch_forward)
    loader = object.__new__(decision_model.GS1ModelLoader)
    wrapped = loader.get_model('unused', None, None, {})
    assert not any(parameter.requires_grad for parameter in wrapped.calibrator.parameters())
    ids = torch.tensor([[1, 2]])
    assert wrapped(input_ids=ids)['native'] is ids
    output = wrapped(
        input_ids=ids,
        decision_meta={
            'gs1_branches': [{
                'branch': object(),
                'state_length': 1
            }],
            'n_options': [2],
            'kinds': [1],
            'counts': [1],
        },
    )
    assert output.logits.shape == (1, 2)


def test_gs1_training_hook_keeps_calibrator_frozen_after_full_tuner_setup():
    from swift.tuner_plugin.gs1 import prepare_gs1_model

    model = SimpleNamespace(calibrator=torch.nn.Linear(2, 2))
    for parameter in model.calibrator.parameters():
        parameter.requires_grad_(True)

    assert prepare_gs1_model(SimpleNamespace(model_type='gs1'), model) is model
    assert not any(parameter.requires_grad for parameter in model.calibrator.parameters())


@pytest.mark.parametrize('distribution', [[0.1, 0.1], [-0.1, 1.1], [float('nan'), 0.0]])
def test_preprocessor_rejects_invalid_target_distribution(distribution):
    row = _record()
    row['targets']['choice']['distribution'] = distribution
    with pytest.raises(ValueError, match='target distribution'):
        GS1Preprocessor().preprocess(row)


def test_decision_accuracy_ignores_empty_target_rows():
    from swift.trainers.decision_trainer import ScoringTrainer

    class Metric:

        def __init__(self):
            self.values = []

        def update(self, values):
            self.values.append(values.detach().clone())

    trainer = object.__new__(ScoringTrainer)
    trainer.model = SimpleNamespace(training=False)
    trainer.custom_metrics = {mode: {'acc': Metric(), 'record_acc': Metric()} for mode in ('train', 'eval')}
    outputs = SimpleNamespace(
        logits=torch.tensor([[1., 0.], [0., 1.], [0., 2.]]),
        option_mask=torch.tensor([[False, False], [True, True], [True, True]]),
        counts=torch.tensor([3]),
    )
    labels = torch.tensor([[0., 0.], [0., 0.], [0., 1.]])

    trainer._compute_acc(outputs, labels)

    torch.testing.assert_close(trainer.custom_metrics['eval']['acc'].values[0], torch.tensor([1.]))
    torch.testing.assert_close(trainer.custom_metrics['eval']['record_acc'].values[0], torch.tensor([1.]))
