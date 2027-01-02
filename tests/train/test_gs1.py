# Copyright (c) ModelScope Contributors. All rights reserved.
import dill
import json
import os
import pytest
import torch
from types import SimpleNamespace

from swift.dataset.preprocessor.decision import DecisionAugmentConfig, GS1Preprocessor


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
    record = _record()
    record['request']['questions']['choice']['criteria'].update({'c': 'Gamma', 'd': 'Delta'})
    record['targets']['choice'] = {'candidate_ids': ['job_b', 'job_a', 'c', 'd'], 'distribution': [0., 0., 1., 0.]}
    row = GS1Preprocessor(augment_config=DecisionAugmentConfig(subsample_options=2)).preprocess(record)[0]
    criteria = json.loads(row['criteria'][0])
    assert len(criteria) == 2
    assert row['options'][0] == [f'{k}: {v}' for k, v in criteria.items()]
    assert row['target_probs'][0][list(criteria).index('c')] == 1.


def _template(**kwargs):
    from swift.template.templates.decision import GS1Template, QwenTemplateMeta
    template = GS1Template(None, QwenTemplateMeta('gs1'), **kwargs)
    template.task_type = 'decision'
    template.processor = SimpleNamespace(pad_token_id=0)
    return template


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

    template = _template()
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
    inputs = StdTemplateInputs(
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
    )
    encoded = template._encode(inputs)
    assert encoded['input_ids'] == [1, 2, 3, 4, 5]
    assert encoded['decision_meta']['kinds'] == [1]
    assert template.processor.chat_template == 'shared-template'
    template.max_length = 4
    with pytest.raises(decision_template.MaxLengthError, match='Cannot truncate'):
        template._encode(inputs)
    template.max_length = 5
    inputs.extra_kwargs['target_probs'] = [[1.0]]
    with pytest.raises(ValueError, match='target width'):
        template._encode(inputs)
    inputs.extra_kwargs.pop('target_probs')
    template.set_mode('train')
    with pytest.raises(ValueError, match='requires target'):
        template._encode(inputs)
    template.set_mode('transformers')
    Branch.candidates = ('b', 'a')
    with pytest.raises(ValueError, match='ordered question options'):
        template._encode(inputs)
    state = template.__getstate__()
    assert state['_gs1_model'] is None
    assert state['_gs1_compiler'] is template._gs1_compiler

    class UnserializableModel:

        def __reduce__(self):
            raise AssertionError('The dataset fingerprint must not serialize the model.')

    template._gs1_model = template.dummy_model = template._deepspeed_initialize = UnserializableModel()
    template._handles = [template._gs1_model]
    restored = dill.loads(dill.dumps(template))
    assert restored.model is restored.dummy_model is restored._deepspeed_initialize is None
    assert restored._handles == []
    assert restored._gs1_compiler.tokenizer.chat_template == 'compiler-local'


@pytest.mark.parametrize('mode', ['train', 'transformers'])
def test_gs1_collator_aligns_labels_and_native_branches(mode):
    template = _template(padding_side='left' if mode == 'train' else 'right')
    template.set_mode(mode)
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
    assert result['position_ids'].tolist() == [[0, 1, 2], [0, 0, 1]]
    assert result['decision_meta']['kinds'] == [1, 2]
    assert result['decision_meta']['gs1_branches'] == ['long', 'short']
    torch.testing.assert_close(result['labels'], torch.tensor([[0.75, 0.25, 0.0], [0.0, 0.0, 0.0]]))


def test_gs1_collator_requires_cli_left_padding():
    template = _template()
    template.set_mode('train')
    with pytest.raises(ValueError, match='padding_side=left'):
        template._data_collator([], padding_to=None)


def test_gs1_loader_preserves_native_inference_and_checks_width(monkeypatch):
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
    from swift.model.model_meta import ModelInfo
    info = ModelInfo('gs1', 'unused', torch.float32, 128, None, None)
    loader = decision_model.GS1ModelLoader(info, None, model_kwargs={})
    wrapped = loader.get_model('unused', None, None, {})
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
            'max_opt': 2,
        },
    )
    assert output.logits.shape == (1, 2)
    with pytest.raises(ValueError, match='expected logits'):
        wrapped(input_ids=ids, decision_meta={'gs1_branches': [{'branch': object(), 'state_length': 1}], 'max_opt': 3})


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
    from swift.trainers.decision_trainer import ScoringTrainer, _DecisionAccuracy

    metrics = {name: _DecisionAccuracy(nan_value=None, device='cpu') for name in ('acc', 'record_acc')}
    trainer = SimpleNamespace(model=SimpleNamespace(training=False), custom_metrics={'eval': metrics})
    outputs = SimpleNamespace(
        logits=torch.tensor([[1., 0.], [0., 1.], [0., 2.], [2., 0.], [1., 0.]]),
        option_mask=torch.tensor([[False, False]] + [[True, True]] * 4),
        counts=torch.tensor([1, 2, 2]),
    )
    labels = torch.tensor([[0., 0.], [0., 0.], [0., 1.], [0., 1.], [1., 0.]])
    ScoringTrainer._compute_acc(trainer, outputs, labels)
    assert metrics['acc'].compute()['value'] == pytest.approx(2 / 3)
    assert metrics['record_acc'].compute()['value'] == 0.5


def test_fallback_preserves_literal_state_and_score_order():
    row = GS1Preprocessor().preprocess({
        'state': '123',
        'instructions': 'Rate it.',
        'type': 'score',
        'criteria': ['Low', 'Medium', 'High'],
        'gold': 2
    })[0]
    assert json.loads(row['state']) == '123'
    assert json.loads(row['criteria'][0]) == ['Low', 'Medium', 'High']
    assert row['target_probs'] == [[0., 0., 1.]]


class _EncodeBatch:

    def __init__(self, template):
        self.template = template

    def __call__(self, rows):
        assert self.template.model is None
        return self.template.data_collator([self.template.encode(row) for row in rows])


@pytest.mark.skipif(not os.getenv('GS1_TEST_MODEL'), reason='Requires a local native GS1 checkpoint')
def test_native_gs1_workers_and_batch_parity(monkeypatch):
    from datasets import Dataset
    from datasets.fingerprint import Hasher
    from importlib import import_module
    from torch.utils.data import DataLoader

    from swift.dataset.utils import AddLengthPreprocessor
    from swift.model import get_model_processor
    from swift.template import get_template

    model, processor = get_model_processor(
        os.environ['GS1_TEST_MODEL'],
        model_type='gs1',
        task_type='decision',
        torch_dtype=torch.float32,
        device_map='cpu')
    template = get_template(processor)
    template.model = model
    record = _record()
    request = record['request']
    request['state'] = 'Battery 18, reserve 10.'
    request['questions']['rating']['criteria'] = ['Low', 'Medium', 'High']
    record['targets']['rating'] = {'candidate_ids': ['2', '1', '0'], 'distribution': [0.75, 0.25, 0.]}
    rows = GS1Preprocessor().preprocess(record)
    batch = template.data_collator([template.encode(row) for row in rows])

    compiler = model.decision_compiler(template.tokenizer)
    package = type(compiler).__module__.rsplit('.', 1)[0]
    request_type = import_module(f'{package}.schema').DecisionRequest
    branches = []
    for question in request['questions'].values():
        compiled = compiler.compile(request_type(model='gs1', state=request['state'], questions={'q0': question}))
        branches.append((compiled.state, compiled.branches[0]))
    expected = import_module(f'{package}.compiler').prepare_batch(model, branches, template.tokenizer.pad_token_id)
    torch.testing.assert_close(batch['input_ids'], expected.ids)
    torch.testing.assert_close(batch['attention_mask'].bool(), expected.valid)
    torch.testing.assert_close(batch['position_ids'], expected.positions)
    with torch.no_grad():
        result = model(**batch)
        assert result.option_mask.tolist() == [[True, True, False], [True, True, False], [True, True, True]]
        for i, logits in enumerate(expected.forward(model)):
            torch.testing.assert_close(result.logits[i, :len(logits)], logits)

    # Exercise the native scalar-temperature path even with the identity-calibrated 0.8B checkpoint.
    with monkeypatch.context() as patch, torch.no_grad():
        calibrator = import_module(f'{package}.schema').Calibrator({'mode': 'scalar_temperature'})
        calibrator.beta.fill_(0.25)
        patch.setattr(model, 'calibrator', calibrator)
        expected_probs = model.probabilities(result.logits, result.option_mask).p_final
        predictions, _ = template._decode_decision(result, 0)
        for i, record in enumerate(predictions):
            torch.testing.assert_close(torch.tensor(record[0]['probs']), expected_probs[i][result.option_mask[i]])

    fingerprint = Hasher.hash(template)
    template.model = None
    assert Hasher.hash(template) == fingerprint
    mapped = AddLengthPreprocessor(template=template)(
        Dataset.from_list(rows), num_proc=2, load_from_cache_file=False, strict=True)
    assert list(mapped['lengths']) == [[len(state) + len(branch.suffix)] for state, branch in branches]
    template.model = model
    template.set_mode('train')
    template.padding_side = 'left'
    loader = DataLoader(
        rows, batch_size=3, num_workers=1, multiprocessing_context='spawn', collate_fn=_EncodeBatch(template))
    train_batch = next(iter(loader))
    torch.testing.assert_close(train_batch['position_ids'], expected.positions)
    torch.testing.assert_close(train_batch['labels'], torch.tensor([[1., 0., 0.], [0., 1., 0.], [0., 0.25, 0.75]]))

    # A tighter runtime limit must never slice a branch already compiled with a larger budget.
    template.max_length = len(branches[0][0]) + len(branches[0][1].suffix) - 1
    for strategy in ('left', 'right'):
        template.truncation_strategy = strategy
        with pytest.raises(ValueError, match='Cannot truncate'):
            template.encode(rows[0])


def test_gs1_arrow_questions_ignore_absent_pairs_only():
    from datasets import Dataset

    first, second = _record(), _record()
    del first['request']['questions']['truth'], first['targets']['truth']
    del second['request']['questions']['rating'], second['targets']['rating']
    dataset = Dataset.from_list([first, second])
    processor = GS1Preprocessor()
    assert [r['kinds'] for r in processor.preprocess(dataset[0])] == [['choice'], ['score']]
    assert [r['kinds'] for r in processor.preprocess(dataset[1])] == [['choice'], ['noul']]
    bad = dataset[0]
    bad['targets']['choice'] = None
    with pytest.raises(ValueError, match='target IDs'):
        processor.preprocess(bad)


@pytest.mark.parametrize('kind,criteria', [('choice', {
    'a': {
        'cost': 1
    },
    'b': None
}), ('score', [{
    'level': 'low'
}, ['high']])])
def test_gs1_fallback_keeps_structured_criteria(kind, criteria):
    row = GS1Preprocessor().preprocess(dict(state='x', instructions='Judge.', type=kind, criteria=criteria, gold=1))[0]
    assert json.loads(row['criteria'][0]) == criteria
    assert row['target_probs'] == [[0., 1.]]


@pytest.mark.parametrize('gold', [[0., 0., 0.], [1., 1., 1.], [float('nan'), 0., 1.], [-1., 1., 1.]])
def test_gs1_validate_before_sampling(gold):
    processor = GS1Preprocessor(augment_config=DecisionAugmentConfig(subsample_options=2))
    with pytest.raises(ValueError, match='target distribution'):
        processor.preprocess(dict(state='x', instructions='Pick.', type='choice', options=['a', 'b', 'c'], gold=gold))


def test_gs1_inference_without_targets():
    record = _record()
    del record['targets']
    rows = GS1Preprocessor().preprocess(record)
    assert len(rows) == 3 and all('target_probs' not in row for row in rows)
    record['targets'] = {}
    with pytest.raises(ValueError, match='target IDs'):
        GS1Preprocessor().preprocess(record)


def test_gs1_decoding_uses_temperature_without_changing_training_logits():
    from swift.model.decision_head import ScoringOutput
    template = _template()
    template._gs1_model = SimpleNamespace(calibrator=lambda: 2.)
    logits = torch.tensor([[2., 0., 100.]])
    output = ScoringOutput(logits=logits.clone(), option_mask=torch.tensor([[True, True, False]]))
    predictions, _ = template._decode_decision(output, 0)
    assert predictions[0][0]['probs'] == pytest.approx([0.73105858, 0.26894142])
    torch.testing.assert_close(output.logits, logits)


def test_gs1_fallback_rejects_fractional_label():
    with pytest.raises(ValueError, match='integer'):
        GS1Preprocessor().preprocess(dict(state='x', instructions='Pick.', type='choice', options=['a', 'b'], gold=0.8))


def test_gs1_choice_list_alias_and_noul_descriptions():
    processor = GS1Preprocessor()
    row = processor.preprocess(dict(state='x', instructions='Pick.', type='choice', criteria=['A', 'B'], gold=1))[0]
    assert json.loads(row['criteria'][0]) == {'A': None, 'B': None}
    record = _record()
    record['request']['questions']['truth']['criteria'] = {'true': 'Yes', 'false': 'No'}
    assert processor.preprocess(record)[1]['options'] == [['No', 'Yes']]
