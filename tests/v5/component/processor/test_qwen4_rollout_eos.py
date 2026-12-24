# Copyright (c) ModelScope Contributors. All rights reserved.
"""Qwen4 rollout supervision, without a model download."""
import pytest


@pytest.fixture(params=['v4', 'v5'])
def rollout_template(request):
    if request.param == 'v4':
        from swift.template import TEMPLATE_MAPPING
        from swift.template.template_inputs import StdTemplateInputs
        kwargs = {}
    else:
        from swift.dev.template.inputs import StdTemplateInputs
        from swift.dev.template.register import TEMPLATE_MAPPING, _ensure_registered
        _ensure_registered()
        kwargs = {'media_types': frozenset()}

    meta = TEMPLATE_MAPPING['qwen4_moe']

    class Template(meta.template_cls):
        _think_o_id = 7
        _think_c_id = 8
        _im_end_id = 9

        def _data_ids(self, text):
            return [1] if text else []

        def _tokenize(self, text, **kwargs):
            return [self._im_end_id if c == '#' else 2 for c in text.replace('<|im_end|>', '#')]

        def encode(self, row, **kwargs):
            inputs = StdTemplateInputs.from_dict(row)
            self._swift_prepare_inputs(inputs)
            contexts, scales, _ = self._swift_encode(inputs)
            tokens, labels, _ = self._encode_context_list(contexts, scales)
            return {'input_ids': tokens, 'labels': labels}

    template = Template(None, meta, **kwargs)
    template.set_mode('train')
    return template


@pytest.mark.parametrize('ids,mask,add_eos,expected', [
    ([3, 4], [1, 1], False, [3, 4]),
    ([3, 4], [0, 0], False, []),
    ([3, 4, 9], [1, 1, 0], False, [3, 4]),
    ([3, 4, 9], [1, 1, 1], False, [3, 4, 9]),
    ([3, 4, 9], [1, 1, 0], True, [3, 4]),
    ([3, 4], [1, 1], None, [3, 4, 9]),
    ([3, 4], [1, 1], 'auto', [3, 4, 9]),
])
def test_rollout_eos(rollout_template, ids, mask, add_eos, expected):
    response = {'role': 'assistant', 'content': {'token_ids': ids, 'loss_scale': mask}}
    encoded = rollout_template.encode({'messages': [response], 'add_eos': add_eos})
    assert [i for i in encoded['labels'] if i != -100] == expected
    # The first end token closes the reasoning-effort instruction.
    assert encoded['input_ids'].count(9) == 1 + int(9 in ids or add_eos is not False)


def test_intermediate_end_is_context(rollout_template):
    first = {'role': 'assistant', 'content': [3]}
    last = {'role': 'assistant', 'content': [4]}
    messages = [first, {'role': 'tool', 'content': 'result'}, last]
    encoded = rollout_template.encode({'messages': messages, 'add_eos': False})
    tokens = encoded['input_ids']
    assert tokens[tokens.index(3) + 1] == rollout_template._im_end_id
    assert tokens[-1] == 4
    assert [i for i in encoded['labels'] if i != -100] == [3, 4]


def test_opsd_teacher_and_student_share_response_mask(rollout_template):
    from swift.rl_core.data import GKDSample
    from swift.rlhf_trainers.gkd_helpers import encode_gkd_samples

    prompt = {'role': 'user', 'content': 'Question'}
    reply = {'role': 'assistant', 'content': 'Answer'}
    sample = GKDSample(
        messages=[prompt, reply],
        teacher_prompt='Additional context',
        response_token_ids=[[3, 4, 9]],
        response_loss_mask=[[1, 1, 0]],
        add_eos=False)
    students, teachers, has_opsd = encode_gkd_samples([sample], rollout_template)
    assert has_opsd
    for row in (students[0], teachers[0]):
        assert [i for i in row['labels'] if i != -100] == [3, 4]


@pytest.fixture
def inference_template(rollout_template):
    from swift.dev.template.base import _rendering

    # v4 reads the template mode, while v5 scopes it to the encode call.
    rollout_template.set_mode('transformers')
    with _rendering('transformers'):
        assert not rollout_template.is_training
        yield rollout_template


@pytest.mark.parametrize('kwargs,closed', [
    ({}, False),
    ({
        'add_eos': None
    }, False),
    ({
        'add_eos': False
    }, False),
    ({
        'add_eos': True
    }, True),
])
@pytest.mark.parametrize('content', ['partial', [3, 4]])
def test_inference_continues_last_assistant(inference_template, kwargs, closed, content):
    messages = [{'role': 'assistant', 'content': content}]
    tokens = inference_template.encode({'messages': messages, **kwargs})['input_ids']
    # The reasoning-effort instruction already has its own end token.
    assert tokens.count(inference_template._im_end_id) == 1 + int(closed)
    if not closed:
        assert tokens[-1] == (4 if isinstance(content, list) else 1)


def test_inference_preserves_sampled_end(inference_template):
    response = {'role': 'assistant', 'content': [3, 4, 9]}
    tokens = inference_template.encode({'messages': [response]})['input_ids']
    assert tokens[tokens.index(4) + 1:].count(inference_template._im_end_id) == 1
