# Copyright (c) ModelScope Contributors. All rights reserved.
"""Labels/masks are asserted in INPUT (unrolled) order; stored next-token order is that rolled left by one."""

import pytest
from pathlib import Path
from twinkle.template.contract import engine_input_ids

from swift.dev.template.base import MaxLengthError, Template
from swift.dev.template.conventions import is_bookkeeping_key, model_payload_keys
from swift.dev.template.meta import TemplateMeta
from swift.dev.template.output import OutputCodec

IGNORE = -100


class _Tokenizer:

    @staticmethod
    def encode(text, **kwargs):
        return [ord(char) for char in text]

    @staticmethod
    def decode(ids, **kwargs):
        return ' '.join(map(str, ids))


class _Contract(Template):
    tokenizer = _Tokenizer()
    placeholder_tokens = []
    template_meta = TemplateMeta('dummy', prefix=[], prompt=[], chat_sep=[])
    enable_thinking = False
    media_types = frozenset()

    def __init__(self, max_length=None, truncation_strategy='raise'):
        self.max_length = max_length
        self.truncation_strategy = truncation_strategy
        self.output_codec = OutputCodec()

    def decode_generate_ids(self, generate_ids, **kwargs):
        return self.tokenizer.decode(generate_ids, **kwargs)


def _unroll(values):
    return values[-1:] + values[:-1]


def _prompt():
    """An INFER-encoded prompt: ids only, no labels."""
    return {'input_ids': [1, 2, 3], 'messages': [{'role': 'user', 'content': 'q'}]}


def test_tools_require_an_agent_parser():
    prompt = _prompt()
    prompt['tools'] = [{'type': 'function', 'function': {'name': 'search', 'parameters': {}}}]
    with pytest.raises(RuntimeError, match='no tool-call parser'):
        _Contract().append_completion(prompt, [10])


# ---- append roles ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    'appended_as, labels_tail, mask_tail',
    [
        ('completion', [10, 11], [1, 1]),
        ('demonstration', [10, 11], [0, 0]),
        ('context', [IGNORE, IGNORE], [0, 0]),
    ],
)
def test_append_role_sets_labels_and_completion_mask(appended_as, labels_tail, mask_tail):
    result = _Contract().append_completion(_prompt(), [10, 11], appended_as=appended_as)
    assert _unroll(result['labels']) == [IGNORE] * 3 + labels_tail
    assert _unroll(result['completion_mask']) == [0] * 3 + mask_tail


def test_append_completion_advances_trajectory():
    prompt = _prompt()
    result = _Contract().append_completion(prompt, [10, 11])
    assert result['input_ids'] == [1, 2, 3, 10, 11]
    assert engine_input_ids(result) == [1, 2, 3, 10, 11]
    assert result['reasoning_started'] is False
    assert prompt == _prompt()


def test_unknown_append_role_raises():
    with pytest.raises(ValueError, match='appended_as'):
        _Contract().append_completion(_prompt(), [10], appended_as='observation')


def test_concat_rejects_a_train_prefix_with_loss_scale():
    """The splicer extends only the role-owned fields; a TRAIN prefix's loss_scale would silently
    fall behind the ids."""
    train_prefix = dict(_prompt(), labels=[IGNORE] * 3, loss_scale=[0.0, 1.0, 1.0])
    with pytest.raises(ValueError, match='loss_scale'):
        _Contract().append_completion(train_prefix, [10])


def test_turns_stay_aligned_across_appends():
    contract = _Contract()
    first = contract.append_completion(_prompt(), [10, 11])
    second = contract.append_completion(first, [20], appended_as='context')
    third = contract.append_completion(second, [30])
    assert third['input_ids'] == [1, 2, 3, 10, 11, 20, 30]
    assert _unroll(third['labels']) == [IGNORE] * 3 + [10, 11, IGNORE, 30]
    assert _unroll(third['completion_mask']) == [0, 0, 0, 1, 1, 0, 1]
    assert third['attention_mask'] == [1] * 7


def test_multimodal_concat_requires_engine_ids_and_preserves_payload():
    prompt = _prompt()
    payload = object()
    prompt['pixel_values'] = payload
    with pytest.raises(ValueError, match='engine_input_ids and original media'):
        _Contract().append_completion(prompt, [10, 11])
    prompt.update(engine_input_ids=[8, 9], images=['image'])
    result = _Contract().append_completion(prompt, [10, 11])
    assert result['messages'][-1] == {'role': 'assistant', 'content': '10 11'}
    assert prompt['messages'] == [{'role': 'user', 'content': 'q'}]
    assert result['pixel_values'] is payload
    assert result['images'] == ['image']
    assert result['engine_input_ids'] == [8, 9, 10, 11]
    assert result['input_ids'] == [1, 2, 3, 10, 11]


def test_concat_extends_token_types_with_text():
    prompt = dict(_prompt(), mm_token_type_ids=[0, 1, 1])
    result = _Contract().append_completion(prompt, [10, 11])
    assert result['mm_token_type_ids'] == [0, 1, 1, 0, 0]


# ---- max_length --------------------------------------------------------------------------------


def test_sampled_turn_obeys_raise_max_length_strategy():
    with pytest.raises(MaxLengthError):
        _Contract(max_length=4).append_completion(_prompt(), [10, 11, 12])


@pytest.mark.parametrize('strategy', ['right', 'left'])
def test_post_pipeline_refuses_to_truncate_an_append(strategy):
    """An appended completion is NEVER truncated: banked ids align with labels/logps position by
    position, so left/right raise MaxLengthError instead of silently cutting the rollout."""
    contract = _Contract(max_length=4, truncation_strategy=strategy)
    with pytest.raises(MaxLengthError, match=r'row\(5\) is larger than the max_length\(4\)'):
        contract.finalize_appended_features([{
            'input_ids': [1, 2, 3, 4, 5],
            'labels': [IGNORE, IGNORE, 3, 4, 5],
        }])
    # control: a row that fits passes through untouched apart from the standard next-token
    # label shift (refresh_row) and the attention fields.
    fitting = {'input_ids': [1, 2, 3, 4], 'labels': [IGNORE, IGNORE, 3, 4]}
    result = contract.finalize_appended_features([fitting])[0]
    assert result['input_ids'] == [1, 2, 3, 4]
    assert result['labels'] == [IGNORE, 3, 4, IGNORE]
    assert result['attention_mask'] == [1, 1, 1, 1]


def test_post_pipeline_raise_and_delete_match_strategy():
    feature = {'input_ids': [1, 2, 3], 'labels': [IGNORE, 2, 3]}
    with pytest.raises(MaxLengthError):
        _Contract(max_length=2, truncation_strategy='raise').finalize_appended_features([feature])
    assert _Contract(max_length=2, truncation_strategy='delete').finalize_appended_features([feature]) == []


def test_prompt_and_completion_share_one_trajectory():
    prompt = _prompt()
    result = _Contract().append_completion(prompt, [10])
    assert isinstance(result, dict)
    assert 'state' not in result and 'encoded' not in result
    assert result['messages'] == prompt['messages'] + [{'role': 'assistant', 'content': '10'}]
    assert result['input_ids'] == prompt['input_ids'] + [10]


def test_runtime_order_marker_is_absent_from_production_code():
    import twinkle.template.contract as contract

    dev = Path(__file__).resolve().parents[4] / 'swift' / 'dev'
    paths = (
        *dev.joinpath('template').rglob('*.py'),
        *Path(contract.__file__).parent.rglob('*.py'),
        *dev.joinpath('rollout').rglob('*.py'),
    )
    assert not [str(path) for path in paths if '_labels_shifted' in path.read_text()]


def test_unsupported_capabilities_fail_before_silent_fallback():
    template = object.__new__(Template)
    template.task_type = 'embedding'
    template.supported_task_types = frozenset({'causal_lm'})
    template.padding_free = False
    template.media_types = frozenset()
    with pytest.raises(NotImplementedError, match='task_type'):
        template._validate_declared_capabilities()

    template.task_type = 'causal_lm'
    template.supported_task_types = None
    template.padding_free = True
    template.media_types = frozenset({'image'})
    template.support_padding_free = None
    with pytest.raises(NotImplementedError, match='padding_free'):
        template._validate_declared_capabilities()

    template.template_meta = TemplateMeta('single', prefix=[], prompt=[], chat_sep=None)
    messages = [
        {
            'role': 'user',
            'content': 'q1'
        },
        {
            'role': 'assistant',
            'content': 'a1'
        },
        {
            'role': 'user',
            'content': 'q2'
        },
        {
            'role': 'assistant',
            'content': 'a2'
        },
    ]
    with pytest.raises(NotImplementedError, match='multi-round'):
        template._validate_message_capabilities(messages)


def test_unsupported_system_prompt_fails_explicitly():
    meta = TemplateMeta('no-system', prefix=[], prompt=[], chat_sep=[])
    with pytest.raises(NotImplementedError, match='does not support `system`'):
        meta.check_system('custom')


# ---- field registry ----------------------------------------------------------------------------


def test_payload_is_everything_unregistered():
    feature = {
        'input_ids': [1, 2],
        'labels': [IGNORE, 2],
        'messages': [],
        'tools': [{
            'name': 'f'
        }],
        'images': ['a.png'],  # a raw prompt reference, not a model input
        'pixel_values': [[0.1]],
        'image_grid_thw': [[1, 2, 2]],
        'lengths': [2],
    }
    assert model_payload_keys(feature) == {'pixel_values', 'image_grid_thw'}


# --- fix2: harness row-level keys are declared on Trajectory, so they are metadata, not media ---

_ROW_LEVEL_KEYS = {
    'sample_index': 0,
    'group_attempt': 1,
    'agent_exit_code': 0,
    'segments': 2,
    'episode_end': {
        'status': 'ok'
    },
}


def test_payload_excludes_harness_row_level_keys():
    """fix2: sample_index/group_attempt/agent_exit_code/segments/episode_end are row-level facts
    declared on Trajectory; model_payload_keys must exclude them (metadata) and keep only real media."""
    feature = {
        'input_ids': [1, 2],
        'labels': [IGNORE, 2],
        'pixel_values': [[0.1]],
        'image_grid_thw': [[1, 2, 2]],
        **_ROW_LEVEL_KEYS,
    }
    payload = model_payload_keys(feature)
    assert payload == {'pixel_values', 'image_grid_thw'}
    assert not (set(_ROW_LEVEL_KEYS) & payload), 'row-level harness facts must not be read as media'


def test_a12_without_trajectory_declarations_row_keys_leak_as_media(monkeypatch):
    """Reverse control for fix2: drop the five Trajectory annotations (test-local, product untouched);
    the same keys then fall out of the metadata exclusion and are misclassified as model media."""
    from twinkle.data_format import InputFeature, Trajectory

    for key in _ROW_LEVEL_KEYS:
        assert key in Trajectory.__annotations__, f'fix2 declaration {key!r} absent; control cannot be installed'
        monkeypatch.delitem(Trajectory.__annotations__, key)
    metadata = set(Trajectory.__annotations__) - set(InputFeature.__annotations__)
    assert not (set(_ROW_LEVEL_KEYS) & metadata), 'reverse control not installed'

    feature = {'input_ids': [1, 2], 'pixel_values': [[0.1]], **_ROW_LEVEL_KEYS}
    payload = model_payload_keys(feature)
    assert set(_ROW_LEVEL_KEYS) <= payload, 'without the declarations the row-level keys leak as media'
