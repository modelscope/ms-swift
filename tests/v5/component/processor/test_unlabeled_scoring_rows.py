# Copyright (c) ModelScope Contributors. All rights reserved.
"""Unlabeled seq_cls / reranker training rows are refused where the row is still identifiable.

The decision and embedding paths already reject at encode time. seq_cls silently omitted `labels`
and reranker produced {'labels': []} with no input_ids, so both surfaced far from the cause as
'NoneType' object has no attribute 'to' / 'lengths should not be empty'.
"""
import copy
import pytest

from swift.dev.template import INFER, TRAIN
from tests.v5.component.processor.test_template_intent import _conversation, _template


def test_seq_cls_training_row_without_a_label_is_refused():
    template = _template(task_type='seq_cls')
    sample = _conversation()
    with pytest.raises(ValueError, match='seq_cls training rows need a `label`'):
        template.encode(copy.deepcopy(sample), intent=TRAIN)


def test_seq_cls_inference_row_without_a_label_still_encodes():
    template = _template(task_type='seq_cls')
    encoded = template.encode(copy.deepcopy(_conversation()), intent=INFER)
    assert encoded['input_ids']
    assert 'labels' not in encoded


def test_seq_cls_labeled_row_keeps_its_label():
    template = _template(task_type='seq_cls')
    sample = {**_conversation(), 'label': 1}
    encoded = template.encode(copy.deepcopy(sample), intent=TRAIN)
    assert encoded['labels'] == 1


def test_reranker_training_row_without_legs_is_refused():
    template = _template(task_type='reranker')
    with pytest.raises(ValueError, match='neither `positive` nor `negative`'):
        template.encode(copy.deepcopy(_conversation()), intent=TRAIN)


def test_reranker_row_with_a_positive_leg_still_encodes():
    template = _template(task_type='reranker')
    sample = {
        'messages': [{
            'role': 'user',
            'content': 'query'
        }],
        'positive_messages': [[{
            'role': 'assistant',
            'content': 'relevant'
        }]],
        'negative_messages': [[{
            'role': 'assistant',
            'content': 'irrelevant'
        }]],
    }
    encoded = template.encode(copy.deepcopy(sample), intent=TRAIN)
    assert encoded['labels'] == [1, 0]
    assert encoded['input_ids']
