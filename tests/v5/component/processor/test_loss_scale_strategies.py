# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest
from types import MappingProxyType

from swift.dev.template.loss_scale.base import ContextType
from swift.dev.template.loss_scale.mapping import get_loss_scale, loss_scale_map
from swift.dev.template.loss_scale.utils import calculate_loss_scale

OPEN, CLOSE = chr(60) + 'think' + chr(62), chr(60) + '/think' + chr(62)

CTX = ['Q1', 'A1', 'Q2', 'A2']
TYPES = [ContextType.OTHER, ContextType.RESPONSE, ContextType.OTHER, ContextType.RESPONSE]
MSGS = [
    {
        'role': 'user',
        'content': 'Q1'
    },
    {
        'role': 'assistant',
        'content': 'A1'
    },
    {
        'role': 'user',
        'content': 'Q2'
    },
    {
        'role': 'assistant',
        'content': 'A2'
    },
]


def _scales(strategy, messages=MSGS):
    _, weights = get_loss_scale(strategy)(CTX, TYPES, messages)
    return weights


class TestBaseStrategies:
    """The three ALL_BASE_STRATEGY semantics on a 2-round conversation."""

    def test_default_trains_responses_only(self):
        assert _scales('default') == [0.0, 1.0, 0.0, 1.0]

    def test_last_round_trains_only_the_last_response(self):
        assert _scales('last_round') == [0.0, 0.0, 0.0, 1.0]

    def test_all_trains_everything(self):
        assert _scales('all') == [1.0, 1.0, 1.0, 1.0]

    def test_base_strategy_is_binary(self):
        """The base strategies emit 0/1 weights carried in labels (-100 masks), so no
        per-token loss_scale field is needed."""
        assert get_loss_scale('default').is_binary is True


class TestMessageOverride:
    """A per-message ``loss`` field overrides the strategy: loss=0 forces masking even where the
    strategy would train (and loss=1 would force training even under last_round)."""

    def test_loss_zero_masks_that_response(self):
        messages = [dict(m) for m in MSGS]
        messages[1]['loss'] = 0  # mask A1 under 'default'
        assert _scales('default', messages) == [0.0, 0.0, 0.0, 1.0]

    def test_loss_one_forces_training_under_last_round(self):
        messages = [dict(m) for m in MSGS]
        messages[1]['loss'] = 1  # train A1 even though last_round would mask it
        assert _scales('last_round', messages) == [0.0, 1.0, 0.0, 1.0]


class TestFamilyStrategies:
    """The registered agent families and their context splits."""

    def test_registered_families_all_resolve(self):
        """Every key in loss_scale_map resolves to a distinct LossScale subclass; the three
        base strategy names are NOT map keys (they parameterize the base class)."""
        assert set(loss_scale_map) == {
            'agentflan', 'alpha_umi', 'base', 'hermes', 'ignore_empty_think', 'qwen', 'react'
        }
        classes = {get_loss_scale(name) for name in loss_scale_map}
        assert len(classes) == len(loss_scale_map), 'each key must resolve to its own instance'

    def test_qwen_keeps_think_and_answer_together(self):
        """The qwen strategy does NOT split a think-block response: the whole context stays one
        part at weight 1.0 (the model is trained to produce thought+answer jointly)."""
        contexts, weights = get_loss_scale('qwen').get_loss_scale(OPEN + 'reasoning' + CLOSE + 'answer', query='Q')
        assert contexts == [OPEN + 'reasoning' + CLOSE + 'answer']
        assert weights == [1.0]

    def test_react_splits_thought_from_action_at_double_weight(self):
        """The react strategy splits a ReAct response into the thought (weight 1.0) and the action
        parts (weight 2.0 -- the action is what the loss emphasizes)."""
        contexts, weights = get_loss_scale('react').get_loss_scale(
            OPEN + 'reasoning' + CLOSE + '\nAction: x', query='Q')
        assert contexts == [OPEN + 'reasoning' + CLOSE + '\n', 'Action:', ' x']
        assert weights == [1.0, 2.0, 2.0]

    def test_qwen_is_not_binary(self):
        """qwen may emit fractional weights, so is_binary is not True (a per-token
        loss_scale field is emitted instead of label masking)."""
        assert get_loss_scale('qwen').is_binary is not True

    def test_unknown_strategy_name_rejected(self):
        """An unknown name fails loudly at resolution, never silently falls back to default.

        A named ValueError (not a bare KeyError): the message lists the unknown segment and the
        available ones, matching the template registry's contract for the same failure."""
        with pytest.raises(ValueError, match='Unknown loss_scale segment'):
            get_loss_scale('bogus')
        with pytest.raises(ValueError, match='Unknown loss_scale segment'):
            get_loss_scale('default+')  # trailing '+': an empty segment is unknown too


class TestStartAnchoredRegex:
    """Start-anchored patterns (e.g. ``ignore_empty_think``) only apply to the first response segment."""

    def test_non_initial_think_close_is_not_masked(self):
        body = [[101, 102], '</think>', [103]]
        contexts = ['<think>', body]
        types = [ContextType.OTHER, ContextType.RESPONSE]
        messages = [{'role': 'user', 'content': 'hi'}, {'role': 'assistant', 'content': body}]
        out_ctx, out_scale = get_loss_scale('default+ignore_empty_think')(contexts, types, messages)
        assert out_scale[out_ctx.index('</think>')] == 1.0
        assert out_scale[out_ctx.index([103])] == 1.0

    def test_initial_empty_think_is_still_masked(self):
        body = ['</think>', [103]]
        contexts = ['<think>', body]
        types = [ContextType.OTHER, ContextType.RESPONSE]
        messages = [{'role': 'user', 'content': 'hi'}, {'role': 'assistant', 'content': body}]
        out_ctx, out_scale = get_loss_scale('default+ignore_empty_think')(contexts, types, messages)
        assert out_scale[out_ctx.index('</think>')] == 0.0
        assert out_scale[out_ctx.index([103])] == 1.0

    def test_concat_respects_initial_boundary(self):
        out_ctx, out_scale = get_loss_scale('hermes+ignore_empty_think').get_loss_scale(
            '<tool_call>foo</tool_call></think>')
        assert out_ctx == ['<tool_call>foo</tool_call>', '</think>']
        assert out_scale == [2.0, 1.0]
        out_ctx, out_scale = get_loss_scale('hermes+ignore_empty_think').get_loss_scale(
            '</think><tool_call>foo</tool_call>')
        assert out_ctx == ['</think>', '<tool_call>foo</tool_call>']
        assert out_scale == [0.0, 2.0]


class TestCalculateLossScale:
    """``calculate_loss_scale`` must never mutate caller-supplied ``query_loss_scale_map``."""

    @pytest.mark.parametrize(
        'value, expected',
        [
            (0.5, 0.5),
            (2, 2.0),
            (0, 0.0),
            (True, 1.0),
            ([3.0], 3.0),
            ([2], 2.0),
            ((1.5, ), 1.5),
        ],
    )
    def test_query_loss_scale_map_not_mutated(self, value, expected):
        query_loss_scale_map = {'hello': value, 'other': 2.0}
        original_type = type(value)

        parts, weights = calculate_loss_scale('hello world', 'response', {}, query_loss_scale_map)

        assert parts == ['response']
        assert weights == [expected]
        assert query_loss_scale_map == {'hello': value, 'other': 2.0}
        assert type(query_loss_scale_map['hello']) is original_type

    def test_query_loss_scale_map_reusable_and_readonly(self):
        query_loss_scale_map = {'hello': 0.5, 'bye': 2}

        assert calculate_loss_scale('hello world', 'r1', {}, query_loss_scale_map) == (['r1'], [0.5])
        assert calculate_loss_scale('bye now', 'r2', {}, query_loss_scale_map) == (['r2'], [2.0])
        assert query_loss_scale_map == {'hello': 0.5, 'bye': 2}
        assert type(query_loss_scale_map['hello']) is float
        assert type(query_loss_scale_map['bye']) is int

        readonly_map = MappingProxyType({'hello': 0.5})
        assert calculate_loss_scale('hello world', 'r3', {}, readonly_map) == (['r3'], [0.5])

    def test_unmatched_query_falls_through_without_mutation(self):
        query_loss_scale_map = {'hello': 0.5}
        response_loss_scale_map = {'Action:': [1.0, 2.0]}

        parts, weights = calculate_loss_scale('unrelated', 'Thought: ok\nAction: run', response_loss_scale_map,
                                              query_loss_scale_map)

        assert parts == ['Thought: ok\n', 'Action:', ' run']
        assert weights == [1.0, 1.0, 2.0]
        assert query_loss_scale_map == {'hello': 0.5}
        assert type(query_loss_scale_map['hello']) is float
