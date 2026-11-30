# Copyright (c) ModelScope Contributors. All rights reserved.
"""F14 (gap_20261129) — 06-D-1 (U5c:9), 17-F-4 (U5c:10), 17-D-4 (U5c:11), PR tier.

06-D-1  ``encode_rows`` fails loudly on a non-dict item (an un-materialised reference): the
        ComponentError names the offending type; two dict rows pass through to batch_encode.
17-F-4  ``DAGController.run`` receipt's ``optimizer_steps`` reports the steps THIS call fired
        (the invocation delta), NOT the cumulative committed total that earlier clicks already
        reported (dag.py:541-549 distinguishes ``optimizer_steps`` from ``committed``).
17-D-4  (a) a descriptor whose ``group_width`` names an undeclared param raises ValueError;
        (b) streaming_driver/generate/advantage/select all declare group_width='num_generations'
        and surface it in to_dict(); (c) a frame whose consumer group width differs from the
        upstream driver is refused at submit time ('组宽不一致', naming the member).

Oracle: the docstring 'fails loudly' contract (06-D-1), the FakeStage invocation ledger (17-F-4),
and the registry metadata + graph submit-time validation (17-D-4). CPU-only, unmarked L1.
"""
import dataclasses
from types import SimpleNamespace

import pytest

# --- 06-D-1 -------------------------------------------------------------------------------------

def test_06d1_encode_rows_fails_loudly_on_a_non_dict_item():
    from swift.dev.webui.component import ComponentError
    from swift.dev.webui.components.resources import encode_rows
    template = SimpleNamespace(batch_encode=lambda rows: rows)
    with pytest.raises(ComponentError, match='object'):
        encode_rows(template, [{'messages': [{'role': 'user', 'content': 'hi'}]}, object()])


def test_06d1_two_dict_rows_pass_through():
    from swift.dev.webui.components.resources import encode_rows
    template = SimpleNamespace(batch_encode=lambda rows: rows)
    rows = [{'messages': [{'role': 'user', 'content': 'a'}]},
            {'messages': [{'role': 'user', 'content': 'b'}]}]
    assert encode_rows(template, rows) == rows


# --- 17-F-4 -------------------------------------------------------------------------------------

def test_17f4_run_receipt_counts_only_this_calls_fired_steps():
    from tests.v5.webui._fakes import base_declaration, build_controller
    controller, fakes, _events, _recorded = build_controller(base_declaration(), batches=8)
    controller.run_component('train')  # an earlier click fires (and reports) its own share
    train_before = len(fakes['train'].invocations)
    trainq_before = len(fakes['train_q'].invocations)
    receipt = controller.run()
    train_delta = len(fakes['train'].invocations) - train_before
    trainq_delta = len(fakes['train_q'].invocations) - trainq_before
    # the fix: the receipt is what THIS run() fired, i.e. the invocation delta ...
    assert receipt['optimizer_steps'] == train_delta + trainq_delta
    assert receipt['optimizer_steps'] > 0
    # ... NOT the cumulative committed total (which still carries the earlier click's share).
    cumulative = sum(fakes['driver'].commits) + sum(fakes['chall'].commits)
    assert receipt['optimizer_steps'] < cumulative
    # every turned circle acknowledges exactly one real trained step.
    assert fakes['driver'].commits and all(c == 1 for c in fakes['driver'].commits)


# --- 17-D-4 -------------------------------------------------------------------------------------

def test_17d4a_group_width_naming_an_undeclared_param_raises():
    from swift.dev.webui.registry import REGISTRY
    with pytest.raises(ValueError, match='group_width'):
        dataclasses.replace(REGISTRY['advantage'], group_width='missing')


@pytest.mark.parametrize('type_key', ['streaming_driver', 'generate', 'advantage', 'select'])
def test_17d4b_group_width_declared_and_surfaced(type_key):
    from swift.dev.webui.registry import REGISTRY
    descriptor = REGISTRY[type_key]
    assert descriptor.group_width == 'num_generations'
    assert 'group_width' in descriptor.to_dict()
    assert descriptor.to_dict()['group_width'] == 'num_generations'


def _declaration_with_adv_width(width):
    from tests.v5.webui._fakes import base_declaration
    decl = base_declaration()
    for node in decl['nodes']:
        if node['id'] == 'adv':
            node.setdefault('params', {})['num_generations'] = width
    return decl


def test_17d4c_mismatched_group_width_refused_at_submit():
    from swift.dev.webui.graph import Graph, GraphValidationError
    # adv consumes num_generations=4 while the upstream driver defaults to 8 -> refuse, naming adv.
    with pytest.raises(GraphValidationError) as excinfo:
        Graph.from_declaration(_declaration_with_adv_width(4))
    message = str(excinfo.value)
    assert '组宽不一致' in message and 'adv' in message


def test_17d4c_matching_group_width_passes():
    from swift.dev.webui.graph import Graph
    Graph.from_declaration(_declaration_with_adv_width(8))  # aligned with the driver default -> ok
