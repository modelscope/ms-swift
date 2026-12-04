# Copyright (c) ModelScope Contributors. All rights reserved.
"""Q05-1: the graph version gate is exercised on the product's own upgrade path (no binding replaced).

The four ``test_ray_e2e.py`` cases assert the v4 refusal on declarations and then run the circle through
``_fakes.build_session``, which swaps ``_build_binding`` for fakes -- so nothing there proves an upgraded
declaration binds to the REAL component classes. The unattended upgrade is proven here; the per-node real
binding and the two-loop ``_SessionProcess`` run need an accelerator slot and are a fastcheck entry.
"""
from swift.dev.webui import upgrade
from swift.dev.webui.graph import Graph

from ._fakes import base_declaration


def test_base_declaration_upgrades_unattended_into_a_buildable_graph():
    """Q05-1 (a): the base canvas declaration goes through ``upgrade.run`` to a candidate that needs no
    human choice, validates, and builds a ``Graph`` on which every declared node keeps its input slots.

    Kills: the upgrade leaving an open choice or a validation error for the shipped canvas (the editor would
    show a graph it cannot run); a node dropped by the migration.
    Reverse: bump the declaration's version past the upgrade table -> ``can_confirm`` is False.
    """
    declaration = base_declaration()
    result = upgrade.run({'graph': declaration})
    assert 'error' not in result, result.get('error')
    assert result['can_confirm'], (result.get('choices'), result.get('validation_error'))
    graph = Graph.from_declaration(result['candidate'])
    for node in declaration['nodes']:
        graph.inputs_of(node['id'])  # every declared node is still a bound node of the upgraded graph
