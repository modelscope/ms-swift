# Copyright (c) ModelScope Contributors. All rights reserved.
"""The graph version gate on the product's own upgrade path (no binding replaced)."""
from swift.dev.webui import upgrade
from swift.dev.webui.graph import Graph

from ._fakes import base_declaration


def test_base_declaration_upgrades_unattended_into_a_buildable_graph():
    """The base canvas goes through ``upgrade.run`` to a candidate that needs no human choice,
    validates, and builds a Graph on which every declared node keeps its input slots."""
    declaration = base_declaration()
    result = upgrade.run({'graph': declaration})
    assert 'error' not in result, result.get('error')
    assert result['can_confirm'], (result.get('choices'), result.get('validation_error'))
    graph = Graph.from_declaration(result['candidate'])
    for node in declaration['nodes']:
        graph.inputs_of(node['id'])  # every declared node is still a bound node of the upgraded graph
