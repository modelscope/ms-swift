# Copyright (c) ModelScope Contributors. All rights reserved.
"""H02b: the v6 upgrade chain and registry (M82-M85).

The repaired _fakes.base_declaration now stamps v6, so test_graph_version_gate exercises the
v6 PASSTHROUGH only. The v5->v6 rename step (_upgrade_v5_to_v6 / _V6_PORT_RENAMES) and the
v4-ancestor chain's renamed literals had no direct assertion; this file pins them:

* M82 a v6 declaration passes upgrade untouched; a v5 declaration upgrades unattended into a
  buildable v6 graph;
* M83 traj->trajectory / scores->score on BOTH edge sides, recorded as rename changes;
* M84 the v3/v4 ancestor chain lands on v6 trajectory ports, with the samples->trajectory
  rename recorded under its NEW name (the literals _replay_v4_ports writes);
* M85 REGISTRY_VERSION=6, validate_registry, the renamed descriptor ports, and the refusal of
  a v6 declaration still spelling the old 'traj' port.
"""
from __future__ import annotations

import copy

import pytest

from swift.dev.webui.graph import Graph, GraphUpgrade, GraphValidationError
from swift.dev.webui.registry import REGISTRY, REGISTRY_VERSION, validate_registry

from ._fakes import base_declaration, edge, v3_declaration


def _v5_spelling(declaration):
    """The same canvas under its v5 port names: trajectory->traj, score->scores."""
    decl = copy.deepcopy(declaration)
    decl['version'] = 5
    back = {'trajectory': 'traj', 'score': 'scores'}
    for e in decl['edges']:
        for side in ('source_port', 'target_port'):
            e[side] = back.get(e[side], e[side])
    return decl


def test_v6_declaration_passes_upgrade_untouched():
    """M82: version 6 is accepted and returned as-is -- no choices, no changes."""
    decl = base_declaration()
    assert decl['version'] == REGISTRY_VERSION == 6
    preview = GraphUpgrade(decl).preview()
    assert preview['can_confirm'], preview.get('validation_error')
    assert preview['candidate'] == decl
    assert preview['changes'] == []


def test_v5_declaration_upgrades_unattended_into_a_buildable_v6_graph():
    """M82+M83: a v5 canvas (traj/scores ports, plus an explicit scores->adv.scores fact edge)
    needs no human choice, lands on version 6 with every port renamed on both sides, and binds."""
    decl = base_declaration()
    decl['edges'].append(edge('e_sc', 'score', 'score', 'adv', 'score'))
    v5 = _v5_spelling(decl)
    preview = GraphUpgrade(v5).preview()
    assert preview['can_confirm'], (preview.get('choices'), preview.get('validation_error'))
    candidate = preview['candidate']
    assert candidate['version'] == 6
    for e in candidate['edges']:
        assert e['source_port'] not in ('traj', 'scores')
        assert e['target_port'] not in ('traj', 'scores')
    renames = {(c.get('edge'), c.get('port'), c.get('to')) for c in preview['changes']
               if c.get('action') == 'rename'}
    assert ('e4', 'traj', 'trajectory') in renames
    assert ('e_sc', 'scores', 'score') in renames
    graph = GraphUpgrade.confirm(preview)
    assert graph.inputs_of('adv')['score'].source == 'score'


def test_v4_ancestor_chain_lands_on_v6_trajectory_ports():
    """M84: the v3 ancestor replays through _upgrade_v4_to_v5 (whose literals now spell
    trajectory) and _upgrade_v5_to_v6 into a buildable v6 graph; the samples->trajectory
    rename is recorded under its new name, not the intermediate 'traj'."""
    preview = GraphUpgrade(v3_declaration()).preview()
    assert preview['can_confirm'], (preview.get('choices'), preview.get('validation_error'))
    candidate = preview['candidate']
    assert candidate['version'] == 6
    by_id = {e['id']: e for e in candidate['edges']}
    assert by_id['e3']['source_port'] == 'trajectory'
    assert by_id['e3']['target_port'] == 'trajectory'
    assert by_id['e5']['source_port'] == 'trajectory'
    assert by_id['e5']['target_port'] == 'trajectory'
    renames = [c for c in preview['changes'] if c.get('action') == 'rename' and c.get('port') == 'samples']
    assert renames and all(c['to'] == 'trajectory' for c in renames)
    GraphUpgrade.confirm(preview)  # binds against the v6 descriptors


def test_registry_v6_ports_bind_and_old_traj_spelling_is_refused():
    """M85: the registry is self-consistent at v6, the renamed ports are the declared ones,
    and a v6 declaration still wiring 'traj' is refused loudly (not silently rebound)."""
    validate_registry()
    assert REGISTRY_VERSION == 6
    assert [p.key for p in REGISTRY['generate'].ports_out] == ['trajectory']
    assert 'score' in [p.key for p in REGISTRY['score'].ports_out]
    assert 'score' in [p.key for p in REGISTRY['select'].ports_in]
    assert 'score' in [p.key for p in REGISTRY['advantage'].ports_in]
    decl = base_declaration()
    for e in decl['edges']:
        if e['id'] == 'e4':
            e['source_port'] = 'traj'
            e['target_port'] = 'traj'
    with pytest.raises(GraphValidationError):
        Graph.from_declaration(decl)
