# Copyright (c) ModelScope Contributors. All rights reserved.
"""F10 (Q05-1 b/c): the per-node binding the REAL session builds after an upgrade.

The sibling fixtures (``_fakes.build_session``) replace ``GraphSession._build_binding``
with a fake, so the registry->binding resolution itself was never asserted. This file
keeps the REAL ``_build_binding`` and checks, per node, that the binding class equals the
class the registry declares for that node's type. The expected table below is written
literally (the test IS the oracle, independent of ``COMPONENT_CLASSES``); it is then
cross-checked against the registry's own binding table.

Reverse: misalign the binding table by ONE row against the registry order -> the targeted
node's binding class no longer matches the registry-declared class (RED for that reason),
then restore (GREEN). The misalignment is an in-process data patch wrapped in try/finally;
no product file is touched.
"""

from __future__ import annotations
import copy
import os
import time

import pytest

from swift.dev.webui import upgrade
from swift.dev.webui.component import COMPONENT_CLASSES
from swift.dev.webui.graph import Graph
from swift.dev.webui.session import GraphSession
from ._fakes import base_declaration

#: The registry-declared binding class per descriptor type, written literally as the
#: independent oracle (NOT read back from COMPONENT_CLASSES). Covers every node type of
#: the two-loop base declaration.
EXPECTED_BINDING = {
    "dataset": "DatasetComponent",
    "dataloader": "DataloaderComponent",
    "model": "ModelComponent",
    "sampler": "SamplerComponent",
    "sandbox_env": "SandboxEnvComponent",
    "loss": "LossComponent",
    "scorer": "ScorerComponent",
    "streaming_driver": "StreamingDriverComponent",
    "score": "ScoreStage",
    "advantage": "AdvantageStage",
    "model_forward": "ModelForwardStage",
    "train_step": "TrainStepStage",
    "weight_sync": "WeightSyncStage",
    "challenger": "ChallengerComponent",
}


def _v5_spelling(declaration):
    """The same two-loop canvas under its v5 port names, so upgrade.run performs a real
    v5->v6 migration (trajectory->traj, score->scores) rather than a v6 passthrough."""
    decl = copy.deepcopy(declaration)
    decl["version"] = 5
    back = {"trajectory": "traj", "score": "scores"}
    for e in decl["edges"]:
        for side in ("source_port", "target_port"):
            e[side] = back.get(e[side], e[side])
    return decl


def _upgraded_two_loop():
    preview = upgrade.run({"graph": _v5_spelling(base_declaration())})
    assert not preview.get("error"), preview["error"]
    assert preview["can_confirm"], (preview.get("choices"), preview.get("validation_error"))
    candidate = preview["candidate"]
    assert candidate["version"] == 6
    return candidate


def test_f10_per_node_binding_matches_registry_after_upgrade():
    """Every node's REAL binding class == the registry-declared class, after a v5->v6 upgrade.
    ``_build_binding`` is NOT replaced: the session resolves each node through COMPONENT_CLASSES
    exactly as the resident process does."""
    candidate = _upgraded_two_loop()
    session = GraphSession(candidate)  # real session; no fake binding injection
    graph = Graph.from_declaration(candidate)
    table = []
    for node in graph.nodes:
        component = session._build_binding(node)  # REAL resolution
        actual = type(component).__name__
        expected = EXPECTED_BINDING[node.type]
        registry_cls = COMPONENT_CLASSES.get(node.type)
        table.append((node.id, node.type, expected, actual))
        assert actual == expected, f"{node.id} ({node.type}): binding {actual} != registry {expected}"
        assert registry_cls is type(component), f"{node.id}: COMPONENT_CLASSES disagrees with binding"
        assert getattr(component, "type", None) == node.type
    # every node type of the two-loop graph is covered by the literal oracle
    assert {n.type for n in graph.nodes} <= set(EXPECTED_BINDING)
    assert len(table) == len(graph.nodes) == 17


def test_f10_reverse_one_row_misalignment_is_detected():
    """Reverse control: shift the binding table ONE row against the registry order. The
    targeted node's binding class then mismatches the registry-declared class. A runtime-only
    marker is emitted from INSIDE the patched lookup; the original table is restored in finally."""
    import swift.dev.webui.session as session_mod

    candidate = _upgraded_two_loop()
    session = GraphSession(candidate)
    graph = Graph.from_declaration(candidate)

    # registry order = the descriptor declaration order; the binding table is shifted by one row.
    from swift.dev.webui.registry import REGISTRY

    original = session_mod.COMPONENT_CLASSES
    order = [t for t in REGISTRY if t in original]
    shifted = {t: original[order[(i + 1) % len(order)]] for i, t in enumerate(order)}

    token = f"F10REV-{os.getpid()}-{time.time_ns()}"
    seen = {}

    class _ShiftedTable(dict):
        def get(self, key, default=None):
            if key not in seen:
                seen[key] = True
                print(f"REVERSE_MARKER {token} lookup={key} -> {dict.get(self, key, default).__name__}", flush=True)
            return dict.get(self, key, default)

    target = graph.node("sync")  # type weight_sync
    expected = EXPECTED_BINDING[target.type]
    try:
        session_mod.COMPONENT_CLASSES = _ShiftedTable(shifted)
        component = session._build_binding(target)
        actual = type(component).__name__
        # RED for the right reason: the shifted table hands back a DIFFERENT class.
        assert actual != expected, f"misalignment not detected: {actual} == {expected}"
        assert seen, "marker never emitted from inside the patched lookup"
    finally:
        session_mod.COMPONENT_CLASSES = original
    # GREEN restored: the real table resolves the registry-declared class again.
    assert type(session._build_binding(target)).__name__ == expected
