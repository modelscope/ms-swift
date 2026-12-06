# Copyright (c) ModelScope Contributors. All rights reserved.
"""CPU regression for the scorer-NAMES tuple ``_build_scorers`` returns (H02 M36).

Every rule scorer is a ``FunctionWorker``, so the dead-scorer refusal in ``_combined`` cannot fall
back to ``type(scorer).__name__`` (or ``.name``): with ``--orm accuracy,format`` it must say WHICH
rule died, and a model PRM must be named by its model id. HEAD returns
``(orm_funcs, prm_funcs, [*orm_names, *prm_names])`` and ``__call__`` stores it as ``_scorer_names``,
which the refusal indexes.

Real code under test: the real ``resolve_channel`` / ``get_reward_funcs`` / ``FunctionWorker``
wrapping and the real ``_combined`` refusal. Only the reward-MODEL build boundary is stubbed
(``build_reward_model`` would load a 7B PRM onto a GPU); the stub is an input stand-in, and the
names plumbing -- ``spec.display_name`` -> names tuple -> refusal message -- is all production code.

Reverse control: revert the refusal's name resolution to ``type(scorer).__name__`` -> both refusal
cases go red (the message names 'FunctionWorker'); the names-tuple case stays green.
"""

import pytest

from swift.dev.config import DistributedConfig, InferConfig, ModelConfig, RewardConfig, TemplateConfig
from swift.dev.recipe.infer.inferencer import Inferencer, _build_scorers, _resolve_channel
from swift.dev.reward.scorer import ChannelPlan, RewardSpec
from swift.dev.utils.scoring import build_reward_weights

PRM_ID = "Qwen/Qwen2.5-Math-PRM-7B"


class _ModelScorerStandIn:
    """What the stubbed build_reward_model hands back: a scorer with NO usable name attribute."""


def _build(monkeypatch, orm_items, prm_entries):
    """Run the REAL _build_scorers and wire the instance exactly as __call__ does."""
    import swift.dev.builder as builders

    monkeypatch.setattr(builders, "build_reward_model", lambda spec, **kwargs: _ModelScorerStandIn())
    reward_config = RewardConfig(orm=list(orm_items))
    orm_plan = _resolve_channel(reward_config, "orm", None, "no")
    prm_plan = ChannelPlan(entries=list(prm_entries))
    orm_funcs, prm_funcs, names = _build_scorers(
        InferConfig(),
        reward_config,
        orm_plan,
        prm_plan,
        sampler=None,
        model_config=ModelConfig(),
        template_config=TemplateConfig(),
        backend="no",
        engine_args=None,
        distributed_config=DistributedConfig(mode="local"),
        quantize_config=None,
    )
    inf = object.__new__(Inferencer)
    inf._scorers = [*orm_funcs, *prm_funcs]
    inf._scorer_names = names
    inf._orm_count = len(orm_funcs)
    inf._orm_weights = build_reward_weights(None, len(orm_funcs)).tolist()
    inf._prm_weights = build_reward_weights(None, len(prm_funcs)).tolist()
    inf.infer_config = InferConfig()
    return inf, names, orm_funcs, prm_funcs


def test_build_scorers_names_ride_in_matrix_order(monkeypatch):
    """Kills a lost/misordered names leg: two rule ORMs + one model PRM -> names in matrix order,
    while every rule func's class name is the indistinguishable 'FunctionWorker'.
    Reverse control: the type-name revert leaves this green (it only touches the refusal)."""
    inf, names, orm_funcs, prm_funcs = _build(
        monkeypatch, ["accuracy", "format"], [RewardSpec(kind="scalar", model_id=PRM_ID)]
    )
    assert names == ["MathAccuracy", "FormatReward", PRM_ID]
    assert [type(func).__name__ for func in orm_funcs] == ["FunctionWorker", "FunctionWorker"]
    assert isinstance(prm_funcs[0], _ModelScorerStandIn)
    assert inf._scorer_names == names


def test_dead_orm_rule_refusal_names_mathaccuracy(monkeypatch):
    """Kills the class-name fallback: a dead ORM column must name 'MathAccuracy', not
    'FunctionWorker'. Reverse control: type(scorer).__name__ -> red ('FunctionWorker' in message)."""
    inf, _, _, _ = _build(monkeypatch, ["accuracy", "format"], [])
    with pytest.raises(ValueError) as exc:
        inf._combined([[None, None], [None, None]])
    msg = str(exc.value)
    assert "ORM scorer 'MathAccuracy'" in msg
    assert "FunctionWorker" not in msg


def test_dead_prm_model_refusal_names_the_model_id(monkeypatch):
    """Kills the class-name fallback on the PRM leg: a dead model PRM beside a live ORM must name
    the model id. Reverse control: type(scorer).__name__ -> red (names the stand-in's class)."""
    inf, _, _, _ = _build(monkeypatch, ["accuracy"], [RewardSpec(kind="scalar", model_id=PRM_ID)])
    with pytest.raises(ValueError) as exc:
        inf._combined([[1.0, None], [0.5, None]])
    msg = str(exc.value)
    assert f"PRM scorer '{PRM_ID}'" in msg
    assert "FunctionWorker" not in msg and "_ModelScorerStandIn" not in msg
