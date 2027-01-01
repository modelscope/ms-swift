# Copyright (c) ModelScope Contributors. All rights reserved.
"""The dead-scorer refusal names scorers via the ``_scorer_names`` tuple (rule display name or model
id), never a class name like 'FunctionWorker'."""

import pytest

from swift.dev.config import DistributedConfig, InferConfig, ModelConfig, RewardConfig, TemplateConfig
from swift.dev.recipe.infer.inferencer import Inferencer, _build_scorers
from swift.dev.reward.scorer import ChannelPlan, RewardSpec, resolve_reward_channel
from swift.dev.utils.scoring import build_reward_weights

PRM_ID = 'Qwen/Qwen2.5-Math-PRM-7B'


class _ModelScorerStandIn:
    """What the stubbed build_reward_model hands back: a scorer with NO usable name attribute."""


def _build(monkeypatch, orm_items, prm_entries):
    """Run the REAL _build_scorers and wire the instance exactly as __call__ does."""
    import swift.dev.builder as builders

    monkeypatch.setattr(builders, 'build_reward_model', lambda spec, **kwargs: _ModelScorerStandIn())
    # A single-spec group goes through build_reward_group since the multi-LoRA rework; stub that layer
    # too so no real frozen model is built.
    monkeypatch.setattr(builders, 'build_reward_group', lambda specs, **kwargs: [_ModelScorerStandIn()] * len(specs))
    reward_config = RewardConfig(orm=list(orm_items))
    orm_plan = resolve_reward_channel(reward_config, 'orm', None, 'no')
    prm_plan = ChannelPlan(entries=list(prm_entries))
    orm_funcs, prm_funcs, names = _build_scorers(
        InferConfig(),
        reward_config,
        orm_plan,
        prm_plan,
        sampler=None,
        model_config=ModelConfig(),
        template_config=TemplateConfig(),
        backend='no',
        engine_args=None,
        distributed_config=DistributedConfig(mode='local'),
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
    """Two rule ORMs + one model PRM -> names in matrix order, while every rule func's class name
    is the indistinguishable 'FunctionWorker'."""
    inf, names, orm_funcs, prm_funcs = _build(monkeypatch, ['accuracy', 'format'],
                                              [RewardSpec(kind='scalar', model_id=PRM_ID)])
    assert names == ['MathAccuracy', 'FormatReward', PRM_ID]
    assert [type(func).__name__ for func in orm_funcs] == ['FunctionWorker', 'FunctionWorker']
    assert isinstance(prm_funcs[0], _ModelScorerStandIn)
    assert inf._scorer_names == names


def test_dead_orm_rule_refusal_names_mathaccuracy(monkeypatch):
    """A dead ORM column must name 'MathAccuracy', not 'FunctionWorker'."""
    inf, _, _, _ = _build(monkeypatch, ['accuracy', 'format'], [])
    with pytest.raises(ValueError) as exc:
        inf._combined([[None, None], [None, None]])
    msg = str(exc.value)
    assert "ORM scorer 'MathAccuracy'" in msg
    assert 'FunctionWorker' not in msg


def test_dead_prm_model_refusal_names_the_model_id(monkeypatch):
    """A dead model PRM beside a live ORM must name the model id, not a class name."""
    inf, _, _, _ = _build(monkeypatch, ['accuracy'], [RewardSpec(kind='scalar', model_id=PRM_ID)])
    with pytest.raises(ValueError) as exc:
        inf._combined([[1.0, None], [0.5, None]])
    msg = str(exc.value)
    assert f"PRM scorer '{PRM_ID}'" in msg
    assert 'FunctionWorker' not in msg and '_ModelScorerStandIn' not in msg


def test_build_scorers_keeps_the_typed_entries_order(monkeypatch):
    """An api judge typed BEFORE a resident RM, and a rule typed AFTER a model, keep their places:
    orm_weights and the named columns align positionally, so a build-kind reshuffle (rules first,
    resident groups next, non-resident last) would weigh the wrong scorer."""
    import swift.dev.builder as builders

    monkeypatch.setattr(builders, 'build_reward_model', lambda spec, **kwargs: _ModelScorerStandIn())
    monkeypatch.setattr(builders, 'build_reward_group', lambda specs, **kwargs: [_ModelScorerStandIn()] * len(specs))
    judge = RewardSpec(kind='api', model_id='http://rm-a:8000/v1')
    rm = RewardSpec(kind='scalar', model_id='Qwen/RM-1')
    entries = [judge, rm, 'accuracy']
    reward_config = RewardConfig(orm=['http://rm-a:8000/v1', 'Qwen/RM-1', 'accuracy'])
    orm_funcs, _, names = _build_scorers(
        InferConfig(),
        reward_config,
        ChannelPlan(entries=list(entries)),
        ChannelPlan(entries=[]),
        sampler=None,
        model_config=ModelConfig(),
        template_config=TemplateConfig(),
        backend='no',
        engine_args=None,
        distributed_config=DistributedConfig(mode='local'),
        quantize_config=None,
    )
    assert names == ['http://rm-a:8000/v1', 'Qwen/RM-1', 'MathAccuracy']
    # The pre-fix build-kind order (rules, resident, non-resident) is exactly what must NOT happen.
    assert names != ['MathAccuracy', 'Qwen/RM-1', 'http://rm-a:8000/v1']
