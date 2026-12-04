# Copyright (c) ModelScope Contributors. All rights reserved.
"""Component bindings: the loss/scorer dual forms and channel contracts (S20 20g).

Real bindings over the real twinkle registries -- no fakes. The oracle for
each case is the registry itself (type identity, callable protocol) or a
hand-computed value (a two-scorer column matrix)."""
import os

import pytest

from swift.dev.webui.component import ComponentError
from swift.dev.webui.components.data import ScoreStage, StreamingDriverComponent
from swift.dev.webui.components.resources import LossComponent, ScorerComponent
from swift.dev.webui.components.training import CheckpointStage, TrainStepStage, WeightSyncStage
from swift.dev.webui.registry import REGISTRY, LOSS_OPTIONS, OPTIM_OPTIONS, SCHEDULER_OPTIONS

from ._fakes import MODEL_ID


class TestLossComponent:
    """kind picks the native registry; code wraps the user's formula."""

    def test_kind_constructs_the_native_loss(self):  # S20-51
        from twinkle.loss import GRPOLoss
        loss = LossComponent('l1', {'kind': 'grpo'}).build({})
        assert isinstance(loss, GRPOLoss)

    def test_unknown_kind_names_the_registry(self):  # S20-52
        from twinkle.loss import torch_loss_mapping
        with pytest.raises(ComponentError) as excinfo:
            LossComponent('l1', {'kind': 'nope'}).build({})
        message = str(excinfo.value)
        assert 'nope' in message
        assert any(name in message for name in torch_loss_mapping)

    def test_unknown_kwarg_is_rejected_not_swallowed(self):  # S20-53
        """GRPO's ``**kwargs`` would silently swallow a bogus knob; the
        constructor whitelist must refuse it by name."""
        with pytest.raises(ComponentError) as excinfo:
            LossComponent('l1', {'kind': 'grpo', 'loss_kwargs': {'bogus': 1}}).build({})
        assert 'bogus' in str(excinfo.value)

    def test_code_form_wraps_the_formula(self):  # S20-54
        from twinkle.loss import Loss
        code = 'def loss(**lanes):\n    return lanes\n'
        user_loss = LossComponent('l2', {'code': code}).build({})
        assert isinstance(user_loss, Loss)
        lanes = user_loss('IN', 'OUT', advantages=[1, 2])
        assert lanes == {'inputs': 'IN', 'outputs': 'OUT', 'advantages': [1, 2]}


class TestScorerComponent:
    """kind reaches the reward_rules plugin registry; code is the user callable."""

    def test_kind_constructs_the_native_scorer(self):  # S20-55
        from twinkle.reward import MathReward
        scorer = ScorerComponent('s1', {'kind': 'math'}).build({})
        assert isinstance(scorer, MathReward)

    def test_unknown_kind_fails_loudly(self):
        with pytest.raises(ComponentError) as excinfo:
            ScorerComponent('s1', {'kind': 'nope'}).build({})
        assert 'nope' in str(excinfo.value)

    def test_code_form_yields_the_user_callable(self):  # S20-56
        code = 'def score(rows):\n    return [float(len(r["messages"])) for r in rows]\n'
        scorer = ScorerComponent('s2', {'code': code}).build({})
        rows = [{'messages': ['a']}, {'messages': ['a', 'b']}]
        assert scorer(rows) == [1.0, 2.0]


class TestStageContracts:
    """The LOSS and SCORER channels into their consuming stages."""

    def test_score_emits_one_column_per_scorer(self):  # S20-57
        rows = [{'messages': [{'role': 'user', 'content': 'q'}]} for _ in range(3)]
        scorers = [('math', lambda rs: [1.0] * len(rs)),
                   ('format', lambda rs: [0.5] * len(rs))]
        stage = ScoreStage('sc', {})
        out = stage.invoke({'scorers': scorers, 'trajectory': rows}, [])
        # v5: each wired scorer contributes one named column written back onto copies of the rows
        # under rewards.orm, and the metric port carries one mean per column. There is no reward
        # channel any more -- the columns ride the trajectory.
        assert [row['rewards']['orm'] for row in out['trajectory']] == [{'math': 1.0, 'format': 0.5}] * 3
        assert out['metric']['values'] == {'math': 1.0, 'format': 0.5}
        assert out['metric']['invalid_count'] == 0
        assert 'rewards' not in rows[0], 'the incoming rows must not be mutated in place'

    def test_short_scorer_column_fails_loudly(self):  # S20-57b
        rows = [{'messages': []} for _ in range(3)]
        stage = ScoreStage('sc', {})
        bad = [('math', lambda rs: [1.0, 2.0])]
        with pytest.raises(ComponentError) as excinfo:
            stage.invoke({'scorers': bad, 'trajectory': rows}, [])
        assert 'scores every row' in str(excinfo.value)

    def test_unwired_trajectory_fails_loudly(self):  # S20-57c
        # Control for S20-57b. With no rows the per-slot "already scored" check is vacuously true,
        # so every scorer is skipped and the stage used to hand back a clean empty batch --
        # indistinguishable downstream from a batch that was legitimately drained.
        stage = ScoreStage('sc', {})
        scorer = [('math', lambda rs: [1.0] * len(rs))]
        for inputs in ({'scorers': scorer}, {'scorers': scorer, 'trajectory': []}):
            with pytest.raises(ComponentError) as excinfo:
                stage.invoke(inputs, [])
            assert 'wired trajectory batch' in str(excinfo.value)

    def test_train_step_without_a_wired_loss_fails(self):  # S20-58
        train = TrainStepStage('tr', {'tokenizer': MODEL_ID})
        with pytest.raises(ComponentError) as excinfo:
            train.invoke({'model': object(), 'loss': None}, [])
        assert 'wired loss' in str(excinfo.value)

    def test_driver_requires_a_wired_prompt_stream(self):  # S20-58b
        driver = StreamingDriverComponent('dr', {})
        with pytest.raises(ComponentError) as excinfo:
            driver._build_driver({'engine': [('s', object())]})
        assert 'source control port' in str(excinfo.value)


class TestRegistrySurface:
    """The razor checks the registry itself kept after the v4 lift."""

    def test_loss_options_all_resolve_through_the_loss_component_path(self):
        # The loss component resolves through swift's resolve_loss (twinkle's torch_loss_mapping plus
        # the dev-registered decision losses); the option list must stay inside that set.
        import swift.dev.loss.decision  # noqa: F401 -- registers scoring / distill_rps / ...
        from swift.dev.utils.naming import resolve_loss
        for name in LOSS_OPTIONS:
            assert isinstance(resolve_loss(name), type), name
        # Control: a name outside every registry is refused, not defaulted.
        with pytest.raises(NotImplementedError):
            resolve_loss('no_such_loss')

    def test_optim_and_scheduler_options_mirror_naming(self):
        # registry.py is a pure declaration layer and does not import naming; this pins the two
        # hand-written option tuples to the maps TrainConfig actually resolves through.
        from swift.dev.utils import naming
        assert set(OPTIM_OPTIONS) == set(naming._OPTIM_NAME_MAP)
        assert set(SCHEDULER_OPTIONS) == set(naming._SCHED_NAME_MAP)

    def test_driver_dead_knobs_stay_gone(self):
        params = {p.name for p in REGISTRY['streaming_driver'].params}
        assert not {'batch_size', 'buffer_size', 'driver_config'} & params

    def test_scorer_kind_is_an_open_name(self):
        params = {p.name: p for p in REGISTRY['scorer'].params}
        assert params['kind'].options == ()


class _RecordingSaveModel:
    """A model whose ``save`` writes a real file and records each call.

    ``CheckpointStage`` checks ``os.path.exists`` on the path ``save`` returns,
    so the fake must actually create it; the call list is the firing oracle."""

    def __init__(self):
        self.calls = []

    def save(self, name, output_dir=None, save_optimizer=False):
        # e1c564e93: CheckpointStage passes save_optimizer (profile='training' -> resumable
        # checkpoint); the fake accepts the flag and keeps writing a real file.
        self.calls.append(name)
        path = os.path.join(output_dir or '.', name)
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        with open(path, 'w') as handle:
            handle.write('ckpt')
        return path


class TestCadenceGate:
    """weight_sync / checkpoint fire on the cadence, counted in OPTIMIZER steps
    from the wired step receipt -- not every circle. The oracle is the
    hand-computed firing pattern over a 9-step loop (cadence=3 -> 3/6/9).

    The gate is one shared helper, so the firing pattern is proven through the
    real CheckpointStage (its save surface is the only fake); WeightSyncStage
    runs the identical helper first in invoke, asserted here by its fail-loudly
    branch and end to end by the N09 graph session."""

    def _fired_circles(self, stage, model, circles, *, with_step=True):
        fired = []
        for circle in range(1, circles + 1):
            before = len(model.calls)
            inputs = {'model': model}
            if with_step:
                inputs['step'] = {'optimizer_steps': 1}
            stage.invoke(inputs, [])
            if len(model.calls) > before:
                fired.append(circle)
        return fired

    def test_checkpoint_cadence_gates_saves(self, tmp_path):  # cadence=3 -> 3/6/9
        stage = CheckpointStage('ck', {'cadence': 3, 'name': 'ck', 'output_dir': str(tmp_path)})
        model = _RecordingSaveModel()
        assert self._fired_circles(stage, model, 9) == [3, 6, 9]

    def test_checkpoint_default_cadence_saves_every_circle(self, tmp_path):
        stage = CheckpointStage('ck', {'name': 'ck', 'output_dir': str(tmp_path)})
        model = _RecordingSaveModel()
        assert self._fired_circles(stage, model, 4) == [1, 2, 3, 4]

    def test_checkpoint_cadence_without_step_fails_loudly(self, tmp_path):
        stage = CheckpointStage('ck', {'cadence': 3, 'name': 'ck', 'output_dir': str(tmp_path)})
        with pytest.raises(ComponentError) as excinfo:
            stage.invoke({'model': _RecordingSaveModel()}, [])
        assert 'step' in str(excinfo.value)

    def test_weight_sync_cadence_without_step_fails_loudly(self):
        # The gate runs FIRST in invoke -- it raises before the model/targets
        # check, proving weight_sync is cadence-gated through the same helper.
        stage = WeightSyncStage('sy', {'cadence': 3})
        with pytest.raises(ComponentError) as excinfo:
            stage.invoke({}, [])
        assert 'step' in str(excinfo.value)


class _Ref:
    """A stashed element: a reference whose ``result`` is the payload."""

    def __init__(self, value):
        self._value = value

    def result(self):
        return self._value


def test_deref_resolves_a_stashed_list_behind_a_handle(monkeypatch):
    """F10-R1: the advantage stage's stashed output reaches the session as references the session
    must materialise itself; ``train_step`` then encodes the rows.

    Two reference kinds are pinned, with the REAL ray type for the first: a ``ray.ObjectRef`` carries
    no ``result`` attribute (ray 2.58), so a resolver keyed on ``hasattr(value, "result")`` -- the
    first fix, green on a hand-written handle and still red in the real session -- passes it through
    and the consumer refuses the rows. ``ray.get`` is replaced, not run: the object lives in no
    store here.
    Kills: resolving the outer reference only; resolving by ``result()`` only. Reverse: make
    ``_resolve`` return (False, None) for ObjectRefs -> the first two asserts are red.
    """
    from ray import ObjectRef

    from swift.dev.webui import numeric
    from swift.dev.webui.numeric import deref

    rows = [{'messages': [{'role': 'user', 'content': 'hi'}]}, {'messages': [{'role': 'user', 'content': 'bye'}]}]
    first, second, inner = ObjectRef.from_random(), ObjectRef.from_random(), ObjectRef.from_random()
    outer, nested, holder = ObjectRef.from_random(), ObjectRef.from_random(), ObjectRef.from_random()
    payloads = {
        first: rows[0],
        second: ObjectRef.from_random(),  # the stashed list holds references that are references again
        nested: inner,
        inner: rows[1],
        holder: {'rows': [first]},
    }
    payloads[outer] = [first, second]
    payloads[payloads[second]] = rows[1]
    monkeypatch.setattr(numeric, "_ray_get", lambda ref: payloads[ref])
    assert deref(outer) == rows
    assert deref(holder) == {'rows': [rows[0]]}
    assert deref(nested) == rows[1]
    assert deref(_Ref(rows[0])) == rows[0] and deref(_Ref(_Ref(rows[1]))) == rows[1]
    assert deref(5) == 5 and deref(['a', 'b']) == ['a', 'b']


def test_is_encoded_recognises_every_feature_shape():
    """The consumers' "already encoded, never re-encode" test must hold for every task head, not
    only the causal_lm feature: an embedding feature carries ``anchor_input_ids`` / ``positive_input_ids``
    and NO ``input_ids`` (the template's ``_embedding_encode``), so a test keyed on ``input_ids``
    alone sent it on to the consumer as if it were a raw row.
    Kills: the input_ids-only predicate. Reverse: swap the predicate back -> the first case is False.
    """
    from swift.dev.webui.components.resources import is_encoded
    embedding_feature = {'anchor_input_ids': [1, 2], 'positive_input_ids': [3], 'labels': 1}
    causal_feature = {'input_ids': [1, 2], 'labels': [1, 2]}
    trajectory = {'messages': [{'role': 'user', 'content': 'q'}], 'input_ids': [1, 2], 'labels': [1, 2]}
    raw_row = {'messages': [{'role': 'user', 'content': 'q'}, {'role': 'assistant', 'content': 'a'}]}
    assert is_encoded([embedding_feature]) and is_encoded([causal_feature]) and is_encoded([trajectory])
    assert not is_encoded([raw_row])
    assert not is_encoded([raw_row, causal_feature])  # a mixed batch is a wiring mistake, not a feature list
    assert not is_encoded([]) and not is_encoded({'rows': [raw_row]})
