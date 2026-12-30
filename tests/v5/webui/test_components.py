# Copyright (c) ModelScope Contributors. All rights reserved.
import os
import pytest
from types import SimpleNamespace
from unittest.mock import Mock

from swift.dev.webui.component import ComponentError, RemoteTarget
from swift.dev.webui.components.data import GenerateStage, ScoreStage, StreamingDriverComponent
from swift.dev.webui.components.resources import LossComponent, ModelComponent, RolloutComponent, ScorerComponent
from swift.dev.webui.components.training import CheckpointStage, TrainStepStage, WeightSyncStage
from swift.dev.webui.registry import LOSS_OPTIONS, OPTIM_OPTIONS, REGISTRY, REGISTRY_VERSION, SCHEDULER_OPTIONS
from ._fakes import MODEL_ID


@pytest.mark.parametrize(('params', 'served_backend', 'expected_optimizer', 'expected_scheduler'), [
    ({
        'backend': 'hf'
    }, 'megatron', 'MegatronOptimizer', 'default'),
    ({}, 'transformers', 'AdamW', 'CosineWarmupScheduler'),
    ({}, None, 'AdamW', 'CosineWarmupScheduler'),
    ({
        'backend': 'megatron'
    }, None, 'MegatronOptimizer', 'default'),
    ({
        'distributed_config': {
            'backend': 'hf'
        }
    }, 'megatron', 'AdamW', 'CosineWarmupScheduler'),
])
def test_remote_workflow_configures_optimizer_for_served_backend(monkeypatch, params, served_backend,
                                                                 expected_optimizer, expected_scheduler):
    from swift.dev.builder import remote

    cap = {'model_name': MODEL_ID}
    if served_backend is not None:
        cap['training_backend'] = served_backend
    get = Mock()
    get.return_value.json.return_value = {'supported_models': [cap]}
    handle = Mock()
    monkeypatch.setenv('TWINKLE_SERVER_TOKEN', 'test-token')
    monkeypatch.setattr('requests.get', get)
    monkeypatch.setattr(remote, '_served_training_backends', {})
    monkeypatch.setattr(remote, '_remote_handle', lambda *_: (handle, None))

    component = ModelComponent('model', {'model': MODEL_ID, **params})
    component.remote_target = RemoteTarget('https://gateway.example')
    model = component.build({})
    TrainStepStage('train', {'num_training_steps': 10})._configure_optimizer(model)

    assert handle.set_optimizer.call_args.args[0] == expected_optimizer
    scheduler = handle.set_lr_scheduler.call_args.args[0]
    assert getattr(scheduler, '__name__', scheduler) == expected_scheduler
    if expected_scheduler == 'default':
        assert handle.set_lr_scheduler.call_args.kwargs['lr_decay_style'] == 'cosine'
        assert handle.set_lr_scheduler.call_args.kwargs['lr_decay_steps'] == 10
    if params.get('backend') == 'megatron' or params.get('distributed_config'):
        get.assert_not_called()
    else:
        get.assert_called_once_with(
            'https://gateway.example/api/v1/twinkle/get_server_capabilities',
            headers={'Authorization': 'Bearer test-token'},
            timeout=10)


def test_remote_megatron_train_step_accumulates_inside_one_backward():
    from swift.dev.builder.remote import RemoteLossSpec, RemoteModel
    from swift.dev.config import DistributedConfig

    handle = Mock()
    model = RemoteModel(handle, distributed_config=DistributedConfig(mode='remote', backend='megatron'))
    stage = TrainStepStage('train', {'micro_batch_size': 1, 'gradient_accumulation_steps': 2})
    features = [{'input_ids': [1, 2], 'labels': [1, 2]}, {'input_ids': [3, 4], 'labels': [3, 4]}]

    result = stage.invoke({'model': model, 'loss': RemoteLossSpec('CrossEntropyLoss', {}), 'batch': features}, [])

    handle.forward_backward.assert_called_once_with(
        inputs=features,
        loss_key='train:train',
        micro_batch_size=1,
        gradient_accumulation_steps=1,
        return_outputs=False)
    handle.clip_grad_and_step.assert_called_once_with(
        max_grad_norm=1.0, gradient_accumulation_steps=1, return_metrics=True)
    assert result['optimizer_steps'] == 1


def test_remote_clip_grad_and_step_unwraps_returned_metrics():
    from swift.dev.builder.remote import RemoteModel
    from swift.dev.config import DistributedConfig

    handle = Mock()
    handle.clip_grad_and_step.return_value = SimpleNamespace(result={'loss': '0.1'})
    model = RemoteModel(handle, distributed_config=DistributedConfig(mode='remote', backend='megatron'))
    metrics = model.clip_grad_and_step(max_grad_norm=1.0, return_metrics=True)
    assert metrics == {'loss': '0.1'}


def test_remote_clip_grad_and_step_returns_none_result_as_metrics():
    from swift.dev.builder.remote import RemoteModel
    from swift.dev.config import DistributedConfig

    handle = Mock()
    handle.clip_grad_and_step.return_value = SimpleNamespace(result=None)
    model = RemoteModel(handle, distributed_config=DistributedConfig(mode='remote', backend='megatron'))
    metrics = model.clip_grad_and_step(max_grad_norm=1.0, return_metrics=True)
    assert metrics is None


def test_train_step_propagates_clip_failure_instead_of_metric_fallback():
    from swift.dev.builder.remote import RemoteLossSpec, RemoteModel
    from swift.dev.config import DistributedConfig

    class _FailedStep:

        def result(self):
            raise ValueError('forward/backward failed')

    handle = Mock()
    handle.clip_grad_and_step.return_value = _FailedStep()
    model = RemoteModel(handle, distributed_config=DistributedConfig(mode='remote', backend='megatron'))
    stage = TrainStepStage('train', {'micro_batch_size': 1, 'gradient_accumulation_steps': 2})
    features = [{'input_ids': [1, 2], 'labels': [1, 2]}]

    with pytest.raises(ValueError, match='forward/backward failed'):
        stage.invoke({'model': model, 'loss': RemoteLossSpec('CrossEntropyLoss', {}), 'batch': features}, [])

    handle.calculate_metric.assert_not_called()


@pytest.mark.parametrize('resource', [
    {
        'mode': 'local',
        'cards': [0]
    },
    {
        'mode': 'cluster',
        'cluster_address': 'ray://cluster.example:10001',
        'cluster_gpus': 1
    },
])
def test_native_megatron_workflow_uses_model_optimizer_config(monkeypatch, resource):
    from swift.dev.webui.session import GraphSession

    handle = Mock(spec=['set_optimizer', 'set_lr_scheduler'])
    build_model = Mock(return_value=handle)
    monkeypatch.setattr('swift.dev.builder.model.build_model', build_model)
    session = GraphSession({
        'version':
        REGISTRY_VERSION,
        'workflow_id':
        'native-megatron',
        'resource':
        resource,
        'nodes': [{
            'id': 'model',
            'type': 'model',
            'params': {
                'model': MODEL_ID,
                'backend': 'megatron',
                'train_type': 'full',
                'distributed_config': {
                    'overlap_param_gather_with_optimizer_step': True
                },
            },
        }],
        'edges': [],
    })
    binding = session._build_binding(session._graph.node('model'))
    model = binding.build({})
    TrainStepStage('train', {'num_training_steps': 10})._configure_optimizer(model)

    assert build_model.call_args.kwargs['remote_group']
    assert handle.set_optimizer.call_args.args == ('MegatronOptimizer', )
    assert handle.set_optimizer.call_args.kwargs['overlap_param_gather_with_optimizer_step'] is True
    assert handle.set_lr_scheduler.call_args.args == ('default', )
    assert handle.set_lr_scheduler.call_args.kwargs['lr_decay_style'] == 'cosine'
    assert handle.set_lr_scheduler.call_args.kwargs['lr_decay_steps'] == 10


@pytest.mark.parametrize('remote', [False, True])
def test_rollout_component_places_remote_sampler_in_client_process(monkeypatch, remote):
    from swift.dev.webui.components import resources
    from swift.dev.webui.placement import NUMERIC_GROUP

    calls = []

    class RecordingRollout:

        def __init__(self, *args, **kwargs):
            calls.append(kwargs)

    monkeypatch.setattr(resources, 'build_template_from', lambda *args, **kwargs: object())
    monkeypatch.setattr('twinkle_agentic.rollout.multi_turn.MultiTurnRollout', RecordingRollout)
    component = RolloutComponent('rollout', {})
    if remote:
        component.remote_target = RemoteTarget('https://gateway.example')

    component.build({'sampler': object()})

    assert calls[0]['remote_group'] == (None if remote else NUMERIC_GROUP)


@pytest.mark.parametrize('remote', [False, True])
def test_generate_stage_places_remote_sampler_in_client_process(monkeypatch, remote):
    from swift.dev.webui.components import resources
    from swift.dev.webui.placement import NUMERIC_GROUP

    calls = []

    class RecordingRollout:

        def __init__(self, *args, **kwargs):
            calls.append(kwargs)

    monkeypatch.setattr(resources, 'build_template_from', lambda *args, **kwargs: object())
    monkeypatch.setattr('twinkle_agentic.rollout.MultiTurnRollout', RecordingRollout)
    stage = GenerateStage('generate', {})
    if remote:
        stage.remote_target = RemoteTarget('https://gateway.example')

    stage._rollout_for(object())

    assert calls[0]['remote_group'] == (None if remote else NUMERIC_GROUP)


@pytest.mark.parametrize('remote', [False, True])
def test_streaming_driver_places_remote_sampler_in_client_process(monkeypatch, remote):
    from swift.dev.builder import streaming
    from swift.dev.webui.components import resources
    from swift.dev.webui.placement import NUMERIC_GROUP

    calls = []

    def recording_rollout(*args, **kwargs):
        calls.append(kwargs)
        return object()

    monkeypatch.setattr(resources, 'build_template_from', lambda *args, **kwargs: object())
    monkeypatch.setattr(streaming, 'build_rollout', recording_rollout)
    monkeypatch.setattr(streaming, 'build_streaming_driver', lambda **kwargs: object())
    monkeypatch.setattr(streaming, 'rollout_sampling_params', lambda *args: None)
    component = StreamingDriverComponent('driver', {})
    if remote:
        component.remote_target = RemoteTarget('https://gateway.example')
    prompt = SimpleNamespace(type='dataloader', obj=object())

    component._build_driver({'engine': [('sampler', object())], 'prompts': prompt})

    assert calls[0]['remote_group'] == (None if remote else NUMERIC_GROUP)


class TestLossComponent:
    """kind picks the native registry; code wraps the user's formula."""

    def test_kind_constructs_the_native_loss(self):
        from twinkle.loss import GRPOLoss
        loss = LossComponent('l1', {'kind': 'grpo'}).build({})
        assert isinstance(loss, GRPOLoss)

    def test_unknown_kind_names_the_registry(self):
        from twinkle.loss import torch_loss_mapping
        with pytest.raises(ComponentError) as excinfo:
            LossComponent('l1', {'kind': 'nope'}).build({})
        message = str(excinfo.value)
        assert 'nope' in message
        assert any(name in message for name in torch_loss_mapping)

    def test_unknown_kwarg_is_rejected_not_swallowed(self):
        """GRPO's ``**kwargs`` would silently swallow a bogus knob; the
        constructor whitelist must refuse it by name."""
        with pytest.raises(ComponentError) as excinfo:
            LossComponent('l1', {'kind': 'grpo', 'loss_kwargs': {'bogus': 1}}).build({})
        assert 'bogus' in str(excinfo.value)

    def test_code_form_wraps_the_formula(self):
        from twinkle.loss import Loss
        code = 'def loss(**lanes):\n    return lanes\n'
        user_loss = LossComponent('l2', {'code': code}).build({})
        assert isinstance(user_loss, Loss)
        lanes = user_loss('IN', 'OUT', advantages=[1, 2])
        assert lanes == {'inputs': 'IN', 'outputs': 'OUT', 'advantages': [1, 2]}


class TestScorerComponent:
    """kind reaches the reward_rules plugin registry; code is the user callable."""

    def test_kind_constructs_the_native_scorer(self):
        from twinkle.reward import MathReward
        scorer = ScorerComponent('s1', {'kind': 'math'}).build({})
        assert isinstance(scorer, MathReward)

    def test_unknown_kind_fails_loudly(self):
        with pytest.raises(ComponentError) as excinfo:
            ScorerComponent('s1', {'kind': 'nope'}).build({})
        assert 'nope' in str(excinfo.value)

    def test_code_form_yields_the_user_callable(self):
        code = 'def score(rows):\n    return [float(len(r["messages"])) for r in rows]\n'
        scorer = ScorerComponent('s2', {'code': code}).build({})
        rows = [{'messages': ['a']}, {'messages': ['a', 'b']}]
        assert scorer(rows) == [1.0, 2.0]


class TestStageContracts:
    """The LOSS and SCORER channels into their consuming stages."""

    def test_score_emits_one_column_per_scorer(self):
        rows = [{'messages': [{'role': 'user', 'content': 'q'}]} for _ in range(3)]
        scorers = [('math', lambda rs: [1.0] * len(rs)), ('format', lambda rs: [0.5] * len(rs))]
        stage = ScoreStage('sc', {})
        out = stage.invoke({'scorers': scorers, 'trajectory': rows}, [])
        # each wired scorer contributes one named column under rewards.orm on copies of the rows;
        # the metric port carries one mean per column (no separate reward channel).
        assert [row['rewards']['orm'] for row in out['trajectory']] == [{'math': 1.0, 'format': 0.5}] * 3
        assert out['metric']['values'] == {'math': 1.0, 'format': 0.5}
        assert out['metric']['invalid_count'] == 0
        assert 'rewards' not in rows[0], 'the incoming rows must not be mutated in place'

    def test_short_scorer_column_fails_loudly(self):
        rows = [{'messages': []} for _ in range(3)]
        stage = ScoreStage('sc', {})
        bad = [('math', lambda rs: [1.0, 2.0])]
        with pytest.raises(ComponentError) as excinfo:
            stage.invoke({'scorers': bad, 'trajectory': rows}, [])
        assert 'scores every row' in str(excinfo.value)

    def test_unwired_trajectory_fails_loudly(self):
        # With no rows the per-slot "already scored" check is vacuously true; an unwired trajectory
        # must fail loudly rather than hand back a clean empty batch.
        stage = ScoreStage('sc', {})
        scorer = [('math', lambda rs: [1.0] * len(rs))]
        for inputs in ({'scorers': scorer}, {'scorers': scorer, 'trajectory': []}):
            with pytest.raises(ComponentError) as excinfo:
                stage.invoke(inputs, [])
            assert 'wired trajectory batch' in str(excinfo.value)

    def test_train_step_without_a_wired_loss_fails(self):
        train = TrainStepStage('tr', {'tokenizer': MODEL_ID})
        with pytest.raises(ComponentError) as excinfo:
            train.invoke({'model': object(), 'loss': None}, [])
        assert 'wired loss' in str(excinfo.value)

    def test_driver_requires_a_wired_prompt_stream(self):
        driver = StreamingDriverComponent('dr', {})
        with pytest.raises(ComponentError) as excinfo:
            driver._build_driver({'engine': [('s', object())]})
        assert 'source control port' in str(excinfo.value)


class TestRegistrySurface:
    """Checks on the registry itself."""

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
        # CheckpointStage passes save_optimizer (profile='training' -> resumable checkpoint);
        # the fake accepts the flag and keeps writing a real file.
        self.calls.append(name)
        path = os.path.join(output_dir or '.', name)
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        with open(path, 'w') as handle:
            handle.write('ckpt')
        return path


class TestCadenceGate:
    """weight_sync / checkpoint fire on the cadence, counted in OPTIMIZER steps from the wired step
    receipt -- not every circle. The gate is one shared helper, proven here through the real
    CheckpointStage and WeightSyncStage's fail-loudly branch."""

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
    """Stashed outputs reach the session as references it must materialise itself: a
    ``ray.ObjectRef`` carries no ``result`` attribute, so resolution must handle both ObjectRefs
    and ``result()`` handles, including nesting. ``ray.get`` is replaced, not run."""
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
        holder: {
            'rows': [first]
        },
    }
    payloads[outer] = [first, second]
    payloads[payloads[second]] = rows[1]
    monkeypatch.setattr(numeric, '_ray_get', lambda ref: payloads[ref])
    assert deref(outer) == rows
    assert deref(holder) == {'rows': [rows[0]]}
    assert deref(nested) == rows[1]
    assert deref(_Ref(rows[0])) == rows[0] and deref(_Ref(_Ref(rows[1]))) == rows[1]
    assert deref(5) == 5 and deref(['a', 'b']) == ['a', 'b']


def test_is_encoded_recognises_every_feature_shape():
    """The "already encoded, never re-encode" test must hold for every task head: an embedding
    feature carries ``anchor_input_ids`` / ``positive_input_ids`` and NO ``input_ids``."""
    from swift.dev.webui.components.resources import is_encoded
    embedding_feature = {'anchor_input_ids': [1, 2], 'positive_input_ids': [3], 'labels': 1}
    causal_feature = {'input_ids': [1, 2], 'labels': [1, 2]}
    trajectory = {'messages': [{'role': 'user', 'content': 'q'}], 'input_ids': [1, 2], 'labels': [1, 2]}
    raw_row = {'messages': [{'role': 'user', 'content': 'q'}, {'role': 'assistant', 'content': 'a'}]}
    assert is_encoded([embedding_feature]) and is_encoded([causal_feature]) and is_encoded([trajectory])
    assert not is_encoded([raw_row])
    assert not is_encoded([raw_row, causal_feature])  # a mixed batch is a wiring mistake, not a feature list
    assert not is_encoded([]) and not is_encoded({'rows': [raw_row]})
