# Copyright (c) ModelScope Contributors. All rights reserved.
"""Online recipes resume through StreamingDriver.state_dict; a resume hands it back via
driver.load_state_dict only AFTER the first weight publication (saved queries return as fresh rollouts)."""
import ast
import pytest
from pathlib import Path
from types import SimpleNamespace

import swift.dev.recipe as recipe_package
from swift.dev.recipe import online
from swift.dev.recipe.utils import RolloutStepState, StepState, restore_rollout_state, rollout_component_states

DRIVER_STATE = {'format': 'twinkle.streaming-driver.v1', 'handed': 3, 'prompts_drawn': 24}
MANAGER_STATE = {'format': 'twinkle.checkpoint-engine-manager.v1', 'version': 7}


class TestRestoreRolloutState:
    """What a resume hands back: the manager's version goes to the engine now, the driver state later."""

    def test_fresh_run_and_data_skip_restore_nothing(self):
        engine = SimpleNamespace(loaded=[])
        engine.load_state_dict = engine.loaded.append
        assert restore_rollout_state({}, engine=engine) is None
        states = {'streaming_driver': DRIVER_STATE, 'checkpoint_manager': MANAGER_STATE}
        assert restore_rollout_state(states, engine=engine, ignore_data_skip=True) is None
        assert engine.loaded == []

    def test_manager_version_first_then_the_driver_state(self):
        engine = SimpleNamespace(loaded=[])
        engine.load_state_dict = engine.loaded.append
        states = {'training': {'micro_step': 4}, 'streaming_driver': DRIVER_STATE, 'checkpoint_manager': MANAGER_STATE}
        assert restore_rollout_state(states, engine=engine) is DRIVER_STATE
        assert engine.loaded == [MANAGER_STATE]

    def test_driver_state_without_manager_state_is_refused(self):
        # twinkle's contract: the restored driver resumes at the saved policy version, which only
        # the manager's state can guarantee. Guessing would train on off-policy stale weights.
        with pytest.raises(ValueError, match='weight-manager state'):
            restore_rollout_state({'streaming_driver': DRIVER_STATE}, engine=SimpleNamespace())


class TestRolloutComponentStates:
    """What a save writes: both states together, or neither."""

    def test_open_driver_reads_its_own_state(self):
        engine = SimpleNamespace(state_dict=lambda: MANAGER_STATE)
        seen = []
        driver = SimpleNamespace(state_dict=lambda trained_rows=0: seen.append(trained_rows) or DRIVER_STATE)
        assert rollout_component_states(driver, engine) == {
            'streaming_driver': DRIVER_STATE,
            'checkpoint_manager': MANAGER_STATE
        }
        # The rows of the delivery the checkpoint already covered travel with the state request.
        assert rollout_component_states(driver, engine, trained_rows=32)['streaming_driver'] is DRIVER_STATE
        assert seen == [0, 32]

    def test_closed_driver_uses_the_snapshot_taken_before_close(self):
        calls = []
        driver = SimpleNamespace(state_dict=lambda: calls.append('read') or [])
        assert rollout_component_states(
            driver, SimpleNamespace(state_dict=lambda: MANAGER_STATE),
            final_driver_state=DRIVER_STATE)['streaming_driver'] is DRIVER_STATE
        assert calls == []

    def test_unreadable_driver_or_engine_saves_neither(self):
        # An engine with no version (the remote weight sync) and a driver whose state is gone
        # (closed, snapshot missed) each leave the pair out: one half cannot be resumed.
        assert rollout_component_states(SimpleNamespace(), SimpleNamespace()) == {}
        assert rollout_component_states(
            SimpleNamespace(state_dict=lambda trained_rows=0: []),
            SimpleNamespace(state_dict=lambda: MANAGER_STATE)) == {}

        def boom():
            raise RuntimeError('actor died')

        assert rollout_component_states(
            SimpleNamespace(state_dict=boom), SimpleNamespace(state_dict=lambda: MANAGER_STATE)) == {}


class _Driver:
    """Records the calls fit_rollout makes, in order."""

    def __init__(self, log, state):
        self.log, self.state, self.closed = log, state, False

    def __iter__(self):
        self.log.append('batch')
        yield [], {}

    def load_state_dict(self, state):
        self.log.append('load')
        self.loaded = state

    def state_dict(self, trained_rows=0):
        if self.closed:
            return []  # the dispatch's raw per-worker list after close
        self.log.append('state')
        return self.state

    def close(self):
        self.closed = True
        self.log.append('close')
        return {}


def _rollout_state():
    state = object.__new__(RolloutStepState)
    state.max_steps, state.global_step, state.model, state.stream_stats = 1, 0, object(), {}
    state.should_stop = lambda: False
    state.begin_rollout_iteration = lambda: None
    state.observe_rollout_batch = lambda facts: None
    state.fold_iteration_metrics = lambda **kwargs: None
    state.resume_driver_state, state.final_driver_state = None, None
    state.save_on_epoch_end = False
    return state


@pytest.fixture
def loop(monkeypatch):
    log = []

    def publish(*args, **kwargs):
        log.append('publish')

    monkeypatch.setattr(online, 'publish_policy', publish)
    monkeypatch.setattr(online, 'reclaim_training_devices', lambda *args, **kwargs: log.append('reclaim'))
    monkeypatch.setattr(online, 'close_driver_preserving_error', lambda driver: driver.close())
    return log


def _fit(state, driver, log):

    def train_batch(rows, facts):
        log.append('train')
        # train_batch must count the optimizer step (StepState.record does global_step += 1), or
        # reached_max() never fires at max_steps=1.
        state.global_step += 1

    online.fit_rollout(
        state,
        driver,
        sampler=None,
        engine=None,
        rollout_config=SimpleNamespace(parameter_sync_step=1),
        colocate=False,
        train_batch=train_batch)


def test_a_resumed_run_applies_the_driver_state_after_the_first_publication(loop):
    """A resumed run loads the driver state after the first publication; a fresh run never loads;
    the final state is read BEFORE close (a closed driver reads empty)."""
    state = _rollout_state()
    state.resume_driver_state = DRIVER_STATE
    driver = _Driver(loop, DRIVER_STATE)
    _fit(state, driver, loop)
    assert loop == ['publish', 'load', 'batch', 'train', 'state', 'close']
    assert driver.loaded is DRIVER_STATE and state.resume_driver_state is None
    assert state.final_driver_state is DRIVER_STATE

    state = _rollout_state()
    _fit(state, _Driver(loop, DRIVER_STATE), loop)
    tail = loop[loop.index('close') + 1:]  # what the second run appended
    assert tail == ['publish', 'batch', 'train', 'state', 'close']


def test_before_rollout_updates_are_published_before_the_first_delivery(loop):
    """The initial reclaim sleeps a colocated sampler; off-policy training must be followed by a
    publication that both updates the rollout weights and wakes that sampler."""
    state = _rollout_state()
    driver = _Driver(loop, DRIVER_STATE)

    def train_batch(rows, facts):
        loop.append('train')
        state.global_step += 1

    online.fit_rollout(
        state,
        driver,
        sampler=None,
        engine=None,
        rollout_config=SimpleNamespace(parameter_sync_step=1),
        colocate=True,
        train_batch=train_batch,
        before_rollout=lambda: loop.append('before') or True,
    )
    assert loop == ['publish', 'reclaim', 'before', 'publish', 'batch', 'reclaim', 'train', 'before', 'state', 'close']


def test_before_rollout_can_stop_without_a_superfluous_publication(loop):
    state = _rollout_state()
    driver = _Driver(loop, DRIVER_STATE)
    online.fit_rollout(
        state,
        driver,
        sampler=None,
        engine=None,
        rollout_config=SimpleNamespace(parameter_sync_step=1),
        colocate=True,
        train_batch=lambda *_args: None,
        before_rollout=lambda: False,
    )
    assert loop == ['publish', 'reclaim', 'state', 'close']


def test_a_failed_state_read_before_close_does_not_mask_the_training_error(loop):
    """The capture runs in a ``finally``: a driver whose actor died raises from ``state_dict``, and
    that second error must not replace the training error or skip the close."""
    state = _rollout_state()

    class _Broken(_Driver):

        def state_dict(self, trained_rows=0):
            raise RuntimeError('actor died')

    driver = _Broken(loop, DRIVER_STATE)
    _fit(state, driver, loop)
    assert driver.closed and state.final_driver_state is None


def _state_classes_built(tree):
    """Names of the step-state classes whose constructors a module calls."""
    built = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            function = node.func
            name = getattr(function, 'attr', None) or getattr(function, 'id', None)
            if name in ('StepState', 'RolloutStepState'):
                built.add(name)
    return built


def test_a_recipe_that_calls_fit_rollout_builds_a_rollout_step_state():
    """Every recipe calling fit_rollout must build a RolloutStepState; a plain StepState cannot
    carry the driver's resume state."""
    callers = {}
    for path in Path(recipe_package.__file__).parent.rglob('*.py'):
        tree = ast.parse(path.read_text(encoding='utf-8'), str(path))
        if any(
                isinstance(node, ast.Call) and getattr(node.func, 'id', None) == 'fit_rollout'
                for node in ast.walk(tree)):
            callers[path.name] = _state_classes_built(tree)
    assert {'run_policy.py', 'run_distill.py'} <= set(callers), callers
    for name, built in callers.items():
        assert 'StepState' not in built, f"{name} calls fit_rollout with a state that cannot carry the driver's"
        assert 'RolloutStepState' in built, f'{name} calls fit_rollout but builds no RolloutStepState'


def test_a_plain_step_state_is_refused_before_the_driver_is_touched(loop):
    """A plain StepState is refused with an AssertionError naming RolloutStepState before anything
    is published or the driver read/closed."""
    state = object.__new__(StepState)
    driver = _Driver(loop, DRIVER_STATE)
    with pytest.raises(AssertionError, match='RolloutStepState'):
        _fit(state, driver, loop)
    assert loop == [] and not driver.closed


class _EpochDriver(_Driver):
    """One delivery whose facts say it hands out the last group of an epoch."""

    def __iter__(self):
        self.log.append('batch')
        yield [], {'epoch_end': 0}


def _fit_with_epoch_save(state, driver, log):

    def train_batch(rows, facts):
        state.global_step += 1

    online.fit_rollout(
        state,
        driver,
        sampler=None,
        engine=None,
        rollout_config=SimpleNamespace(parameter_sync_step=1),
        colocate=False,
        train_batch=train_batch,
        save=lambda name: log.append(f'save:{name}'))


def test_an_epoch_end_delivery_saves_unless_the_run_ends_there(loop):
    """The driver's ``epoch_end`` fact saves at that delivery; a delivery that ends the run leaves
    it to the final save; a delivery without the fact saves nothing."""
    state = _rollout_state()
    state.save_on_epoch_end, state.max_steps = True, 2
    _fit_with_epoch_save(state, _EpochDriver(loop, []), loop)
    assert loop == ['publish', 'batch', 'save:checkpoint-1', 'publish', 'state', 'close']

    loop.clear()
    state = _rollout_state()
    state.save_on_epoch_end = True
    _fit_with_epoch_save(state, _EpochDriver(loop, []), loop)
    assert loop == ['publish', 'batch', 'state', 'close']

    loop.clear()
    state = _rollout_state()
    state.save_on_epoch_end = True
    _fit_with_epoch_save(state, _Driver(loop, []), loop)
    assert loop == ['publish', 'batch', 'state', 'close']


def test_publish_policy_lora_uses_twinkle_manager_sync_signature():
    """vLLM enable_lora must not pass twinkle CheckpointEngineManager an unknown kwarg."""
    from swift.dev.recipe.online import publish_policy

    calls = []

    class _Manager:

        def sync_weights(self, merge_and_sync=True, skip_base_sync=False):
            calls.append((merge_and_sync, skip_base_sync))

    rollout_config = SimpleNamespace(vllm_engine_kwargs={'enable_lora': True}, rollout_sampler='vllm')
    publish_policy(_Manager(), rollout_config, None, None, colocate=False, merge_and_sync=False)
    assert calls == [(False, True)]

    publish_policy(
        _Manager(), SimpleNamespace(vllm_engine_kwargs={}, rollout_sampler='vllm'), None, None, colocate=False)
    assert calls == [(False, True), (True, False)]

    # enable_lora turned on by the builder from the tuner, not by engine_kwargs: same protocol.
    publish_policy(
        _Manager(),
        SimpleNamespace(vllm_engine_kwargs={}, rollout_sampler='vllm'),
        None,
        None,
        colocate=False,
        merge_and_sync=False)
    assert calls[-1] == (False, True)

    # sglang materializes the adapter to a path and still needs the base once.
    publish_policy(
        _Manager(),
        SimpleNamespace(vllm_engine_kwargs={}, rollout_sampler='sglang'),
        None,
        None,
        colocate=False,
        merge_and_sync=False)
    assert calls[-1] == (False, False)
