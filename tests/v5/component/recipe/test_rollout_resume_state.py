# Copyright (c) ModelScope Contributors. All rights reserved.
"""The online recipes resume through the streaming driver's own component state.

``StreamingDriver.state_dict`` (twinkle #399) holds the prompt stream as the driver sees it: the
dataloader cursor inside its actor, the rows drawn but not yet trained and the queries not yet
handed out. A checkpoint saves it with the weight manager's version; a resume hands it back
through ``driver.load_state_dict`` -- after the first weight publication, because the saved
queries come back as fresh rollouts. Before this the recipes persisted a hand-computed draw
cursor, which skipped every drawn-but-untrained prompt on resume.
"""
from types import SimpleNamespace

import pytest

from swift.dev.recipe import online
from swift.dev.recipe.utils import (
    RolloutStepState,
    rollout_component_states,
    restore_rollout_state,
)

DRIVER_STATE = {"format": "twinkle.streaming-driver.v1", "handed": 3, "prompts_drawn": 24}
MANAGER_STATE = {"format": "twinkle.checkpoint-engine-manager.v1", "version": 7}


class TestRestoreRolloutState:
    """What a resume hands back: the manager's version goes to the engine now, the driver state later."""

    def test_fresh_run_and_data_skip_restore_nothing(self):
        engine = SimpleNamespace(loaded=[])
        engine.load_state_dict = engine.loaded.append
        assert restore_rollout_state({}, engine=engine) is None
        states = {"streaming_driver": DRIVER_STATE, "checkpoint_manager": MANAGER_STATE}
        assert restore_rollout_state(states, engine=engine, ignore_data_skip=True) is None
        assert engine.loaded == []

    def test_manager_version_first_then_the_driver_state(self):
        engine = SimpleNamespace(loaded=[])
        engine.load_state_dict = engine.loaded.append
        states = {"training": {"micro_step": 4}, "streaming_driver": DRIVER_STATE, "checkpoint_manager": MANAGER_STATE}
        assert restore_rollout_state(states, engine=engine) is DRIVER_STATE
        assert engine.loaded == [MANAGER_STATE]

    def test_driver_state_without_manager_state_is_refused(self):
        # twinkle's contract: the restored driver resumes at the saved policy version, which only
        # the manager's state can guarantee. Guessing would train on off-policy stale weights.
        with pytest.raises(ValueError, match="weight-manager state"):
            restore_rollout_state({"streaming_driver": DRIVER_STATE}, engine=SimpleNamespace())


class TestRolloutComponentStates:
    """What a save writes: both states together, or neither."""

    def test_open_driver_reads_its_own_state(self):
        engine = SimpleNamespace(state_dict=lambda: MANAGER_STATE)
        driver = SimpleNamespace(state_dict=lambda: DRIVER_STATE)
        assert rollout_component_states(driver, engine) == {
            "streaming_driver": DRIVER_STATE, "checkpoint_manager": MANAGER_STATE}

    def test_closed_driver_uses_the_snapshot_taken_before_close(self):
        calls = []
        driver = SimpleNamespace(state_dict=lambda: calls.append("read") or [])
        assert rollout_component_states(driver, SimpleNamespace(state_dict=lambda: MANAGER_STATE),
                                        final_driver_state=DRIVER_STATE)["streaming_driver"] is DRIVER_STATE
        assert calls == []

    def test_unreadable_driver_or_engine_saves_neither(self):
        # An engine with no version (the remote weight sync) and a driver whose state is gone
        # (closed, snapshot missed) each leave the pair out: one half cannot be resumed.
        assert rollout_component_states(SimpleNamespace(), SimpleNamespace()) == {}
        assert rollout_component_states(SimpleNamespace(state_dict=lambda: []),
                                        SimpleNamespace(state_dict=lambda: MANAGER_STATE)) == {}

        def boom():
            raise RuntimeError("actor died")

        assert rollout_component_states(SimpleNamespace(state_dict=boom),
                                        SimpleNamespace(state_dict=lambda: MANAGER_STATE)) == {}


class _Driver:
    """Records the calls fit_rollout makes, in order."""

    def __init__(self, log, state):
        self.log, self.state, self.closed = log, state, False

    def __iter__(self):
        self.log.append("batch")
        yield [], {}

    def load_state_dict(self, state):
        self.log.append("load")
        self.loaded = state

    def state_dict(self):
        if self.closed:
            return []  # the dispatch's raw per-worker list after close
        self.log.append("state")
        return self.state

    def close(self):
        self.closed = True
        self.log.append("close")
        return {}


def _rollout_state():
    state = object.__new__(RolloutStepState)
    state.max_steps, state.global_step, state.model, state.stream_stats = 1, 0, object(), {}
    state.should_stop = lambda: False
    state.begin_rollout_iteration = lambda: None
    state.observe_rollout_batch = lambda facts: None
    state.fold_iteration_metrics = lambda **kwargs: None
    state.resume_driver_state, state.final_driver_state = None, None
    return state


@pytest.fixture
def loop(monkeypatch):
    log = []

    def publish(*args, **kwargs):
        log.append("publish")

    monkeypatch.setattr(online, "publish_policy", publish)
    monkeypatch.setattr(online, "reclaim_training_devices", lambda *args, **kwargs: None)
    monkeypatch.setattr(online, "close_driver_preserving_error", lambda driver: driver.close())
    return log


def _fit(state, driver, log):
    online.fit_rollout(state, driver, sampler=None, engine=None, rollout_config=SimpleNamespace(parameter_sync_step=1),
                       colocate=False, train_batch=lambda rows, facts: log.append("train"))


def test_a_resumed_run_applies_the_driver_state_after_the_first_publication(loop):
    """PLAN (case | input | expected | failure it kills):
    resumed | ``resume_driver_state`` set | publish -> load -> first batch | the saved queries
    generating before the restored weights are on the sampler
    fresh   | no state to apply                         | publish -> first batch, no load      | a load call on an unsaved run
    final   | the loop ends                            | the state is read BEFORE close        | reading a closed driver (empty list)
    Reverse: move the load above ``sync`` -> the first case's order fails; drop the finally capture -> the third fails.
    """
    state = _rollout_state()
    state.resume_driver_state = DRIVER_STATE
    driver = _Driver(loop, DRIVER_STATE)
    _fit(state, driver, loop)
    assert loop == ["publish", "load", "batch", "train", "state", "close"]
    assert driver.loaded is DRIVER_STATE and state.resume_driver_state is None
    assert state.final_driver_state is DRIVER_STATE

    state = _rollout_state()
    _fit(state, _Driver(loop, DRIVER_STATE), loop)
    tail = loop[loop.index("close") + 1:]  # what the second run appended
    assert tail == ["publish", "batch", "train", "state", "close"]


def test_a_failed_state_read_before_close_does_not_mask_the_training_error(loop):
    """The capture runs in a ``finally``: a driver whose actor died raises from ``state_dict``, and
    that second error must not replace the training error or skip the close."""
    state = _rollout_state()

    class _Broken(_Driver):

        def state_dict(self):
            raise RuntimeError("actor died")

    driver = _Broken(loop, DRIVER_STATE)
    _fit(state, driver, loop)
    assert driver.closed and state.final_driver_state is None
