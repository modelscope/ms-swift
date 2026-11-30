# Copyright (c) ModelScope Contributors. All rights reserved.
"""The prompt-stream cursor persisted at a policy checkpoint (P7 and its residual edge P17).

``build_policy_driver`` puts the StreamingDriver on a ray group iterating a *serialized copy* of the
prompt dataloader, so the client object's own counters never advance. P7 persisted the driver's
``prompts_drawn`` instead of the client's offset. P17 is the residual edge: ``prompts_drawn`` is
run-local, so on a resumed run it must be added to the restored position rather than compared against
the absolute ``consumed_train_samples``.
"""
import pytest

from swift.dev.recipe.utils import prompt_stream_state, prompts_drawn


class _Dataloader:

    def __init__(self, consumed):
        self._consumed = consumed

    def get_state(self):
        return {'offset': self._consumed, 'consumed_train_samples': self._consumed}


class _Driver:

    def __init__(self, state):
        self._state = state

    def state_dict(self):
        return self._state


@pytest.mark.parametrize(
    ('name', 'client_consumed', 'driver_state', 'fallback_drawn', 'baseline', 'expected'),
    [
        # P7: a fresh ray run -- the client stays at 0, the driver's draw count is the real cursor.
        ('fresh_ray', 0, {'prompts_drawn': 8}, 0, 0, 8),
        # P17: a resumed run -- base 16 restored, 8 more drawn this run => 24, not 16.
        ('resumed_advances_past_base', 16, {'prompts_drawn': 8}, 0, 16, 24),
        # Whichever of the client position and base + draws is further along wins.
        ('client_already_as_far', 24, {'prompts_drawn': 8}, 0, 16, 24),
        # After close() the actor pool is released and state_dict() hands back a raw list.
        ('closed_pool_empty_list', 16, [], 8, 16, 24),
        ('closed_pool_list_of_empty_dict', 16, [{}], 8, 16, 24),
        ('fresh_closed_pool_fallback', 0, [], 8, 0, 8),
        # Nothing drawn yet must not move the restored position backwards or forwards.
        ('no_draws_keeps_base', 16, {'prompts_drawn': 0}, 0, 16, 16),
        ('no_draws_fresh', 0, {'prompts_drawn': 0}, 0, 0, 0),
    ],
)
def test_persisted_prompt_cursor(name, client_consumed, driver_state, fallback_drawn, baseline, expected):
    state = prompt_stream_state(_Dataloader(client_consumed), _Driver(driver_state), fallback_drawn, baseline)
    assert state['consumed_train_samples'] == expected, name
    assert state['offset'] == expected, name


def test_resumed_re_save_does_not_replay_consumed_prompts():
    """P17 regression: the re-saved checkpoint must advance past the restored position.

    Reverse: restore the pre-fix comparison (``drawn > consumed`` with no baseline) and this row
    persists 16 again, so a second resume replays prompts 16-23.
    """
    restored = _Dataloader(16)
    after_two_more_steps = _Driver({'prompts_drawn': 8})
    state = prompt_stream_state(restored, after_two_more_steps, 0, 16)
    assert state['consumed_train_samples'] == 24
    # A second resume from that checkpoint must start at 24, not replay 16-23.
    second = prompt_stream_state(_Dataloader(state['consumed_train_samples']), _Driver({'prompts_drawn': 8}), 0,
                                  state['consumed_train_samples'])
    assert second['consumed_train_samples'] == 32


def test_client_state_is_not_mutated():
    dataloader = _Dataloader(16)
    prompt_stream_state(dataloader, _Driver({'prompts_drawn': 8}), 0, 16)
    assert dataloader.get_state()['consumed_train_samples'] == 16


def test_unreadable_driver_cursor_falls_back_instead_of_raising():
    """``fit_rollout`` reads the cursor inside its ``finally``: a dead actor pool must not turn the
    read into a second error that replaces the training error.

    Reverse: let ``prompts_drawn`` propagate and this row raises instead of persisting the fallback.
    """

    class _DeadDriver:

        def state_dict(self):
            raise RuntimeError('actor pool released')

    assert prompts_drawn(_DeadDriver()) is None
    state = prompt_stream_state(_Dataloader(16), _DeadDriver(), 8, 16)
    assert state['consumed_train_samples'] == 24
