# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest

from swift.dev.recipe.utils import RolloutGeometry, resolve_driver_batch_budget

# Snapshot states as ``StreamingDriver.state_dict`` writes them: ``handed`` excludes a delivery the
# resume re-hands; ``replay_skip_rows`` counts trained rows (all ``batch_size`` at a batch tail).
MID_BATCH = {'handed': 0, 'consumed_batches': 0, 'replay_skip_rows': 32}
BATCH_TAIL = {'handed': 1, 'consumed_batches': 0, 'replay_skip_rows': 64}


def test_fresh_run_rounds_the_step_budget_up_to_whole_batches():
    assert resolve_driver_batch_budget(7, 8, resume_driver_state=None, global_step=0, batch_size=64) == 1
    assert resolve_driver_batch_budget(8, 8, resume_driver_state=None, global_step=0, batch_size=64) == 1
    assert resolve_driver_batch_budget(9, 8, resume_driver_state=None, global_step=0, batch_size=64) == 2


def test_mid_batch_resume_keeps_budget_for_the_replayed_delivery():
    # checkpoint-4 of a 7-step run: 4 updates trained, the replay carries the other 4, which cover
    # all 3 remaining updates: the replayed batch is the only delivery.
    assert resolve_driver_batch_budget(7, 8, resume_driver_state=MID_BATCH, global_step=4, batch_size=64) == 1


def test_batch_tail_resume_adds_only_the_remaining_batches():
    # checkpoint-8 of a 16-step run: one batch trained in full and dropped from the replay.
    assert resolve_driver_batch_budget(16, 8, resume_driver_state=BATCH_TAIL, global_step=8, batch_size=64) == 2


def test_completed_run_resumes_into_no_further_batches():
    # A save after the run's last step: the driver hands out nothing more.
    assert resolve_driver_batch_budget(7, 8, resume_driver_state=BATCH_TAIL, global_step=7, batch_size=64) == 1


@pytest.mark.parametrize(
    'max_steps,steps_per_batch,batch_size,state,global_step,expected',
    [
        # checkpoint-6 of a 10-step run, 48 rows trained: the replay carries 16 rows (2 updates), the
        # other 2 updates need one more delivery.
        (10, 8, 64, {
            'handed': 0,
            'replay_skip_rows': 48
        }, 6, 2),
        # 256 rows x 16 updates per delivery, 6 updates trained: the replay's 10 updates cover all 4
        # remaining ones: no further delivery.
        (10, 16, 256, {
            'handed': 0,
            'replay_skip_rows': 96
        }, 6, 1),
        # checkpoint-4: the replay carries 32 rows (4 updates), the other 6 need another delivery.
        (10, 8, 64, {
            'handed': 0,
            'replay_skip_rows': 32
        }, 4, 2),
        # One delivery trained in full, 2 updates into the next: 1 handed + the replayed one + 1 more.
        (20, 8, 64, {
            'handed': 1,
            'replay_skip_rows': 16
        }, 10, 3),
        # A batch tail replays nothing: same budget as a fresh count from the checkpoint.
        (16, 8, 64, {
            'handed': 1,
            'replay_skip_rows': 64
        }, 8, 2),
        # A driver that handed nothing yet may store handed=-1 (nothing to replay): never negative.
        (10, 8, 64, {
            'handed': -1,
            'replay_skip_rows': 0
        }, 6, 1),
    ],
)
def test_mid_batch_resume_budgets_the_updates_beyond_the_replayed_rows(max_steps, steps_per_batch, batch_size, state,
                                                                       global_step, expected):
    assert resolve_driver_batch_budget(
        max_steps, steps_per_batch, resume_driver_state=state, global_step=global_step,
        batch_size=batch_size) == expected


@pytest.mark.parametrize('global_step', [8, 9])
def test_progress_past_the_budget_never_goes_negative(global_step):
    assert resolve_driver_batch_budget(
        7, 8, resume_driver_state=BATCH_TAIL, global_step=global_step, batch_size=64) == 1


@pytest.mark.parametrize(
    'train_batch_size,batch_size,steps_per_batch,global_step,expected',
    [
        # ga=1: one update = train_batch_size rows
        (16, 64, 4, 0, 64),  # the driver's snapshot before the first delivery: nothing to skip
        (16, 64, 4, 1, 16),  # one optimizer update inside the delivery
        (16, 64, 4, 3, 48),
        (16, 64, 4, 4, 64),  # batch tail: the delivery is trained in full
        (16, 64, 4, 5, 16),  # one update into the next delivery
        # ga=2: one update consumes train_batch_size x 2 rows, not train_batch_size
        (16, 64, 2, 1, 32),
        (16, 64, 2, 3, 32),
    ],
)
def test_trained_rows_follows_the_global_step_inside_the_delivery(train_batch_size, batch_size, steps_per_batch,
                                                                  global_step, expected):
    geometry = RolloutGeometry(
        dp=2,
        train_batch_size=train_batch_size,
        generation_batch_size=batch_size,
        batch_size=batch_size,
        epochs=1,
        max_steps=7,
        steps_per_batch=steps_per_batch,
    )
    assert geometry.trained_rows(global_step) == expected
