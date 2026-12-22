# Copyright (c) ModelScope Contributors. All rights reserved.
"""Eval / checkpoint-storage contracts: periodic eval is honoured, resume continues the trajectory
(the step counter is the strong contract), and save_total_limit rotates without deleting the
just-written checkpoint."""
import os
import pytest
from contextlib import contextmanager

from tests.v5.feature.rl.conftest import rl_configs, run_rl

#: Resume-vs-control relative band, measured on the fixed-seed tiny run (worst rel gap ~1.1e-2):
#: tight enough to fail on a wrong restore, loose enough to absorb DPO's compounded resume jitter.
_RESUME_BAND = 3e-2


@contextmanager
def _captured_eval_results():
    """Spy the offline preference run's periodic val-loss eval, recording each REAL result dict.

    Patch the calling module's OWN bound name (``swift.dev.recipe.supervised.evaluate_loss``): the
    loop calls it from its namespace, so replacing ``swift.dev.recipe.utils.evaluate_loss`` alone
    would be missed.
    """
    import importlib
    supervised_mod = importlib.import_module('swift.dev.recipe.supervised')
    recorded = []
    original = supervised_mod.evaluate_loss

    def _spy(*args, **kwargs):
        result = original(*args, **kwargs)
        if result is not None:
            recorded.append(result)
        return result

    supervised_mod.evaluate_loss = _spy
    try:
        yield recorded
    finally:
        supervised_mod.evaluate_loss = original


@pytest.mark.slow
@pytest.mark.accel(1)
def test_offline_preference_honours_periodic_eval(tiny_qwen2_5, rl_data, tmp_path):
    """An offline preference run HONOURS a periodic val-loss eval: ``split_dataset_ratio>0`` derives
    the eval cadence, and the spied ``evaluate_loss`` must record a finite ``eval_loss`` computed
    through the same ``PreferenceBatchEncoder`` seam training uses."""
    configs = rl_configs(
        rl_type='dpo',
        model=tiny_qwen2_5,
        model_type='qwen2',
        template='qwen2_5',
        dataset=rl_data.preference(n=8),
        out_dir=str(tmp_path / 'out_eval_honour'),
        max_steps=2,
        dataset_over={
            'split_dataset_ratio': 0.5,
            'streaming': False
        },
        ckpt_over={'save_steps': 1},
    )
    with _captured_eval_results() as eval_results:
        history = run_rl(configs)

    assert [row['step'] for row in history] == [1, 2], 'training must continue after periodic evaluation'
    assert any(result.get('step') == 1 for result in eval_results), 'periodic eval did not run after step 1'
    assert eval_results, ('periodic eval never ran: evaluate_loss was never called, so the val split was '
                          'silently dropped instead of scored (the offline eval path regressed, or a W24-style '
                          'refusal was reinstated)')
    eval_losses = [r['eval_loss'] for r in eval_results if 'eval_loss' in r]
    assert eval_losses, f'eval ran but recorded no eval_loss: {eval_results}'
    assert all(x == x and abs(x) != float('inf') for x in eval_losses), \
        f'non-finite eval_loss: {eval_losses} (the eval batch was not encoded through PreferenceBatchEncoder.__call__)'


@pytest.mark.slow
@pytest.mark.accel(1)
def test_offline_preference_resume_continues_trajectory(tiny_qwen2_5, rl_data, tmp_path):
    """Resume continues the trajectory: Phase A saves at step 2, an uninterrupted control trains 4,
    Phase B resumes to 4. The step counter must read [3, 4] (the strong contract); the loss tail must
    match the control within ``_RESUME_BAND`` (catches a gross weight/optimizer/data restore failure)."""
    data = rl_data.preference(n=8)

    configs_a = rl_configs(
        rl_type='dpo',
        model=tiny_qwen2_5,
        model_type='qwen2',
        template='qwen2_5',
        dataset=data,
        out_dir=str(tmp_path / 'phase_a'),
        max_steps=2,
        ckpt_over={'save_steps': 2},
    )
    run_rl(configs_a)
    ckpt2 = os.path.join(configs_a['checkpoint_config'].output_dir, 'checkpoint-2')
    assert os.path.isdir(ckpt2), f'Phase A did not persist the resume checkpoint at {ckpt2}'

    configs_c = rl_configs(
        rl_type='dpo',
        model=tiny_qwen2_5,
        model_type='qwen2',
        template='qwen2_5',
        dataset=data,
        out_dir=str(tmp_path / 'control'),
        max_steps=4,
        ckpt_over={'save_steps': 4},
    )
    control = run_rl(configs_c)

    configs_b = rl_configs(
        rl_type='dpo',
        model=tiny_qwen2_5,
        model_type='qwen2',
        template='qwen2_5',
        dataset=data,
        out_dir=str(tmp_path / 'phase_b'),
        max_steps=4,
        ckpt_over={
            'save_steps': 4,
            'resume_from_checkpoint': ckpt2
        },
    )
    resumed = run_rl(configs_b)

    assert len(control) == 4, f'control produced {len(control)} optimizer steps, expected 4'
    # Load-bearing: the resumed run CONTINUES the optimizer-step counter (does not restart at 1).
    assert [r['step'] for r in resumed] == [3, 4], \
        f'resume did not continue the step counter: {[r["step"] for r in resumed]} (expected [3, 4])'

    dev = [r['loss'] for r in resumed]
    ref = [r['loss'] for r in control[2:]]
    # loss == loss is the NaN test (NaN != itself); not a typo.
    assert all(x == x and abs(x) != float('inf') for x in dev + ref), \
        f'non-finite loss: resumed={dev} control[2:]={ref}'
    gaps = [abs(d - c) / max(abs(c), 1e-8) for d, c in zip(dev, ref)]
    print(f'\nresume trajectory: resumed={dev} control[2:]={ref} rel_gaps={gaps}')
    for i, rel in enumerate(gaps):
        assert rel < _RESUME_BAND, (
            f'resumed step {i + 3} loss {dev[i]:.6f} diverges from the uninterrupted control {ref[i]:.6f} '
            f'(rel {rel:.2e} > band {_RESUME_BAND}) -- resume restored wrong weights / optimizer / RNG / '
            'dataloader position, so the continuation is not the trajectory an unbroken run would take')


def test_ppo_resume_rejects_policy_value_step_mismatch():
    """PPO resume refuses a policy/value checkpoint pair at DIFFERENT completed-step counts (a crash
    between the two writes leaves them a step apart)."""
    from swift.dev.recipe.policy.run_policy import _check_policy_value_step_alignment

    # A pair a step apart (policy at 5, critic at 3) is refused.
    with pytest.raises(ValueError, match='different completed-step counts'):
        _check_policy_value_step_alignment(5, {'consumed_train_samples': 3})

    # An aligned pair is accepted (the guard is a no-op); it validates only, never mutates.
    _check_policy_value_step_alignment(5, {'consumed_train_samples': 5})

    # value_state=None is the single-component resume (no critic to cross-check): accepted.
    _check_policy_value_step_alignment(7, None)

    # A critic state missing the counter reads as 0, so it mismatches a non-zero policy step (refused) --
    # the safe direction: an absent count is never treated as aligned with real progress.
    with pytest.raises(ValueError, match='different completed-step counts'):
        _check_policy_value_step_alignment(4, {})

    # ... and a missing counter at a zero policy step is genuinely aligned (both 0): accepted.
    _check_policy_value_step_alignment(0, {})


@pytest.mark.slow
@pytest.mark.accel(1)
@pytest.mark.parametrize(
    'limit,expected', [
        (None, {'checkpoint-1', 'checkpoint-2', 'checkpoint-3', 'checkpoint-final'}),
        (1, {'checkpoint-final'}),
        (2, {'checkpoint-3', 'checkpoint-final'}),
    ],
    ids=['none', 'one', 'two'])
def test_save_total_limit_rotates_and_protects_current(limit, expected, tiny_qwen2_5, rl_data, tmp_path):
    """``save_total_limit`` keeps the newest N checkpoints and NEVER deletes the one just written:
    rotation sorts by ``(is_current, mtime, name)`` so the current always survives."""
    configs = rl_configs(
        rl_type='dpo',
        model=tiny_qwen2_5,
        model_type='qwen2',
        template='qwen2_5',
        dataset=rl_data.preference(n=8),
        out_dir=str(tmp_path / f'out_limit_{limit}'),
        max_steps=3,
        ckpt_over={
            'save_steps': 1,
            'save_total_limit': limit
        },
    )
    run_rl(configs)

    out_dir = configs['checkpoint_config'].output_dir
    survived = {d for d in os.listdir(out_dir) if d.startswith('checkpoint-')}
    assert survived == expected, (
        f'save_total_limit={limit}: surviving checkpoints {sorted(survived)} != expected {sorted(expected)} '
        '-- rotation either ignored the limit or deleted the wrong (newest/current) checkpoint')
    # The just-saved current checkpoint must ALWAYS survive, whatever the limit.
    final = os.path.join(out_dir, 'checkpoint-final')
    assert os.path.isdir(final), f'save_total_limit={limit}: the current checkpoint-final was pruned'
    assert any(f.endswith('.safetensors') for f in os.listdir(final)), \
        f'save_total_limit={limit}: checkpoint-final has no weights: {sorted(os.listdir(final))}'
