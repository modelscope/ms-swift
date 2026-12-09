# Copyright (c) ModelScope Contributors. All rights reserved.
"""Staleness ladder: colocate is the synchronous 0-rung (version span == 0 on every step); the
overlapping regimes require a disaggregated sampler and bound the span to ``max_staleness``
(``one_step_off`` -> 1, ``fully_async`` -> the configured value). The bound is a CEILING assertion --
forcing a nonzero skew observation would be timing-flaky."""
import pytest

from tests.v5.feature.rl.conftest import rl_configs, run_rl
from twinkle.data_format import last_assistant_text


@pytest.mark.slow
@pytest.mark.accel(1)
def test_sync_colocate_is_on_policy_zero_skew(tiny_qwen2_5, rl_data, tmp_path, assert_rl_trained):
    """A colocate ``async_mode='none'`` run is strictly on-policy: it trains, resolves to
    colocate + async none, and ``version_span_mean`` / ``max_partial_span`` are 0 on EVERY step."""
    configs = rl_configs(
        rl_type='grpo',
        model=tiny_qwen2_5,
        model_type='qwen2',
        template='qwen2_5',
        dataset=rl_data.prompt_only(n=6),
        out_dir=str(tmp_path / 'out_async_none'),
        nproc=1,
        max_steps=6,
        rlhf_over={'num_generations': 2},
        reward_over={'orm': [_varied_content_reward]},
        rollout_over={'sampler_mode': 'colocate'},
        generation_over={
            'temperature': 1.0,
            'top_p': 1.0,
            'max_new_tokens': 16
        },
    )
    history = run_rl(configs)

    rc = configs['rollout_config']
    assert rc.sampler_mode == 'colocate', f'expected the synchronous colocate regime, got {rc.sampler_mode!r}'
    assert rc.async_mode == 'none', f'expected async_mode none (staleness 0), got {rc.async_mode!r}'

    assert_rl_trained(history, configs, 'grpo', max_loss=20.0, require_keys=('train/approx_kl', 'train/clip_ratio'))

    for key in ('version_span_mean', 'max_partial_span'):
        series = [r.get(key) for r in history]
        assert all(v == 0 for v in series), (
            f'colocate async_mode none is strictly on-policy, so {key} must be 0 on every step (no sample '
            f'trained against a newer policy); a non-zero span means generation overlapped training and a '
            f'version skew leaked into the synchronous run: {series}')


@pytest.mark.slow
@pytest.mark.accel(2)
def test_one_step_off_disaggregated_staleness_bounded(tiny_qwen2_5, rl_data, tmp_path, assert_rl_trained):
    """``one_step_off`` overlaps one window on a disaggregated sampler; ``version_span_mean`` and
    ``max_partial_span`` must never exceed 1, and ``policy_version`` must advance (a trained policy
    really reached the separate-GPU sampler). Publish always pauses and resumes in-flight generations."""
    configs = rl_configs(
        rl_type='grpo',
        model=tiny_qwen2_5,
        model_type='qwen2',
        template='qwen2_5',
        dataset=rl_data.prompt_only(n=8),
        out_dir=str(tmp_path / 'out_async_one_step_off'),
        nproc=1,
        max_steps=6,
        rlhf_over={
            'num_generations': 2,
            'rollout_importance_sampling_mode': 'token_truncate',
        },
        reward_over={'orm': [_varied_content_reward]},
        rollout_over={
            'sampler_mode': 'disaggregated',
            'async_mode': 'one_step_off',
        },
        generation_over={
            'temperature': 1.0,
            'top_p': 1.0,
            'max_new_tokens': 16
        },
    )
    history = run_rl(configs)
    _assert_overlapping_regime(configs, history, async_mode='one_step_off', max_staleness=1)
    assert_rl_trained(
        history,
        configs,
        'grpo',
        max_loss=20.0,
        require_keys=('version_span_mean', 'max_partial_span', 'policy_version'))

    _assert_staleness_bound(history, max_staleness=1)


@pytest.mark.slow
@pytest.mark.accel(2)
def test_fully_async_disaggregated_staleness_bounded(tiny_qwen2_5, rl_data, tmp_path, assert_rl_trained):
    """``fully_async`` at ``max_staleness=2`` admits two versions ahead; the span bound scales with the
    knob (never exceed 2), catching a deep-buffer bound enforced only at depth 1."""
    configs = rl_configs(
        rl_type='grpo',
        model=tiny_qwen2_5,
        model_type='qwen2',
        template='qwen2_5',
        dataset=rl_data.prompt_only(n=8),
        out_dir=str(tmp_path / 'out_async_fully'),
        nproc=1,
        max_steps=6,
        rlhf_over={
            'num_generations': 2,
            'rollout_importance_sampling_mode': 'token_truncate',
        },
        reward_over={'orm': [_varied_content_reward]},
        rollout_over={
            'sampler_mode': 'disaggregated',
            'async_mode': 'fully_async',
            'max_staleness': 2,
        },
        generation_over={
            'temperature': 1.0,
            'top_p': 1.0,
            'max_new_tokens': 16
        },
    )
    history = run_rl(configs)
    _assert_overlapping_regime(configs, history, async_mode='fully_async', max_staleness=2)
    assert_rl_trained(
        history,
        configs,
        'grpo',
        max_loss=20.0,
        require_keys=('version_span_mean', 'max_partial_span', 'policy_version'))

    _assert_staleness_bound(history, max_staleness=2)


def _assert_overlapping_regime(configs, history, *, async_mode, max_staleness):
    """Anti-degeneracy: pin the RESOLVED overlapping regime (async_mode, disaggregated placement,
    staleness depth) so the bound cannot pass vacuously on a sync/colocate downgrade (span 0 <= any
    bound), and pin the publication BEHAVIOR: ``policy_version`` advanced and ``max_partial_span`` is
    reported (the unconditional pause/resume of in-flight generations)."""
    rc = configs['rollout_config']
    assert rc.async_mode == async_mode, f'async_mode resolved to {rc.async_mode!r}, expected {async_mode!r}'
    assert rc.sampler_mode == 'disaggregated', (
        f'an overlapping regime must place the sampler on its own GPUs, but sampler_mode resolved to '
        f'{rc.sampler_mode!r} (a colocate downgrade would make the staleness bound vacuous)')
    assert rc.max_staleness == max_staleness, (
        f'max_staleness resolved to {rc.max_staleness}, expected {max_staleness}')
    versions = [r['policy_version'] for r in history]
    assert versions[-1] > versions[0], (
        f'policy_version never advanced ({versions}): the overlapping run never pushed a trained policy '
        f'into the disaggregated sampler, so it rolled out on stale disk-loaded weights the whole time')
    assert all('max_partial_span' in r for r in history), (
        'the partial-rollout face (max_partial_span) is absent from some step: a publication must pause and '
        'resume each in-flight generation on the fresh weights, and that abort/resume is what this telemetry '
        'reports -- its absence means the unconditional pause/resume behavior did not run')


def _assert_staleness_bound(history, *, max_staleness):
    """The version span must never exceed the configured staleness on ANY step; a missing in-flight
    gate lets a straggler be consumed at a larger lag and shows up here."""
    for key in ('version_span_mean', 'max_partial_span'):
        series = [r[key] for r in history]
        assert all(v <= max_staleness for v in series), (
            f'{key} exceeded the staleness bound {max_staleness} on some step -- a trajectory was consumed '
            f'more than max_staleness versions after it was generated (the in-flight staleness gate is '
            f'missing, or a version pin was released early): {series}')


def _varied_content_reward(trajectories, **kwargs):
    """Deterministic content-keyed ORM reward (char-sum mod 11, scaled to [0,1)); a constant reward
    would give GRPO std=0 and no training, unrelated to the async regime."""
    return [float(sum(ord(ch) for ch in last_assistant_text(c)) % 11) / 11.0 for c in trajectories]
