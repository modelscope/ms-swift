import pytest
import torch
from types import SimpleNamespace

from swift.rl_core.advantage import compute_advantages
from swift.rl_core.data import GRPOSample
from swift.rl_core.grpo_algorithm import compute_std_for_dynamic_sampling


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_gdpo_dynamic_sampling_keeps_group_with_equal_raw_sum(dtype):
    """Issue #10626 minimal repro: equal raw reward sums can carry real GDPO signal."""
    rewards_per_func = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=dtype,
    )
    reward_weights = torch.tensor([1.0, 1.0, 1.0], dtype=dtype)

    # Confirm the group has non-zero GDPO advantage signal.
    gdpo_adv, raw_rewards = compute_advantages(
        rewards_per_func,
        reward_weights,
        num_generations=4,
        scale_rewards='gdpo',
    )
    assert raw_rewards.std().item() == 0.0
    assert gdpo_adv.abs().max().item() > 0.5

    # GDPO dynamic sampling must keep this group (std > 0).
    gdpo_std = compute_std_for_dynamic_sampling(
        rewards_per_func,
        reward_weights,
        num_generations=4,
        scale_rewards='gdpo',
    )
    assert gdpo_std.dtype == dtype
    assert torch.all(gdpo_std > 0)

    # Non-GDPO estimators still depend only on the raw weighted sum (std == 0).
    for mode in ('group', 'batch', 'none'):
        other_std = compute_std_for_dynamic_sampling(
            rewards_per_func,
            reward_weights,
            num_generations=4,
            scale_rewards=mode,
        )
        assert torch.all(other_std == 0)


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_gdpo_dynamic_sampling_drops_anticorrelated_different_scale_rewards(dtype):
    """Reverse mismatch: different-scale anti-correlated rewards cancel under GDPO."""
    rewards_per_func = torch.tensor(
        [
            [0.0, 10.0],
            [0.0, 10.0],
            [1.0, 0.0],
            [1.0, 0.0],
        ],
        dtype=dtype,
    )
    reward_weights = torch.tensor([1.0, 1.0], dtype=dtype)

    raw_std = compute_std_for_dynamic_sampling(
        rewards_per_func,
        reward_weights,
        num_generations=4,
        scale_rewards='group',
    )
    assert torch.all(raw_std > 0)

    gdpo_std = compute_std_for_dynamic_sampling(
        rewards_per_func,
        reward_weights,
        num_generations=4,
        scale_rewards='gdpo',
    )
    assert torch.all(gdpo_std == 0)


def test_gdpo_dynamic_sampling_edge_cases():
    # Group 0: constant rewards -> drop
    # Group 1: varying reward with zero weight -> drop
    # Group 2: all-NaN and constant+NaN -> drop
    # Group 3: equal raw sum with GDPO signal -> keep
    # Group 4: partial NaN with varying valid values -> keep
    rewards_per_func = torch.tensor(
        [
            # Group 0: constant
            [1.0, 2.0, 3.0],
            [1.0, 2.0, 3.0],
            [1.0, 2.0, 3.0],
            [1.0, 2.0, 3.0],
            # Group 1: only reward 0 varies, but weight 0 is 0.0 (tested separately below)
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            # Group 2: NaNs with no valid variation
            [float('nan'), 1.0, 2.0],
            [float('nan'), float('nan'), 2.0],
            [float('nan'), 1.0, 2.0],
            [float('nan'), 1.0, 2.0],
            # Group 3: partial NaN with valid variation
            [1.0, float('nan'), 0.0],
            [2.0, float('nan'), 0.0],
            [float('nan'), float('nan'), 0.0],
            [float('nan'), float('nan'), 0.0],
        ],
        dtype=torch.float32,
    )
    weights = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32)
    stds = compute_std_for_dynamic_sampling(
        rewards_per_func,
        weights,
        num_generations=4,
        scale_rewards='gdpo',
    )
    assert torch.all(stds[0:4] == 0)
    assert torch.all(stds[4:8] > 0)
    assert torch.all(stds[8:12] == 0)
    assert torch.all(stds[12:16] > 0)
    assert torch.isfinite(stds).all()

    # Zero-weighted varying reward must not trigger keeping the group.
    zero_w_rewards = torch.tensor(
        [
            [0.0, 1.0],
            [1.0, 1.0],
            [0.0, 1.0],
            [1.0, 1.0],
        ],
        dtype=torch.float32,
    )
    zero_w = torch.tensor([0.0, 1.0], dtype=torch.float32)
    assert torch.all(compute_std_for_dynamic_sampling(zero_w_rewards, zero_w, 4, scale_rewards='gdpo') == 0)

    # num_generations == 1 and 0 reward functions return all zeros.
    assert torch.all(compute_std_for_dynamic_sampling(zero_w_rewards, torch.ones(2), 1, scale_rewards='gdpo') == 0)
    empty_funcs = torch.zeros((4, 0), dtype=torch.float32)
    assert torch.all(compute_std_for_dynamic_sampling(empty_funcs, torch.zeros(0), 4, scale_rewards='gdpo') == 0)


def test_grpo_trainer_compute_std_and_dynamic_sampling_with_gdpo(monkeypatch):
    import swift.rlhf_trainers.grpo_trainer as grpo_trainer_mod
    from swift.rlhf_trainers.grpo_trainer import GRPOTrainer

    monkeypatch.setattr(grpo_trainer_mod, 'gather_object', lambda xs: list(xs))

    trainer = object.__new__(GRPOTrainer)
    trainer.accelerator = SimpleNamespace(device=torch.device('cpu'), process_index=0, is_main_process=False)
    trainer.model = SimpleNamespace(training=True)
    trainer.num_generations = 4
    trainer.num_generations_eval = 4
    trainer.dynamic_num_samples = False
    trainer.scale_rewards = 'gdpo'
    trainer.reward_weights = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32)
    trainer.max_resample_times = 2
    trainer.args = SimpleNamespace(generation_batch_size=4, report_to=[])
    trainer.template = SimpleNamespace(truncation_strategy='delete')

    samples = [
        GRPOSample(messages=[{
            'role': 'user',
            'content': f'p-{i}'
        }], prompt_id='p0', request_id=f'r{i}') for i in range(4)
    ]
    rewards_per_func = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
    )

    # Fixed group size path keeps the GDPO-signal group without resampling.
    stds = trainer.compute_std(samples, rewards_per_func)
    assert torch.all(stds > 0)

    def _fail_if_resampled():
        raise AssertionError('GDPO-signal group should not trigger resampling')

    trainer.dynamic_resample_iterator = iter(())
    monkeypatch.setattr(trainer, '_generate_completions', lambda s: _fail_if_resampled())
    out_samples, out_rewards = trainer._dynamic_sampling(samples, rewards_per_func)
    assert len(out_samples) == 4
    assert torch.equal(out_rewards, rewards_per_func)

    # Variable group size (dynamic_num_samples=True) path also preserves GDPO signal
    # and handles duplicate request_ids and singleton groups cleanly.
    trainer.dynamic_num_samples = True
    dyn_samples = [
        GRPOSample(messages=[], prompt_id='p0', request_id='r0'),
        GRPOSample(messages=[], prompt_id='p0', request_id='r0'),  # duplicate req_id
        GRPOSample(messages=[], prompt_id='p0', request_id='r1'),
        GRPOSample(messages=[], prompt_id='p0', request_id='r2'),
        GRPOSample(messages=[], prompt_id='p0', request_id='r3'),
        GRPOSample(messages=[], prompt_id='p1', request_id='r4'),  # singleton group
    ]
    dyn_rewards = torch.tensor(
        [
            [0.0, 0.0, 0.0],  # superseded by last r0 entry
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    dyn_stds = trainer.compute_std(dyn_samples, dyn_rewards)
    assert torch.all(dyn_stds[:5] > 0)
    assert dyn_stds[5].item() == 0.0


def test_megatron_grpo_trainer_dynamic_sampling_with_gdpo(monkeypatch):
    pytest.importorskip('megatron')
    import swift.megatron.trainers.grpo_trainer as megatron_grpo_mod
    from swift.megatron.trainers.grpo_trainer import MegatronGRPOTrainer

    monkeypatch.setattr(megatron_grpo_mod, 'gather_object', lambda xs: list(xs))
    monkeypatch.setattr(megatron_grpo_mod, 'gather', lambda t: t)

    trainer = object.__new__(MegatronGRPOTrainer)
    trainer.device = torch.device('cpu')
    trainer.unwrapped_models = [SimpleNamespace(training=True)]
    trainer.num_generations = 4
    trainer.num_generations_eval = 4
    trainer.scale_rewards = 'gdpo'
    trainer.reward_weights = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32)
    trainer.max_resample_times = 2
    trainer.generation_batch_size = 4
    trainer.per_device_generation_batch_size = 4
    trainer.process_index = 0
    trainer.truncation_strategy = 'delete'

    samples = [GRPOSample(messages=[{'role': 'user', 'content': f'p-{i}'}]) for i in range(4)]
    rewards_per_func = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
    )

    out_samples, out_rewards = trainer._dynamic_sampling(samples, rewards_per_func)
    assert len(out_samples) == 4
    assert torch.equal(out_rewards, rewards_per_func)
