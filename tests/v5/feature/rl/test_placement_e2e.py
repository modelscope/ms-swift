# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest
from twinkle.data_format import last_assistant_text

from tests.v5.feature.rl.conftest import rl_configs, run_rl


@pytest.mark.slow
@pytest.mark.accel(2)
def test_standalone_grpo_nccl_sync_disjoint_gpus(tiny_qwen2_5, rl_data, tmp_path, assert_rl_trained):
    """A standalone GRPO run puts the sampler on its OWN GPU and NCCL-syncs the policy each window.

    The sampler group is disjoint from the trainer's; the in-place publish is unconditional and drives
    a plain NCCL broadcast of the merged base weights. The run must stay strictly on-policy
    (``version_span_mean == 0``) and ``policy_version`` must advance by >= 2 across the three windows:
    a standalone run has NO initial hand-over, so a skipped publish leaves the sampler on its
    disk-loaded base weights for the whole run.
    """
    configs = rl_configs(
        rl_type='grpo',
        model=tiny_qwen2_5,
        model_type='qwen2',
        template='qwen2_5',
        dataset=rl_data.prompt_only(n=6),
        out_dir=str(tmp_path / 'out_disagg_grpo'),
        nproc=1,
        max_steps=6,
        rlhf_over={'num_generations': 2},
        reward_over={'orm': [_varied_content_reward]},
        rollout_over={
            'sampler_mode': 'standalone',
            'sampler_parallel_spec': 'dp1'
        },
        generation_over={
            'temperature': 1.0,
            'top_p': 1.0,
            'max_new_tokens': 16
        },
    )
    history = run_rl(configs)

    # Anti-degeneracy guard: the training assertions also hold under colocate, so pin the placement from
    # the resolved config via plan_device_groups and require disjoint groups with colocate=False.
    from swift.dev.recipe.utils import MODEL_GROUP, SAMPLER_GROUP, plan_device_groups

    rollout_config = configs['rollout_config']
    assert rollout_config.sampler_mode == 'standalone', (
        f'the resolved run downgraded sampler_mode to {rollout_config.sampler_mode!r}: this test must exercise the '
        f'standalone placement (sampler on its OWN GPUs, policy pushed by NCCL), not a colocate hand-over')
    # Sampler world size as initialize_rl_devices computes it: per-replica engine width (tp x pp) times
    # the replica count (dp), read off the resolved rollout_config for the backend in play.
    if rollout_config.rollout_sampler == 'sglang':
        sampler_ws = (rollout_config.sglang_tp_size * rollout_config.sglang_pp_size * rollout_config.sglang_dp_size)
    else:
        sampler_ws = (
            rollout_config.vllm_tensor_parallel_size * rollout_config.vllm_pipeline_parallel_size
            * rollout_config.vllm_data_parallel_size)
    groups, colocate = plan_device_groups(configs['distributed_config'].world_size, rollout_config.sampler_mode,
                                          sampler_ws, [])
    assert not colocate, 'plan_device_groups resolved colocate=True for a standalone run'
    ranks = dict(groups)
    model_ranks, sampler_ranks = set(ranks[MODEL_GROUP]), set(ranks[SAMPLER_GROUP])
    assert model_ranks.isdisjoint(sampler_ranks), (
        f'trainer {sorted(model_ranks)} and sampler {sorted(sampler_ranks)} device groups OVERLAP: an NCCL '
        f'broadcast between two actors on the SAME card conflicts, so a disjoint layout is required')

    assert_rl_trained(history, configs, 'grpo', max_loss=20.0, require_keys=('policy_version', 'version_span_mean'))

    spans = [r['version_span_mean'] for r in history]
    assert all(s == 0 for s in spans), (
        f'a standalone async_mode="none" run must stay strictly on-policy (every sample trained at the '
        f'version it was generated under), but version_span_mean was non-zero: {spans}')

    # The product reports the live policy version (``policy_version``, from the driver's stats), not a
    # separate ``stream_publishes`` tally; it starts at the initial version and advances by one per publish.
    versions = [r['policy_version'] for r in history]
    assert all(b >= a for a, b in zip(versions, versions[1:])), \
        f'policy_version is a monotone lifetime counter but went backwards: {versions}'
    assert versions[-1] >= versions[0] + 2, (
        f'policy_version only advanced from {versions[0]} to {versions[-1]} across a 3-window standalone '
        f'run (expected >= 2 publishes) -- the policy was not NCCL-broadcast into the separate-GPU sampler per '
        f'window (a skipped publish leaves the sampler on its disk-loaded base weights for the whole run, since '
        f'a standalone run has no initial hand-over): {versions}')
    assert versions[-1] > versions[0], \
        f'policy_version never advanced across the run -- the policy was not re-synced per window: {versions}'


def _varied_content_reward(trajectories, **kwargs):
    """A deterministic ORM reward that varies with completion content (char-sum mod 11, scaled to [0,1)).

    A constant reward across a prompt's group gives advantage std=0 and ``lora_B`` never moves, so the
    reward must be content-keyed for the run to really train.
    """
    return [float(sum(ord(ch) for ch in last_assistant_text(c)) % 11) / 11.0 for c in trajectories]
