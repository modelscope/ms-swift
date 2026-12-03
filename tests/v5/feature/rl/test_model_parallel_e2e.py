# Copyright (c) ModelScope Contributors. All rights reserved.
"""RL x Megatron MODEL-PARALLEL end-to-end regression (TP / CP / SP / PP, and the PPO critic group).

The backend suite (test_backends_e2e) pins megatron RL at DP-only layouts; every online-RL test there
runs tp=cp=pp=1. This file pins the parallel dimensions the swift5-regression-exps harness reproduced
real defects on, so a regression fails HERE instead of only in a manual 8-card run:

PLAN (case | input | expected | failure it kills):
* tp2cp2_sp | GRPO, world=8 tp2 cp2 sp (dp=2), bf16+auto, gpg loss + score_centering (the REPRO-2
  command's topology), colocate vLLM, 2 steps
  | optimizer steps, finite loss, GRPO fingerprint keys, non-zero lora_B, checkpoint on disk
  | REPRO-2: the dispatch fan-out sent forward_backward to only 4 of the 8 mesh ranks and the run
    deadlocked in NCCL. A hang is converted to a FAILURE by the timeout mark (pytest-timeout), so a
    re-broken stride fails the suite instead of stalling it.
* cp2 | GRPO, world=2 cp2 (dp=1), bf16+auto (TE has no fp32 CP backend), 2 steps
  | same post-conditions
  | REPRO-3: the RL batch skipped the packed/cu_seqlens path CP requires (_cp_needs_packing) and the
    token columns were not padded to 2*cp (pad_cp_batch) -- the CP restore then read misaligned rows.
* tp2_sp | GRPO, world=2 tp2 sp (dp=1), bf16+auto, 2 steps
  | same post-conditions
  | the TP-sharded vocab/logps gather under sequence parallelism: a wrong gather silently corrupts
    the policy logps (finite loss, wrong gradient) or hangs the TP group.
* pp2 | GRPO, world=2 pp2 (dp=1), bf16+auto, 2 steps
  | same post-conditions
  | the pipeline schedule + the bridge export gathering weights across PP stages for the sampler
    weight sync -- a PP-only export gap leaves the sampler on stale weights.
* ppo_critic_group | PPO, world=2 policy (dp=2) + the critic's OWN single-rank DeviceGroup, colocate
  | policy steps + value_loss + train/total_reward, value_model checkpoint beside the policy
  | the critic built with the POLICY's DistributedConfig: a world-1 critic actor received a dp=2
    mesh and MegatronOptimizerGroup.__post_init__ called dist.new_group on ranks outside its
    process group ("the new group's world size should be less or equal..."). build_critic must
    rewrite the placement to the critic's own group (critic_parallel_spec, None = single rank).

All cases roll out for real (colocate vLLM + per-step weight sync) and train with a content-keyed
reward so the group-relative advantage is non-degenerate (a constant reward gives std=0 -> zero
advantage -> lora_B never moves). bf16 + attn_impl='auto' throughout: TE has no fp32 CP backend, and
one dtype band keeps the cases comparable. No cross-layout loss parity is asserted: a temperature>0
rollout samples different completions per layout by construction, so the anchor is "trains really,
with the online fingerprint", not a shared loss value.
"""
import os

import pytest

from tests.v5.feature.rl.conftest import rl_configs, run_rl
from tests.v5.feature.rl.test_backends_e2e import _megatron_train_over, _varied_content_reward


def _run_mp(tiny_qwen2_5, rl_data, tmp_path, name, *, nproc, dist_over, rl_type='grpo',
            rlhf_over=None, reward_over=None):
    """One model-parallel online run: bf16+auto, colocate sampler, content-keyed reward, 2 steps.

    generation_batch_size is pinned to the 4-prompt dataset for the same reason as the backend
    suite's online test: the derived default makes the stream batch larger than the dataset can
    fill, and the driver would drop every row and train 0 steps.
    """
    rlhf = {'num_generations': 2, 'beta': 0}
    rlhf.update(rlhf_over or {})
    configs = rl_configs(
        rl_type=rl_type,
        model=tiny_qwen2_5,
        model_type='qwen2',
        template='qwen2_5',
        dataset=rl_data.prompt_only(n=4),
        out_dir=str(tmp_path / f'out_{name}'),
        backend='megatron',
        nproc=nproc,
        max_steps=2,
        model_over={'torch_dtype': 'bfloat16', 'attn_impl': 'auto'},
        train_over=_megatron_train_over(),
        dist_over=dist_over,
        rlhf_over=rlhf,
        reward_over=reward_over or {'orm': [_varied_content_reward]},
        generation_over={'temperature': 1.0, 'top_p': 1.0, 'max_new_tokens': 16},
        rollout_over={'sampler_mode': 'colocate', 'generation_batch_size': 4},
    )
    return configs, run_rl(configs)


@pytest.mark.slow
@pytest.mark.accel(8)
@pytest.mark.timeout(2400)
def test_grpo_megatron_tp2cp2_sp_trains(tiny_qwen2_5, rl_data, tmp_path, assert_rl_trained):
    """REPRO-2 regression: tp2 x cp2 x sp on 8 ranks (dp=2) must dispatch to ALL ranks and train.

    The reproduced deadlock: the 8-rank mesh's forward_backward reached only 4 ranks, so the other
    4 never entered the NCCL collective and the run hung forever. The exact topology (tp2 cp2 sp,
    gpg loss + score_centering over the sampler's top-k heads) is pinned here; the timeout mark
    turns a re-broken fan-out into a bounded failure. score_centering additionally exercises the
    TP vocab-shard gather the G53/G54 harness runs targeted.
    """
    configs, history = _run_mp(
        tiny_qwen2_5, rl_data, tmp_path, 'grpo_tp2cp2_sp', nproc=8,
        dist_over={'tensor_model_parallel_size': 2, 'context_parallel_size': 2, 'sequence_parallel': True},
        rlhf_over={'loss_type': ['gpg'], 'score_centering': True, 'score_centering_top_k': 8,
                   'advantage_estimator': 'grpo'},
    )
    assert_rl_trained(history, configs, 'grpo[megatron-tp2cp2-sp]', max_loss=20.0,
                      require_keys=('train/approx_kl', 'train/clip_ratio'))


@pytest.mark.slow
@pytest.mark.accel(2)
@pytest.mark.timeout(1800)
def test_grpo_megatron_cp2_trains(tiny_qwen2_5, rl_data, tmp_path, assert_rl_trained):
    """REPRO-3 regression: cp=2 (dp=1) must route the RL batch through the packed CP path and train.

    CP forces packed/cu_seqlens batches (_cp_needs_packing) whose token columns are padded to
    2*cp after collation (pad_cp_batch); the RL loop building an unpacked batch, or skipping the
    pad, breaks the CP restore. Reverse-verify: force the unpacked path under cp>1 and this run
    dies on the sequence-length alignment, not on a finite-loss assertion.
    """
    configs, history = _run_mp(
        tiny_qwen2_5, rl_data, tmp_path, 'grpo_cp2', nproc=2,
        dist_over={'context_parallel_size': 2},
    )
    assert_rl_trained(history, configs, 'grpo[megatron-cp2]', max_loss=20.0,
                      require_keys=('train/approx_kl', 'train/clip_ratio'))


@pytest.mark.slow
@pytest.mark.accel(2)
@pytest.mark.timeout(1800)
def test_grpo_megatron_tp2_sp_trains(tiny_qwen2_5, rl_data, tmp_path, assert_rl_trained):
    """tp=2 + Megatron sequence parallelism (dp=1): the sharded-vocab logps gather must train.

    The policy logps are gathered across the TP vocab shard under SP; a missing/misordered gather
    either corrupts the gradient silently or hangs the TP group. The content-keyed reward keeps the
    advantage non-zero so lora_B movement proves the gathered logps really back-propagated.
    """
    configs, history = _run_mp(
        tiny_qwen2_5, rl_data, tmp_path, 'grpo_tp2_sp', nproc=2,
        dist_over={'tensor_model_parallel_size': 2, 'sequence_parallel': True},
    )
    assert_rl_trained(history, configs, 'grpo[megatron-tp2-sp]', max_loss=20.0,
                      require_keys=('train/approx_kl', 'train/clip_ratio'))


@pytest.mark.slow
@pytest.mark.accel(2)
@pytest.mark.timeout(1800)
def test_grpo_megatron_pp2_trains(tiny_qwen2_5, rl_data, tmp_path, assert_rl_trained):
    """pp=2 (dp=1): the pipeline schedule trains and the weight sync exports across PP stages.

    The colocate sampler must receive the trained weights gathered from BOTH pipeline stages each
    step; an export that reads only the last stage's shards leaves the sampler on stale weights
    (the run still trains, but the rollout fingerprint drifts). The universal post-conditions plus
    the GRPO fingerprint pin the schedule + export chain end to end.
    """
    configs, history = _run_mp(
        tiny_qwen2_5, rl_data, tmp_path, 'grpo_pp2', nproc=2,
        dist_over={'pipeline_model_parallel_size': 2},
    )
    assert_rl_trained(history, configs, 'grpo[megatron-pp2]', max_loss=20.0,
                      require_keys=('train/approx_kl', 'train/clip_ratio'))


@pytest.mark.slow
@pytest.mark.accel(3)
@pytest.mark.timeout(1800)
def test_ppo_megatron_critic_own_group_trains(tiny_qwen2_5, rl_data, tmp_path, assert_rl_trained):
    """PPO x megatron: the critic's OWN DeviceGroup (1 rank) beside a dp=2 policy must build and train.

    Regression for the critic placement defect: build_critic passed the POLICY's DistributedConfig
    (nproc=2) into the megatron builder, so the world-1 critic actor received a dp=2 mesh and
    MegatronOptimizerGroup.__post_init__ raised "the new group's world size should be less or equal
    to the world size set by init_process_group" -- the run died before the first rollout. The
    critic now rewrites its placement to its own group (critic_parallel_spec, None = single rank),
    mirroring build_ref_model's auxiliary rewrite while keeping the run's training knobs.

    Post-conditions: PPO's value_loss + train/total_reward in the history (the critic's own
    objective ran), and the atomic policy+value checkpoint (value_model beside the policy adapter).
    Reverse-verify: restore the policy-config pass-through and this test dies in critic construction.
    """
    configs, history = _run_mp(
        tiny_qwen2_5, rl_data, tmp_path, 'ppo_critic_group', nproc=2,
        dist_over={}, rl_type='ppo',
    )
    assert_rl_trained(history, configs, 'ppo[megatron-critic-group]', max_loss=50.0,
                      require_keys=('train/total_reward', 'value_loss'))
    value_dir = os.path.join(configs['checkpoint_config'].output_dir, 'checkpoint-final', 'value_model')
    assert os.path.isdir(value_dir), f'ppo: no value_model subdir under checkpoint-final ({value_dir})'
    assert any(f.endswith('.safetensors') for f in os.listdir(value_dir)), \
        f'ppo: value_model checkpoint has no weights: {sorted(os.listdir(value_dir))}'