# Copyright (c) ModelScope Contributors. All rights reserved.
"""S2b -- every validation refusal in config/validate.py (ut_plan S2-27..S2-56).

One behaviour per test, each refusing exactly the combination its docstring names, with the
message matched so a rewrite cannot lose the guidance. The three moved files close their slices:
test_hf_sp_config.py (S2-44), test_quantization.py (S2-48 half), test_tracking.py (S2-60);
_check_mtp's 16 cases arrive with the megatron suite (S2-49 / S13). Test ids in docstrings.
"""
from __future__ import annotations

import copy

import pytest

from swift.dev.config import (
    CheckpointConfig,
    DatasetConfig,
    DistributedConfig,
    LoggingConfig,
    ModelConfig,
    RewardConfig,
    RLConfig,
    RolloutConfig,
    TemplateConfig,
    TrainConfig,
    TunerConfig,
)
from swift.dev.config.validate import (
    _check_async_mode,
    _check_auxiliary_adapters,
    _check_checkpoint_runtime,
    _check_channel_companions,
    _check_chord,
    _check_deepspeed_autotp,
    _check_distillation,
    _check_dpo_loss,
    _check_dynamic_sampling,
    _check_eval_generation,
    _check_eval_iters,
    _check_galore,
    _check_grpo_cached_dataset,
    _check_grpo_controls,
    _check_grpo_truncation_strategy,
    _check_group_by_length,
    _check_lazy_tokenize,
    _check_logging,
    _check_megatron_attn_backend,
    _check_megatron_fsdp,
    _check_megatron_recompute,
    _check_muon,
    _check_param_groups,
    _check_pipeline_decoder_layers,
    _check_preference_reference,
    _check_prm,
    _check_quantization,
    _check_reference_sync,
    _check_remote_rl,
    _check_rl_advanced,
    _check_rl_padding_free,
    _check_rl_padding_side,
    _check_rl_param_dtype,
    _check_rl_ref_model,
    _check_router_replay,
    _check_sampling_replay,
    _check_save_total_limit,
    _check_selective_recompute,
    _check_sequence_parallel_tp,
    _check_streaming_publication,
    _check_tp_comm_overlap,
    _check_unsloth_strategy,
    _check_unsloth_eval,
    _sync_only_feature,
    _streams_under_none,
    validate_infer_config,
    validate_multi_turn_config,
    validate_rollout_config,
)


def _explicit(config, *names):
    config._explicit_fields = set(getattr(config, '_explicit_fields', set())) | set(names)
    return config


# --- RL advanced knobs (S2-27..S2-37) ----------------------------------------------------


def test_rlhf_advanced_grpo_only_gates():
    """S2-27: chord/advantage_reweight/sdar/dynamic_sample/sync_ref_model are implemented only by
    the shared policy recipes (grpo/ppo/real since 7ba131edd); other families are refused naming
    the knob."""
    with pytest.raises(ValueError, match=r"\['chord_sft_dataset'\].*shared policy recipes"):
        _check_rl_advanced(TrainConfig(), RLConfig(rl_type='dpo', chord_sft_dataset='d'))
    with pytest.raises(ValueError, match=r"\['advantage_reweight'\].*shared policy recipes"):
        _check_rl_advanced(TrainConfig(), RLConfig(rl_type='dpo', advantage_reweight='rlsd'))
    with pytest.raises(ValueError, match=r"\['sdar_loss_coef'\].*shared policy recipes"):
        _check_rl_advanced(TrainConfig(), RLConfig(rl_type='kto', sdar_loss_coef=0.1))
    with pytest.raises(ValueError, match=r"\['dynamic_sample'\].*shared policy recipes"):
        _check_rl_advanced(TrainConfig(), RLConfig(rl_type='dpo', dynamic_sample=True))
    with pytest.raises(ValueError, match=r"\['sync_ref_model'\].*shared policy recipes"):
        _check_rl_advanced(TrainConfig(), RLConfig(rl_type='dpo', sync_ref_model=True))
    # a GRPO run with none of the knobs passes the gate (the later reward-channel guard needs a
    # channel; the deeper checks run on their own below)
    _check_rl_advanced(TrainConfig(), RLConfig(rl_type='grpo', num_generations=4),
                         RewardConfig(orm=['accuracy']))


def test_dpo_loss_validation():
    """S2-28: DPO's f_divergence must be one of the declared types; loss_weights must give one
    weight per loss_type; non-dpo runs carry the knobs through untouched."""
    from swift.dev.config.validate import _DPO_F_DIVERGENCE_TYPES
    good = _DPO_F_DIVERGENCE_TYPES[0] if isinstance(_DPO_F_DIVERGENCE_TYPES, (list, tuple)) \
        else sorted(_DPO_F_DIVERGENCE_TYPES)[0]
    _check_dpo_loss(RLConfig(rl_type='dpo', f_divergence_type=good))  # a declared type passes

    cfg = RLConfig(rl_type='dpo', f_divergence_type='not_a_divergence')
    with pytest.raises(ValueError, match='f_divergence_type'):
        _check_dpo_loss(cfg)

    cfg = RLConfig(rl_type='dpo', loss_type=['sigmoid', 'hinge'], loss_weights=[1.0])
    with pytest.raises(ValueError, match='one weight per'):
        _check_dpo_loss(cfg)

    cfg = RLConfig(rl_type='dpo', loss_type=['sigmoid', 'hinge'], loss_weights=[0.5, 0.5])
    _check_dpo_loss(cfg)

    cfg = RLConfig(rl_type='grpo', f_divergence_type='bogus')  # dpo-only knob on another run: skipped
    _check_dpo_loss(cfg)


def test_kto_reference_free_refused():
    """S2-29: KTO's reward AND z_KL are both log-ratios vs the reference, so reference-free KTO
    cannot be honoured; every other reference-free algorithm passes."""
    with pytest.raises(ValueError, match='KTO cannot be reference-free'):
        _check_preference_reference(RLConfig(rl_type='kto', reference_free=True))
    _check_preference_reference(RLConfig(rl_type='dpo', reference_free=True))


@pytest.mark.parametrize('kwargs, message', [
    (dict(rl_type='dpo', log_completions=True), 'GRPO-only'),
    (dict(rl_type='dpo', num_iterations=2), 'GRPO-only'),
    (dict(rl_type='dpo', loss_type=['fipo']), 'GRPO-only'),  # a GRPO variant on a non-GRPO run
    (dict(rl_type='grpo', num_generations=1), 'num_generations >= 2'),
    (dict(rl_type='grpo', num_iterations=0), 'must be > 0'),
    (dict(rl_type='grpo', top_entropy_quantile=1.5), r'\(0, 1\]'),
    (dict(rl_type='grpo', loss_type=['bogus']), 'Unsupported GRPO loss_type'),
    (dict(rl_type='grpo', loss_type=['grpo', 'dapo']), 'exactly one loss_type'),
    (dict(rl_type='grpo', loss_type=['dro'], dro_beta=0.0), 'dro_beta > 0'),
    (dict(rl_type='grpo', loss_type=['clip_cov'], clip_cov_lb=1.0, clip_cov_ub=0.5), 'clip_cov_lb < clip_cov_ub'),
])
def test_grpo_controls_matrix(kwargs, message):
    """S2-30: the GRPO control/loss-type/knobs matrix -- GRPO-only knobs on other runs, the
    group-relative baseline bound, positive-control bounds, and the per-variant knob pairs."""
    kwargs.setdefault('num_generations', 4)
    with pytest.raises(ValueError, match=message):
        _check_grpo_controls(RLConfig(**kwargs))


def test_grpo_loss_type_gspo_is_sequence_level():
    """S2-30 (GSPO): gspo IS sequence-level IS; an explicit token-level request is refused while
    the promoted default passes."""
    cfg = _explicit(RLConfig(rl_type='grpo', num_generations=4, loss_type=['gspo'],
                             importance_sampling_level='token'), 'importance_sampling_level')
    with pytest.raises(ValueError, match='contradicts'):
        _check_grpo_controls(cfg)
    cfg = RLConfig(rl_type='grpo', num_generations=4, loss_type=['gspo'],
                   importance_sampling_level='sequence')
    _check_grpo_controls(cfg)


def test_grpo_cached_dataset_and_truncation_refusals():
    """S2-31: GRPO rolls out from raw messages (cached_dataset would be ignored) and truncates
    prompts from the left only ('right' cuts what the completion conditions on)."""
    with pytest.raises(ValueError, match='cached_dataset is not supported for grpo'):
        _check_grpo_cached_dataset(DatasetConfig(cached_dataset=['c']), RLConfig(rl_type='grpo'))
    _check_grpo_cached_dataset(DatasetConfig(cached_dataset=['c']), RLConfig(rl_type='dpo'))
    for rl_type in ('ppo', 'gkd', 'rft'):
        with pytest.raises(ValueError, match=f'cached_dataset is not supported for {rl_type}'):
            _check_grpo_cached_dataset(DatasetConfig(cached_dataset=['c']), RLConfig(rl_type=rl_type))

    with pytest.raises(ValueError, match="truncation_strategy 'left' or 'delete'"):
        _check_grpo_truncation_strategy(TemplateConfig(truncation_strategy='right'), RLConfig(rl_type='grpo'))
    with pytest.raises(ValueError, match="truncation_strategy 'left' or 'delete'"):
        _check_grpo_truncation_strategy(TemplateConfig(truncation_strategy='split'), RLConfig(rl_type='grpo'))
    _check_grpo_truncation_strategy(TemplateConfig(truncation_strategy='left'), RLConfig(rl_type='grpo'))
    _check_grpo_truncation_strategy(TemplateConfig(truncation_strategy='right'), RLConfig(rl_type='dpo'))


def test_dynamic_sampling_requires_orm_and_variance():
    """S2-32: dynamic_sample filters by reward variance, so it needs the orm channel and >= 2
    generations per prompt, and the resample budget must be positive."""
    with pytest.raises(ValueError, match='orm channel'):
        _check_dynamic_sampling(RLConfig(rl_type='grpo', dynamic_sample=True, num_generations=4))
    with pytest.raises(ValueError, match='orm channel'):
        _check_dynamic_sampling(RLConfig(rl_type='grpo', dynamic_sample=True, num_generations=4), RewardConfig())
    with pytest.raises(ValueError, match='num_generations >= 2'):
        _check_dynamic_sampling(RLConfig(rl_type='grpo', dynamic_sample=True, num_generations=1),
                                RewardConfig(orm=['accuracy']))
    with pytest.raises(ValueError, match='max_resample_times'):
        _check_dynamic_sampling(RLConfig(rl_type='grpo', dynamic_sample=True, num_generations=4,
                                         max_resample_times=0), RewardConfig(orm=['accuracy']))
    _check_dynamic_sampling(RLConfig(rl_type='grpo', dynamic_sample=True, num_generations=4),
                            RewardConfig(orm=['accuracy']))


def test_reference_sync_bounds_and_parallel_spec():
    """S2-33: EMA sync needs beta>0, steps>=1, mixup in (0,1], and an explicit reference spec
    matching the policy's sharding. 245dd5dd4 dropped the unused train_config parameter."""
    with pytest.raises(ValueError, match='beta > 0'):
        _check_reference_sync(RLConfig(rl_type='grpo', sync_ref_model=True, beta=0.0))
    with pytest.raises(ValueError, match='ref_model_sync_steps'):
        _check_reference_sync(RLConfig(rl_type='grpo', sync_ref_model=True, beta=0.04,
                                        ref_model_sync_steps=0))
    with pytest.raises(ValueError, match='ref_model_mixup_alpha'):
        _check_reference_sync(RLConfig(rl_type='grpo', sync_ref_model=True, beta=0.04,
                                        ref_model_mixup_alpha=0.0))
    distributed = DistributedConfig(backend='megatron', parallel_spec={'tp': 2})
    with pytest.raises(ValueError, match='parallel_spec'):
        _check_reference_sync(RLConfig(rl_type='grpo', sync_ref_model=True, beta=0.04,
                                       reference_parallel_spec={'tp': 4}), distributed)
    _check_reference_sync(RLConfig(rl_type='grpo', sync_ref_model=True, beta=0.04,
                                   reference_parallel_spec={'tp': 2}), distributed)


def test_chord_router_replay_and_sampling_replay():
    """S2-34: CHORD's schedule fields must all be explicit and ordered; router/sampling replay
    need the shared policy forward path (grpo/ppo/real since 7ba131edd); sampling replay forbids a
    loss-side KL and multi-turn."""
    with pytest.raises(ValueError, match='explicit CHORD schedule fields'):
        _check_chord(RLConfig(rl_type='grpo', chord_sft_dataset='d'))
    with pytest.raises(ValueError, match='chord_mu_valley'):
        _check_chord(RLConfig(rl_type='grpo', chord_sft_dataset='d', chord_sft_per_device_train_batch_size=2,
                              chord_mu_warmup_steps=1, chord_mu_decay_steps=1, chord_mu_peak=0.5,
                              chord_mu_valley=0.9))
    _check_chord(RLConfig(rl_type='grpo', chord_sft_dataset='d', chord_sft_per_device_train_batch_size=2,
                          chord_mu_warmup_steps=1, chord_mu_decay_steps=1, chord_mu_peak=0.8,
                          chord_mu_valley=0.2))

    with pytest.raises(ValueError, match='router_replay_mode'):
        _check_router_replay(RLConfig(rl_type='dpo', router_replay_mode='record'))
    _check_router_replay(RLConfig(rl_type='grpo', router_replay_mode='disabled'))
    with pytest.raises(ValueError, match='CHORD'):
        _check_router_replay(RLConfig(rl_type='grpo', router_replay_mode='R2', chord_sft_dataset=['d']))

    with pytest.raises(ValueError, match='enable_sampling_replay requires the shared policy forward path'):
        _check_sampling_replay(RLConfig(rl_type='dpo', enable_sampling_replay=True))
    with pytest.raises(ValueError, match='beta must be 0'):
        _check_sampling_replay(RLConfig(rl_type='grpo', enable_sampling_replay=True, beta=0.04,
                                        kl_in_reward=False, calculate_KL=True))
    with pytest.raises(ValueError, match='multi-turn'):
        _check_sampling_replay(RLConfig(rl_type='grpo', enable_sampling_replay=True, beta=0.0),
                               RolloutConfig(max_turns=4))
    _check_sampling_replay(RLConfig(rl_type='grpo', enable_sampling_replay=True, beta=0.0))


def test_prm_channel_and_scorer_knobs():
    """S2-35: PRM scorer knobs without a --prm channel do nothing (refused); prm_orm_mix is the
    convex-combination ratio in [0,1]; PRM cannot stack with RLSD/SDAR (both per-token). The same
    guards apply to PPO (its GAE fuses the process reward into the token rewards); other rl_types
    early-return (PRM is a grpo/ppo channel)."""
    # prm_orm_mix is the only knob _check_prm treats as shaping the process reward, and it is
    # refused even at its default value once the CLI set it explicitly: with no --prm channel there
    # is nothing for the ratio to blend, so the knob would be silently dead.
    reward = _explicit(RewardConfig(), 'prm_orm_mix')
    with pytest.raises(ValueError, match='no --prm channel is set'):
        _check_prm(RLConfig(rl_type='grpo'), reward)

    reward = RewardConfig(prm=['Qwen/PRM-7B'], prm_orm_mix=1.5)
    with pytest.raises(ValueError, match='prm_orm_mix'):
        _check_prm(RLConfig(rl_type='grpo'), reward)

    # prm-only with a blended mix folds NaN into every advantage: refuse it, and only the
    # pure-process mix=1 stays valid without an --orm channel.
    with pytest.raises(ValueError, match='blends an --orm half'):
        _check_prm(RLConfig(rl_type='grpo'), RewardConfig(prm=['Qwen/PRM-7B'], prm_orm_mix=0.5))
    _check_prm(RLConfig(rl_type='grpo'), RewardConfig(prm=['Qwen/PRM-7B'], prm_orm_mix=1.0))

    reward = RewardConfig(prm=['Qwen/PRM-7B'], orm=['accuracy'])
    with pytest.raises(ValueError, match='RLSD/SDAR'):
        _check_prm(RLConfig(rl_type='grpo', advantage_reweight='rlsd'), reward)
    reward = RewardConfig(prm=['Qwen/PRM-7B'], orm=['accuracy'])
    with pytest.raises(ValueError, match='RLSD/SDAR'):
        _check_prm(RLConfig(rl_type='grpo', sdar_loss_coef=0.1), reward)

    _check_prm(RLConfig(rl_type='grpo'), RewardConfig(prm=['Qwen/PRM-7B'], orm=['accuracy'], prm_orm_mix=0.5))

    # PPO shares the PRM channel: the same mix/orm guards apply, and the GAE token-reward fusion
    # reads prm_orm_mix/prm_weights (Phase2 §2). mix=0.5 blend + mix=1 pure both valid with the
    # matching channel; a non-grpo/ppo rl_type early-returns even with PRM knobs set.
    _check_prm(RLConfig(rl_type='ppo'), RewardConfig(prm=['Qwen/PRM-7B'], orm=['accuracy'], prm_orm_mix=0.5))
    _check_prm(RLConfig(rl_type='ppo'), RewardConfig(prm=['Qwen/PRM-7B'], prm_orm_mix=1.0))
    with pytest.raises(ValueError, match='blends an --orm half'):
        _check_prm(RLConfig(rl_type='ppo'), RewardConfig(prm=['Qwen/PRM-7B'], prm_orm_mix=0.5))
    with pytest.raises(ValueError, match='no --prm channel is set'):
        _check_prm(RLConfig(rl_type='ppo'), _explicit(RewardConfig(), 'prm_orm_mix'))
    _check_prm(RLConfig(rl_type='dpo'), _explicit(RewardConfig(), 'prm_orm_mix'))  # early-return, no PRM


def test_distillation_family_and_self_distill():
    """S2-36: lmbda in [0,1]; offload/deepspeed need a distinct teacher; opsd/mopd refuse a beta
    (no KL term); GKD's JSD knobs are positive; RLSD/SDAR refuse each other and liger; RLSD
    needs the orm channel."""
    with pytest.raises(ValueError, match='lmbda'):
        _check_distillation(RLConfig(rl_type='gkd', lmbda=1.5))
    with pytest.raises(ValueError, match='distinct local teacher_model'):
        _check_distillation(RLConfig(rl_type='gkd', offload_teacher_model=True))
    with pytest.raises(ValueError, match='beta'):
        _check_distillation(RLConfig(rl_type='opsd', beta=0.1))
    with pytest.raises(ValueError, match='sft_alpha'):
        _check_distillation(RLConfig(rl_type='gkd', sft_alpha=-1))
    _check_distillation(RLConfig(rl_type='gkd', lmbda=1.0, sft_alpha=0.1, distill_temperature=1.0))

    # MOPD's teacher contradictions fire at validate time (not after the actors are built):
    # a single teacher equal to the policy is the self-distillation derivation MOPD rejects, and an
    # explicitly different teacher family is the unsupported heterogeneous forward (F-31/F-32).
    policy = ModelConfig(model='student', model_type='qwen2_5_vl')
    with pytest.raises(ValueError, match='does not apply here'):
        _check_distillation(RLConfig(rl_type='mopd', teacher_model=['student']), policy)
    with pytest.raises(ValueError, match='does not apply here'):
        _check_distillation(RLConfig(rl_type='mopd', _teacher_use_disable_adapter=True), policy)
    with pytest.raises(ValueError, match='heterogeneous teachers'):
        _check_distillation(RLConfig(rl_type='mopd', teacher_model=['t'], teacher_model_type='qwen3'), policy)
    # K distinct same-family teachers stay valid (teacher_model_type unset inherits the policy family).
    _check_distillation(RLConfig(rl_type='mopd', teacher_model=['a', 'b'], lmbda=1.0), policy)

    from swift.dev.config.validate import _check_rlsd, _check_sdar, _check_self_distillation
    with pytest.raises(ValueError, match='orm channel'):
        _check_rlsd(RLConfig(rl_type='grpo', advantage_reweight='rlsd'))
    with pytest.raises(ValueError, match='cannot be enabled together'):
        _check_sdar(RLConfig(rl_type='grpo', sdar_loss_coef=0.1, advantage_reweight='rlsd'))
    with pytest.raises(ValueError, match='liger'):
        _check_self_distillation(RLConfig(rl_type='grpo', advantage_reweight='rlsd'),
                                 TrainConfig(use_liger_kernel=True), RewardConfig(orm=['accuracy']))


def test_fsdp_dead_combinations_are_refused():
    """S2-4x: --fsdp_config without --fsdp selects no strategy so the config is silently dead, and
    --fsdp under --deepspeed loses the builder's if/elif resolution race; both are refused here."""
    from swift.dev.config.validate import _check_fsdp_config

    with pytest.raises(ValueError, match='only consumed together with --fsdp'):
        _check_fsdp_config(DistributedConfig(fsdp_config={'reshard_after_forward': False}))
    with pytest.raises(ValueError, match='not compatible with --deepspeed'):
        _check_fsdp_config(DistributedConfig(fsdp='fsdp2', deepspeed='zero2'))
    # The live combinations pass: fsdp alone, and both off.
    _check_fsdp_config(DistributedConfig(fsdp='fsdp2', fsdp_config={'reshard_after_forward': False}))
    _check_fsdp_config(DistributedConfig())


def test_auxiliary_adapters_and_channel_companions():
    """S2-37: ref/teacher adapters take exactly one; teacher_adapters need a teacher; each reward
    channel's companion lists give one entry per MODEL item (rules do not count)."""
    with pytest.raises(ValueError, match='ref_adapters currently supports one'):
        _check_auxiliary_adapters(RLConfig(rl_type='dpo', ref_adapters=['a', 'b']))
    with pytest.raises(ValueError, match='teacher_adapters currently supports one'):
        _check_auxiliary_adapters(RLConfig(rl_type='gkd', teacher_adapters=['a', 'b']))
    with pytest.raises(ValueError, match='teacher_adapters requires'):
        _check_auxiliary_adapters(RLConfig(rl_type='gkd', teacher_adapters=['a']))

    # two model ids in orm, one adapter: misaligned
    reward = RewardConfig(orm=['Qwen/RM-1', 'Qwen/RM-2'], orm_adapters=['only-one'])
    with pytest.raises(ValueError, match='one entry per model id'):
        _check_channel_companions(reward, 'orm')
    # a rule plus a model: companions align with the MODEL subsequence only
    reward = RewardConfig(orm=['accuracy', 'Qwen/RM-1'], orm_adapters=['a'])
    _check_channel_companions(reward, 'orm')
    # companions with no model at all
    reward = RewardConfig(orm=['accuracy'], orm_adapters=['a'])
    with pytest.raises(ValueError, match='requires a model id'):
        _check_channel_companions(reward, 'orm')


# --- rollout / streaming (S2-38..S2-41) ---------------------------------------------------


def test_multi_turn_and_rollout_basics():
    """S2-38: bounds live in validate_multi_turn_config (pinned in the infer suite); here the
    policy-recipe multi-turn gate and the sandbox guard run through validate_rollout_config. PPO
    shares the MultiTurnRollout mechanism (continuous GAE + turn_spans/loss_scale mask), so it is
    accepted alongside GRPO, and REAL joined the policy family in 7ba131edd; the other scalar
    algorithms are still refused."""
    with pytest.raises(ValueError, match=r"supported by the policy recipes \['grpo', 'ppo', 'real'\]"):
        validate_rollout_config(RolloutConfig(max_turns=4), RLConfig(rl_type='dpo'))
    validate_rollout_config(RolloutConfig(max_turns=4, sampler_mode='colocate'), RLConfig(rl_type='grpo'))
    validate_rollout_config(RolloutConfig(max_turns=4, sampler_mode='colocate'), RLConfig(rl_type='ppo'))
    validate_rollout_config(RolloutConfig(max_turns=4, sampler_mode='colocate'), RLConfig(rl_type='real'))
    validate_rollout_config(RolloutConfig(max_turns=4))  # sampling (TUI): exempt
    with pytest.raises(ValueError, match='sandbox_num_envs'):
        validate_rollout_config(RolloutConfig(sandbox_num_envs=0))


def test_resource_mode_and_async_gates(monkeypatch):
    """S2-39: manual/estimate/adaptive; manual refuses inert resource knobs; estimate/adaptive
    are online-only; async is online-only, needs disaggregated, refuses remax/dynamic-sample and
    the off-policy distillation mix; fully_async is grpo/ppo only."""
    monkeypatch.delenv('WORLD_SIZE', raising=False)
    # manual + an explicitly set resource knob: inert, refused
    rollout = _explicit(RolloutConfig(resource_mode='manual'), 'resource_total_gpus')
    rollout.resource_total_gpus = 2
    with pytest.raises(ValueError, match='does not read'):
        validate_rollout_config(rollout, RLConfig(rl_type='grpo'))

    # a non-online recipe with estimate: refused (7ba131edd: the streaming online family now
    # includes real)
    rollout = RolloutConfig(resource_mode='estimate')
    with pytest.raises(ValueError, match='implemented only by the streaming online recipes'):
        validate_rollout_config(rollout, RLConfig(rl_type='dpo'))

    # async with a non-online type / colocate / remax / dynamic-sample
    with pytest.raises(ValueError, match='online loops'):
        _check_async_mode(RolloutConfig(async_mode='one_step_off'), RLConfig(rl_type='dpo'))
    grpo = RLConfig(rl_type='grpo', rollout_importance_sampling_mode='token_truncate')
    with pytest.raises(ValueError, match='disaggregated'):
        _check_async_mode(RolloutConfig(async_mode='one_step_off', sampler_mode='colocate'), grpo)
    with pytest.raises(ValueError, match='dynamic_sample'):
        _check_async_mode(RolloutConfig(async_mode='one_step_off', sampler_mode='disaggregated'),
                          RLConfig(rl_type='grpo', rollout_importance_sampling_mode='token_truncate',
                                   dynamic_sample=True))
    with pytest.raises(ValueError, match='remax'):
        _check_async_mode(RolloutConfig(async_mode='one_step_off', sampler_mode='disaggregated'),
                          RLConfig(rl_type='grpo', rollout_importance_sampling_mode='token_truncate',
                                   advantage_estimator='remax'))
    # grpo async without an IS correction
    with pytest.raises(ValueError, match='off-policy'):
        _check_async_mode(RolloutConfig(async_mode='one_step_off', sampler_mode='disaggregated'),
                          RLConfig(rl_type='grpo'))
    # fully_async for distillation: single-step only
    with pytest.raises(ValueError, match='GRPO and PPO'):
        _check_async_mode(RolloutConfig(async_mode='fully_async', sampler_mode='disaggregated'),
                          RLConfig(rl_type='gkd', lmbda=1.0, rollout_importance_sampling_mode='token_truncate'))

    # the streaming-driver helpers the gates lean on
    assert _streams_under_none(RLConfig(rl_type='grpo')) is True
    assert _streams_under_none(RLConfig(rl_type='dpo')) is False
    assert _sync_only_feature(None) is True
    assert _sync_only_feature(RLConfig(rl_type='gkd', lmbda=0.5)) is True
    assert _sync_only_feature(RLConfig(rl_type='gkd', lmbda=1.0)) is False


# Each case carries exactly ONE publication-guard violation and names the guard that must fire, so
# neutering any single guard reddens exactly one case rather than stopping the whole test at the
# first assertion. one_step_off / fully_async train on a stale batch, so they have their own upstream
# requirement -- off-policy correction -- which the rl_config in the tuple satisfies; without it that
# gate would fire first and the case would pass for the wrong reason.
_OFF_POLICY_GRPO = RLConfig(rl_type='grpo', rollout_importance_sampling_mode='token_truncate')
_ON_POLICY_GRPO = RLConfig(rl_type='grpo')


def _disaggregated(**overrides):
    return RolloutConfig(async_mode='one_step_off', sampler_mode='disaggregated', **overrides)


def _pinned_staleness_violation():
    rollout = _explicit(_disaggregated(), 'max_staleness')
    rollout.max_staleness = 2
    return rollout


_STREAMING_VIOLATIONS = [
    ('sync_step_zero', _disaggregated(parameter_sync_step=0), _OFF_POLICY_GRPO, 'must be >= 1'),
    ('one_step_off_staleness', _pinned_staleness_violation(), _OFF_POLICY_GRPO,
     'cannot be set under --async_mode one_step_off'),
    ('fully_async_staleness',
     RolloutConfig(async_mode='fully_async', sampler_mode='disaggregated', max_staleness=0),
     _OFF_POLICY_GRPO, 'must be >= 1 under --async_mode fully_async'),
    ('colocate_sync_step',
     RolloutConfig(async_mode='none', sampler_mode='colocate', parameter_sync_step=2),
     _ON_POLICY_GRPO, 'colocate needs --parameter_sync_step 1'),
]


@pytest.mark.parametrize('rollout,rl_config,match', [case[1:] for case in _STREAMING_VIOLATIONS],
                         ids=[case[0] for case in _STREAMING_VIOLATIONS])
def test_streaming_publication_guard(rollout, rl_config, match):
    """S2-40: the publication guards, reached through the public entry.

    ``weight_sync_strategy`` and ``allow_partial_rollout`` are gone (78a1a1c55), and with them the
    adapter-snapshot and partial-rollout cases; ``_check_streaming_publication`` now takes
    ``(rollout_config, mode)`` and is reached from ``validate_rollout_config`` via
    ``_check_async_mode``.
    """
    with pytest.raises(ValueError, match=match):
        validate_rollout_config(rollout, rl_config)


def test_streaming_publication_valid_corners():
    """The valid corners: pinned staleness, a deeper fully_async buffer, colocate syncing every step."""
    validate_rollout_config(_disaggregated(), _OFF_POLICY_GRPO)
    validate_rollout_config(
        RolloutConfig(async_mode='fully_async', sampler_mode='disaggregated', max_staleness=4),
        _OFF_POLICY_GRPO)
    validate_rollout_config(RolloutConfig(async_mode='none', sampler_mode='colocate'),
                            _ON_POLICY_GRPO)

def test_offload_knobs_and_rollout_sampler(caplog):
    """S2-41: colocate honours offload_model on its own; disaggregated sleep_level warns as inert;
    a rollout engine without weight sync is refused."""
    import logging
    with caplog.at_level(logging.WARNING, logger='swift.dev'):
        rollout = _explicit(RolloutConfig(sampler_mode='colocate'), 'offload_model')
        rollout.offload_model = False
        validate_rollout_config(rollout)
        assert not any('atomic' in rec.message or 'ignoring' in rec.message.lower() for rec in caplog.records)

        caplog.clear()
        rollout = _explicit(RolloutConfig(sampler_mode='disaggregated'), 'sleep_level')
        validate_rollout_config(rollout)
        assert any('sleep_level' in rec.message for rec in caplog.records)

    with pytest.raises(ValueError, match='offload_model'):
        validate_rollout_config(
            RolloutConfig(resource_mode='adaptive', sampler_mode='disaggregated'),
            RLConfig(rl_type='grpo'))

    with pytest.raises(ValueError, match='cannot back an online-RL rollout'):
        validate_rollout_config(RolloutConfig(rollout_sampler='transformers'))


# --- backend / parallel (S2-42..S2-47) -----------------------------------------------------


def test_unsloth_strategy_refusals():
    """S2-42: unsloth rebuilds the graph for whole unsharded weights: deepspeed, fsdp, and
    Ulysses SP are all refused with the plain-backend alternative."""
    with pytest.raises(NotImplementedError, match='DeepSpeed'):
        _check_unsloth_strategy(DistributedConfig(backend='unsloth', deepspeed={'zero_optimization': {}}),
                                TemplateConfig())
    with pytest.raises(NotImplementedError, match='FSDP'):
        _check_unsloth_strategy(DistributedConfig(backend='unsloth', fsdp='full_shard'), TemplateConfig())
    with pytest.raises(NotImplementedError, match='sequence_parallel_size'):
        _check_unsloth_strategy(DistributedConfig(backend='unsloth'),
                                TemplateConfig(sequence_parallel_size=2))
    _check_unsloth_strategy(DistributedConfig(backend='unsloth'), TemplateConfig())


def test_unsloth_eval_refusals():
    """S2-63: backend=unsloth refuses in-training evaluation: an eval forward between training
    steps breaks the non-reentrant checkpoint recompute (CheckpointError, then DDP "Expected to
    have finished reduction" on every step); upstream unslothai/unsloth#14063 family."""
    with pytest.raises(NotImplementedError, match='in-training evaluation'):
        _check_unsloth_eval(TrainConfig(eval_strategy='steps'), DistributedConfig(backend='unsloth'))
    with pytest.raises(NotImplementedError, match='in-training evaluation'):
        _check_unsloth_eval(TrainConfig(eval_on_start=True), DistributedConfig(backend='unsloth'))
    _check_unsloth_eval(TrainConfig(eval_strategy='no', eval_on_start=False), DistributedConfig(backend='unsloth'))
    _check_unsloth_eval(TrainConfig(), DistributedConfig(backend='unsloth'))
    _check_unsloth_eval(TrainConfig(eval_strategy='steps', eval_on_start=True), DistributedConfig())


def test_deepspeed_autotp_refused():
    """S2-43: DeepSpeed AutoTP has no TP-aware sampler on the twinkle strategy; refused rather
    than half-wired."""
    with pytest.raises(NotImplementedError, match='AutoTP'):
        _check_deepspeed_autotp(DistributedConfig(deepspeed_autotp_size=2))
    _check_deepspeed_autotp(DistributedConfig())  # unset: no-op


def test_sequence_parallel_tp_needs_tp2():
    """S2-44 (megatron TP-SP half): sequence_parallel shards activations along the TP ranks, so
    TP=1 is refused (legacy silently turned it off)."""
    distributed = DistributedConfig(backend='megatron', sequence_parallel=True, tensor_model_parallel_size=1)
    with pytest.raises(ValueError, match='tensor_model_parallel_size > 1'):
        _check_sequence_parallel_tp(distributed, True)
    distributed.tensor_model_parallel_size = 2
    _check_sequence_parallel_tp(distributed, True)
    _check_sequence_parallel_tp(DistributedConfig(backend='hf', sequence_parallel=True), False)


def test_megatron_fsdp_config_gates():
    """S2-45: megatron fsdp needs the megatron backend and the distributed optimizer. The former
    context-parallel refusal was DELIBERATELY DELETED (user ruling: open up megatron config-time
    validation; megatron only asserts the pairing for hybrid CP) -- use_megatron_fsdp x CP2 is
    ACCEPTED at config time, and its loss/gradnorm truth is carried by the e2e items N1
    (use_megatron_fsdp x CP2 SFT+resume), N2 (R3 x CP2 GRPO) and N3 (R2 x CP2 GRPO), not by a
    restored refusal here."""
    with pytest.raises(ValueError, match='only applies to the megatron backend'):
        _check_megatron_fsdp(DistributedConfig(backend='hf', use_megatron_fsdp=True), False)
    with pytest.raises(ValueError, match='use_distributed_optimizer'):
        _check_megatron_fsdp(DistributedConfig(backend='megatron', use_megatron_fsdp=True,
                                               use_distributed_optimizer=False), True)
    # CP is no longer a config-time refusal: an ordinary CP run stays legal (see docstring).
    _check_megatron_fsdp(DistributedConfig(backend='megatron', use_megatron_fsdp=True,
                                           context_parallel_size=2), True)
    _check_megatron_fsdp(DistributedConfig(backend='megatron', use_megatron_fsdp=True), True)


def test_cp_partition_mode_contiguous_is_rejected_for_training():
    """S2-45b: only the checkpoint-repartition path honours contiguous CP; a training run would split
    load-balanced (zigzag) while claiming contiguous, so it fails instead of silently diverging."""
    from swift.dev.config.validate import _check_cp_partition_mode

    contiguous = DistributedConfig(backend='megatron', context_parallel_size=2, cp_partition_mode='contiguous')
    with pytest.raises(NotImplementedError, match='load-balanced'):
        _check_cp_partition_mode(contiguous, True)
    # cp=1 makes the mode inert, and the transformers backend never sees CP at all.
    _check_cp_partition_mode(DistributedConfig(backend='megatron', cp_partition_mode='contiguous'), True)
    _check_cp_partition_mode(contiguous, False)
    _check_cp_partition_mode(DistributedConfig(backend='megatron', context_parallel_size=2), True)


def test_megatron_recompute_and_attn_backend():
    """S2-46: on megatron recompute is driven by recompute_granularity alone -- flag-off with a
    granularity set is a contradiction; padding_free refuses the unfused kernel."""
    with pytest.raises(ValueError, match='contradicts'):
        _check_megatron_recompute(TrainConfig(gradient_checkpointing=False),
                                  DistributedConfig(backend='megatron', recompute_granularity='full'), True)
    _check_megatron_recompute(TrainConfig(gradient_checkpointing=True),
                              DistributedConfig(backend='megatron'), True)  # warn-only path

    pytest.importorskip('megatron.core')
    with pytest.raises(ValueError, match='unfused'):
        _check_megatron_attn_backend(ModelConfig(attn_impl='unfused'), TemplateConfig(padding_free=True), True)
    _check_megatron_attn_backend(ModelConfig(attn_impl='flash'), TemplateConfig(padding_free=True), True)
    _check_megatron_attn_backend(ModelConfig(attn_impl='unfused'), TemplateConfig(padding_free=False), True)


def test_pipeline_layout_and_tp_overlap_gates():
    """S2-47: decoder first/last layer overrides need pp>1; freeze_parameters_ratio refuses
    megatron PP; tp_comm_overlap needs sequence_parallel; selective recompute refuses a method."""
    distributed = DistributedConfig(backend='megatron', decoder_first_pipeline_num_layers=2)
    with pytest.raises(ValueError, match='pipeline_model_parallel_size > 1'):
        _check_pipeline_decoder_layers(distributed, True)
    distributed = DistributedConfig(backend='megatron', pipeline_model_parallel_size=2,
                                    decoder_first_pipeline_num_layers=2)
    _check_pipeline_decoder_layers(distributed, True)

    from swift.dev.config.validate import _check_freeze_ratio_pp
    with pytest.raises(ValueError, match='freeze_parameters_ratio'):
        _check_freeze_ratio_pp(TrainConfig(freeze_parameters_ratio=0.1),
                               DistributedConfig(backend='megatron', pipeline_model_parallel_size=2), True, None)

    with pytest.raises(ValueError, match='sequence_parallel'):
        _check_tp_comm_overlap(DistributedConfig(backend='megatron', tp_comm_overlap=True), True)

    with pytest.raises(ValueError, match='selective'):
        _check_selective_recompute(
            DistributedConfig(backend='megatron', recompute_granularity='selective', recompute_method='uniform'),
            True)


def test_fp4_fp8_quantization_matrix():
    """S2-48 (fp4/fp8 half): format-adjacent knobs need the format; the format is megatron-only;
    param_gather needs the distributed optimizer; fp4 and fp8 are mutually exclusive."""
    model = _explicit(ModelConfig(fp4_recipe='mxfp4'), 'fp4_recipe')
    with pytest.raises(ValueError, match='need ModelConfig.fp4_format'):
        _check_quantization(model, DistributedConfig(backend='megatron'), True)

    model = ModelConfig(fp4_param_gather=True)
    with pytest.raises(ValueError, match='fp4_param_gather'):
        _check_quantization(model, DistributedConfig(backend='megatron'), True)

    model = ModelConfig(fp4_format='mxfp4')
    with pytest.raises(ValueError, match='megatron backend'):
        _check_quantization(model, DistributedConfig(backend='hf'), False)

    model = ModelConfig(fp4_format='mxfp4', fp4_param_gather=True)
    with pytest.raises(ValueError, match='use_distributed_optimizer'):
        _check_quantization(model, DistributedConfig(backend='megatron', use_distributed_optimizer=False), True)

    model = ModelConfig(fp4_format='mxfp4', fp8_format='e4m3')
    with pytest.raises(ValueError, match='mutually exclusive'):
        _check_quantization(model, DistributedConfig(backend='megatron'), True)

    _check_quantization(ModelConfig(fp4_format='mxfp4'), DistributedConfig(backend='megatron'), True)


# --- data / optimizer / checkpoint (S2-50..S2-56) ------------------------------------------


def test_padding_free_needs_flash_attn():
    """S2-50: padding_free / packing on the transformers backend requires a flash kernel; None
    and sdpa are both refused."""
    from swift.dev.config.validate import _check_padding_free_attn
    for attn in (None, 'sdpa', 'eager'):
        with pytest.raises(ValueError, match='flash attention'):
            _check_padding_free_attn(ModelConfig(attn_impl=attn), TemplateConfig(padding_free=True),
                                     DatasetConfig(), False)
    _check_padding_free_attn(ModelConfig(attn_impl='flash_attn'), TemplateConfig(padding_free=True),
                             DatasetConfig(), False)
    _check_padding_free_attn(ModelConfig(attn_impl=None), TemplateConfig(padding_free=True),
                             DatasetConfig(), True)  # the megatron path has its own check


def test_data_knob_conflicts():
    """S2-51: group_by_length refuses padding_free/packing/streaming/lazy; lazy_tokenize refuses
    packing/streaming; data_sharding needs shuffle; streaming refuses a cached_dataset."""
    with pytest.raises(ValueError, match='padding_free'):
        _check_group_by_length(DatasetConfig(group_by_length=True), TemplateConfig(padding_free=True))
    with pytest.raises(ValueError, match='packing'):
        _check_group_by_length(DatasetConfig(group_by_length=True, packing=True), TemplateConfig())
    with pytest.raises(ValueError, match='map-style'):
        _check_group_by_length(DatasetConfig(group_by_length=True, streaming=True), TemplateConfig())
    with pytest.raises(ValueError, match='lazy_tokenize=False'):
        _check_group_by_length(DatasetConfig(group_by_length=True, lazy_tokenize=True), TemplateConfig())

    with pytest.raises(ValueError, match='packing and lazy_tokenize'):
        _check_lazy_tokenize(DatasetConfig(lazy_tokenize=True, packing=True))
    with pytest.raises(ValueError, match='streaming and lazy_tokenize'):
        _check_lazy_tokenize(DatasetConfig(lazy_tokenize=True, streaming=True))
    _check_lazy_tokenize(DatasetConfig(lazy_tokenize=None, packing=True))  # auto backs off to eager

    from swift.dev.config.validate import _check_data_sharding
    with pytest.raises(ValueError, match='train_dataloader_shuffle'):
        _check_data_sharding(DatasetConfig(data_sharding=True, train_dataloader_shuffle=False))

    from swift.dev.config.validate import _check_streaming
    with pytest.raises(ValueError, match='cached_dataset'):
        _check_streaming(DatasetConfig(streaming=True, cached_dataset=['c']))


def test_optimizer_knob_gates():
    """S2-52: GaLore refuses an adapter tuner and the unimplemented legacy knobs; LoRA+ needs a
    lora-family tuner; the megatron-only ``optimizer`` on transformers is refused with the
    pointer to ``optim``; stray muon/qk knobs without optim='muon' are refused."""
    with pytest.raises(ValueError, match='use_galore cannot be combined'):
        _check_galore(TrainConfig(use_galore=True), TunerConfig(tuner='lora'))
    train = _explicit(TrainConfig(use_galore=True), 'galore_with_embedding')
    train.galore_with_embedding = True
    with pytest.raises(NotImplementedError, match='GaLore extensions'):
        _check_galore(train, None)
    _check_galore(TrainConfig(use_galore=True, optim='adamw'), None)

    with pytest.raises(ValueError, match='lorap_lr_ratio'):
        _check_param_groups(TunerConfig(tuner='trainable_tokens', lorap_lr_ratio=0.1))
    _check_param_groups(TunerConfig(tuner='lora', lorap_lr_ratio=0.1))

    with pytest.raises(ValueError, match='Megatron optimizer'):
        _check_muon(TrainConfig(optimizer='muon'), DistributedConfig(backend='hf'), False)
    train = _explicit(TrainConfig(), 'muon_momentum')
    train.muon_momentum = 0.95
    with pytest.raises(ValueError, match='configure the muon optimizer'):
        _check_muon(train, DistributedConfig(backend='hf'), False)
    _check_muon(TrainConfig(optim='muon', muon_momentum=0.95), DistributedConfig(backend='hf'), False)


def test_checkpoint_runtime_gates():
    """S2-53: save_strategy must be steps; resume_only_model=false without a resume point would
    silently start from scratch; async_save refuses push_to_hub; transformers refuses the
    megatron-only selective save/load knobs; megatron pins safetensors; ppo needs limit>=2."""
    training = {'training': True}

    with pytest.raises(NotImplementedError, match='save_strategy'):
        _check_checkpoint_runtime(CheckpointConfig(save_strategy='epoch'), DistributedConfig(), None, None,
                                  False, **training)

    checkpoint = _explicit(CheckpointConfig(resume_only_model=False), 'resume_only_model')
    with pytest.raises(ValueError, match='silently start from scratch'):
        _check_checkpoint_runtime(checkpoint, DistributedConfig(), None, None, False, **training)

    with pytest.raises(ValueError, match='push_to_hub'):
        _check_checkpoint_runtime(CheckpointConfig(async_save=True, push_to_hub=True), DistributedConfig(),
                                  None, None, False, **training)

    checkpoint = _explicit(CheckpointConfig(no_save_rng=True), 'no_save_rng')
    with pytest.raises(NotImplementedError, match='selectively omit'):
        _check_checkpoint_runtime(checkpoint, DistributedConfig(backend='hf'), None, None, False, **training)

    with pytest.raises(NotImplementedError, match='safetensors'):
        _check_checkpoint_runtime(CheckpointConfig(save_safetensors=False),
                                  DistributedConfig(backend='megatron'), None, None, True, **training)

    with pytest.raises(ValueError, match='save_total_limit >= 2'):
        _check_checkpoint_runtime(CheckpointConfig(save_total_limit=1), DistributedConfig(backend='hf'), None,
                                  RLConfig(rl_type='ppo'), False, **training)
    _check_checkpoint_runtime(CheckpointConfig(), DistributedConfig(backend='hf'), None, None, False, **training)


def test_save_total_limit_bounds():
    """S2-54: limit < 1 refused; async_save conflicts with the rolling delete (cannot tell whether
    a background write landed); megatron keeps legacy's >= 2 bound."""
    with pytest.raises(ValueError, match='>= 1'):
        _check_save_total_limit(CheckpointConfig(save_total_limit=0), False)
    with pytest.raises(ValueError, match='async_save'):
        _check_save_total_limit(CheckpointConfig(save_total_limit=3, async_save=True), False)
    with pytest.raises(ValueError, match='>= 2'):
        _check_save_total_limit(CheckpointConfig(save_total_limit=1), True)
    _check_save_total_limit(CheckpointConfig(save_total_limit=2), True)
    _check_save_total_limit(CheckpointConfig(), False)  # None: unlimited, fine


def test_rlhf_reference_and_layout_gates():
    """S2-55: a ref model passed to an algorithm that never loads one is refused; ref_adapters
    without a ref model is refused; padding_free/packing is wired for every RLHF type including
    ppo/opsd/mopd (4b38e51e8); an unwired algorithm is still refused; RL requires right padding.
    245dd5dd4 dropped the unused model_config parameter from _check_rl_ref_model."""
    with pytest.raises(ValueError, match='ref_adapters requires'):
        _check_rl_ref_model(None, RLConfig(rl_type='dpo', ref_adapters=['a']))
    with pytest.raises(ValueError, match='not used by rl_type'):
        _check_rl_ref_model(TunerConfig(tuner='lora'),
                              RLConfig(rl_type='cpo', ref_model='m'))
    _check_rl_ref_model(None, RLConfig(rl_type='dpo', ref_model='m'))

    # defect79 (4fc6255b8): LoRA + sync_ref_model + explicit ref_model is the legal separate-frozen-
    # reference lane; without the sync term in uses_ref the gate rejected it (the defect itself).
    # PLAN: syncref-legal pass / stray-ref (no sync) refused / beta0 drops uses_ref even under sync.
    lora = TunerConfig(tuner='lora')
    _check_rl_ref_model(lora,
                        RLConfig(rl_type='grpo', beta=0.04, sync_ref_model=True, ref_model='m'))
    with pytest.raises(ValueError, match='not used by rl_type'):
        _check_rl_ref_model(lora,
                            RLConfig(rl_type='grpo', beta=0.04, ref_model='m'))
    with pytest.raises(ValueError, match='not used by rl_type'):
        _check_rl_ref_model(lora,
                            RLConfig(rl_type='grpo', beta=0.0, sync_ref_model=True, ref_model='m'))
    _check_rl_ref_model(lora,
                        RLConfig(rl_type='grpo', beta=0.04, ref_adapters=['a'], ref_model='m'))

    # 4b38e51e8 (enable PPO and distillation packing): ppo/opsd/mopd now implement the variable-length
    # training path, so padding_free AND packing are legal for them; the old per-type refusal is gone.
    for rl_type in ('ppo', 'opsd', 'mopd', 'grpo'):
        _check_rl_padding_free(TemplateConfig(padding_free=True), DatasetConfig(), RLConfig(rl_type=rl_type))
        _check_rl_padding_free(TemplateConfig(), DatasetConfig(packing=True), RLConfig(rl_type=rl_type))
    # an algorithm outside the wired set is still refused fail-closed, naming the feature.
    with pytest.raises(ValueError, match='does not support padding_free'):
        _check_rl_padding_free(TemplateConfig(padding_free=True), DatasetConfig(),
                               RLConfig(rl_type='not_a_real_algo'))
    with pytest.raises(ValueError, match='does not support packing'):
        _check_rl_padding_free(TemplateConfig(), DatasetConfig(packing=True),
                               RLConfig(rl_type='not_a_real_algo'))
    # PPO sequence-parallel guard is preserved: packing support did not add SP for the value-head critic.
    from swift.dev.config.validate import _check_rl_sequence_parallel
    with pytest.raises(ValueError, match='does not support sequence_parallel_size'):
        _check_rl_sequence_parallel(ModelConfig(), TemplateConfig(sequence_parallel_size=2),
                                    DatasetConfig(), DistributedConfig(nproc_per_node=2),
                                    RLConfig(rl_type='ppo'), False)

    with pytest.raises(ValueError, match='padding_side="right"'):
        _check_rl_padding_side(TemplateConfig(padding_side='left'), RLConfig(rl_type='dpo'))
    _check_rl_padding_side(TemplateConfig(padding_side='right'), RLConfig(rl_type='dpo'))

    # actor_param_dtype reaches one place (the online recipes' build_model call); every run that would
    # not read it refuses instead of training on as if the knob had landed.
    with pytest.raises(ValueError, match='main_params_dtype'):
        _check_rl_param_dtype(RLConfig(rl_type='grpo', actor_param_dtype='bfloat16'), TunerConfig(tuner='lora'),
                              DistributedConfig(backend='megatron'), True)
    with pytest.raises(ValueError, match='server owns'):
        _check_rl_param_dtype(RLConfig(rl_type='grpo', actor_param_dtype='bfloat16'), TunerConfig(tuner='lora'),
                              DistributedConfig(mode='remote'), False)
    with pytest.raises(ValueError, match='pins no parameter dtype'):
        _check_rl_param_dtype(RLConfig(rl_type='dpo', actor_param_dtype='bfloat16'), TunerConfig(tuner='lora'),
                              DistributedConfig(), False)
    with pytest.raises(ValueError, match='full-parameter policy'):
        _check_rl_param_dtype(RLConfig(rl_type='grpo', actor_param_dtype='bfloat16'), None, DistributedConfig(), False)
    _check_rl_param_dtype(RLConfig(rl_type='grpo', actor_param_dtype='bfloat16'), TunerConfig(tuner='lora'),
                          DistributedConfig(), False)
    _check_rl_param_dtype(RLConfig(rl_type='dpo'), None, DistributedConfig(backend='megatron'), True)


def test_eval_and_logging_gates(monkeypatch):
    """S2-56: predict_with_generate needs an eval_dataset; the transformers eval sampler refuses
    SP; vllm/sglang eval needs ray; eval_iters is -1 or positive; report_to refuses unknown
    trackers and 'none' mixed with an active one; swanlab email needs its fields."""
    monkeypatch.delenv('WORLD_SIZE', raising=False)
    monkeypatch.setenv('WORLD_SIZE', '1')
    with pytest.raises(ValueError, match='eval_dataset'):
        _check_eval_generation(TrainConfig(predict_with_generate=True), TemplateConfig(), DistributedConfig())

    with pytest.raises(ValueError, match='sequence_parallel'):
        _check_eval_generation(TrainConfig(predict_with_generate=True, eval_dataset=['arc']),
                               TemplateConfig(sequence_parallel_size=2), DistributedConfig())
    with pytest.raises(NotImplementedError, match='mode'):
        _check_eval_generation(TrainConfig(predict_with_generate=True, eval_dataset=['arc'],
                                           eval_sampler_backend='vllm'), TemplateConfig(),
                               DistributedConfig(mode='local'))

    with pytest.raises(ValueError, match='eval_iters'):
        _check_eval_iters(TrainConfig(eval_iters=0))
    _check_eval_iters(TrainConfig(eval_iters=-1))
    _check_eval_iters(TrainConfig(eval_iters=5))

    with pytest.raises(ValueError, match='Unsupported.*report_to'):
        _check_logging(LoggingConfig(report_to=['mlflow']))
    with pytest.raises(ValueError, match='cannot combine'):
        _check_logging(LoggingConfig(report_to=['none', 'tensorboard']))
    with pytest.raises(ValueError, match='SwanLab email'):
        _check_logging(LoggingConfig(logging_strategy='steps', logging_steps=5,
                                     swanlab_notification_method='email'))
    _check_logging(LoggingConfig(report_to=['tensorboard'], logging_steps=5))


def test_infer_store_and_multi_turn_surface():
    """S2-61 (infer half): a non-incremental store_format refuses resume (the arrow-format half
    is pinned in the infer suite); validate_multi_turn passes a sane surface."""
    from swift.dev.config import InferConfig
    with pytest.raises(ValueError, match='cannot be combined with resume'):
        validate_infer_config(InferConfig(store_format='arrow', resume=True))
    validate_infer_config(InferConfig(store_format='jsonl', resume=True))
    validate_multi_turn_config(RolloutConfig(max_turns=4, max_trajectory_tokens=1024))
# --- orchestration / dispatch (S2-57, S2-59, S2-61 convert, S2-62) -------------------------

import os
import tempfile

from swift.dev.config.validate import _changed_fields, _check_backend_specific, validate_convert_config


def test_sft_full_orchestration_smoke(tmp_path):
    """S2-57 (L1-anchored): process_and_validate_configs runs every process derivation and every
    validate check over a parsed sft config set -- the last gate before a real run. A local model
    directory keeps the hub off; no accelerator is touched (resolve stops before weights)."""
    from swift.dev.cli.sft import parse_sft_configs
    from swift.dev.config import process_and_validate_configs

    model_dir = tmp_path / 'model'
    model_dir.mkdir()
    configs = parse_sft_configs([
        '--model', str(model_dir), '--load_args', 'false', '--dataset', 'd',
        '--output_dir', str(tmp_path / 'out'), '--logging_strategy', 'steps', '--logging_steps', '5',
    ])
    process_and_validate_configs(configs)
    # the orchestration wrote its versioned output dir -- read it back from disk, not memory
    output = configs['checkpoint_config'].output_dir
    assert os.path.isdir(output) and str(tmp_path / 'out') in output

    # and the orchestration really runs validate_configs: a backend-illegal knob in the same
    # argv shape must be refused HERE, not silently pass into the run
    configs = parse_sft_configs([
        '--model', str(model_dir), '--load_args', 'false', '--dataset', 'd',
        '--output_dir', str(tmp_path / 'out2'), '--logging_strategy', 'steps', '--logging_steps', '5',
        '--tensor_model_parallel_size', '2',
    ])
    with pytest.raises(ValueError, match='only implemented by the megatron backend'):
        process_and_validate_configs(configs)


def test_changed_fields_reports_only_user_touched():
    """S2-59: with no _explicit_fields the diff-vs-defaults path lists what differs; once the
    parser records explicit fields, ONLY those are reported -- an explicit default still counts
    (the user chose it), while defaults the user never named never fire refusal gates."""
    assert _changed_fields(None) == []

    # parsed Configs always carry _explicit_fields (an empty set until the CLI sets one): the
    # empty set reports nothing, and once a field was spelled on the CLI ONLY those are reported.
    fresh = TrainConfig()
    assert _changed_fields(fresh) == []
    explicit_default = TrainConfig()
    explicit_default._explicit_fields = {'learning_rate'}  # an explicit --learning_rate 1e-5
    assert _changed_fields(explicit_default) == ['learning_rate']

    # Construction records the same thing for a programmatic holder: a field named in the
    # constructor counts even at its default value, a positional argument binds by declaration
    # order, an unnamed field never does, and a deepcopy keeps the record.
    assert _changed_fields(TrainConfig(learning_rate=1e-5)) == ['learning_rate']
    assert _changed_fields(TrainConfig(2e-5)) == ['learning_rate']
    assert _changed_fields(TrainConfig(lr_scheduler='cosine', warmup_steps=0)) == ['lr_scheduler', 'warmup_steps']
    assert _changed_fields(copy.deepcopy(TrainConfig(learning_rate=1e-5))) == ['learning_rate']

    # the diff-vs-defaults path is for holders without _explicit_fields (None): anything that
    # differs from the default is reported -- the parser never relies on it, but the guards can.
    touched = TrainConfig(learning_rate=3e-5)  # 3e-5, NOT the 1e-5 default: a real diff
    touched._explicit_fields = None
    assert 'learning_rate' in _changed_fields(touched)
    pristine = TrainConfig()
    pristine._explicit_fields = None
    assert 'learning_rate' not in _changed_fields(pristine)


def test_convert_config_validates_only_writable_stores():
    """S2-61 (convert half): None or a run without to_cached_dataset skips the store check; the
    export-side store must be a REGISTERED and WRITABLE format (bin/orc/lance/builder are
    read-only sources or reserved phases)."""
    from swift.dev.config import ConvertConfig
    validate_convert_config(None)
    validate_convert_config(ConvertConfig())
    validate_convert_config(ConvertConfig(to_cached_dataset=True, store_format='jsonl'))

    with pytest.raises(ValueError, match='unknown store_format'):
        validate_convert_config(ConvertConfig(to_cached_dataset=True, store_format='parquet'))
    with pytest.raises(ValueError, match='cannot be written'):
        validate_convert_config(ConvertConfig(to_cached_dataset=True, store_format='bin'))


@pytest.mark.parametrize('backend', ['hf', 'megatron'])
def test_backend_specific_dispatch_refuses_the_wrong_side(backend):
    """S2-62: _check_backend_specific dispatches on the backend -- a transformers run refuses
    _MEGATRON_ONLY knobs (e.g. a megatron parallel size), a megatron run refuses _HF_ONLY knobs
    (e.g. deepspeed); a None tuner_config skips its tuner-only entries; all-off defaults pass."""
    is_megatron = backend == 'megatron'
    model_config = ModelConfig(model='m')
    dataset_config = DatasetConfig(dataset=['d'])
    train_config = TrainConfig()
    distributed_config = DistributedConfig(backend=backend)

    # the wrong-backend knob, explicitly set
    if is_megatron:
        distributed_config = DistributedConfig(backend=backend, deepspeed={'zero_optimization': {}})
        expected = 'only implemented by the transformers backend'
    else:
        distributed_config = DistributedConfig(backend=backend, pipeline_model_parallel_size=2)
        expected = 'only implemented by the megatron backend'
    with pytest.raises(ValueError, match=expected):
        _check_backend_specific(model_config, dataset_config, train_config, distributed_config, is_megatron)

    # all-off defaults pass on both backends; a None tuner_config never trips its tuner-only rows
    _check_backend_specific(ModelConfig(model='m'), DatasetConfig(dataset=['d']), TrainConfig(),
                            DistributedConfig(backend=backend), is_megatron, tuner_config=None)


# --- _check_remote_rl (mode='remote' + RL: the client-port guard set) ---------------------

def test_remote_rl_refuses_only_the_local_fabric_gaps():
    """mode='remote' + RL refuses exactly the local-fabric gaps with no client port, one per
    behaviour, message-matched so a rewrite cannot lose the guidance: the in-process replay
    engines, the EMA reference sync, the colocate / elastic devices, and the delta weight
    transports. The multi-turn rollout / tools are NOT refused (fa41237929): the rollout, its
    sandbox env and the driver run in-process in the client, sampling each turn via HTTPSampler."""
    cases = [
        (RLConfig(rl_type='grpo', router_replay_mode='R2'), None, 'router_replay_mode'),
        (RLConfig(rl_type='grpo', enable_sampling_replay=True), None, 'enable_sampling_replay'),
        (RLConfig(rl_type='grpo', sync_ref_model=True), None, 'sync_ref_model'),
        (RLConfig(rl_type='ppo'), RolloutConfig(sampler_mode='colocate'), 'colocate'),
        (RLConfig(rl_type='ppo'), RolloutConfig(resource_mode='adaptive'), 'adaptive'),
        (RLConfig(rl_type='ppo'), RolloutConfig(weight_sync_backend='delta_sharded'), 'weight_sync_backend'),
    ]
    for rl_config, rollout_config, needle in cases:
        with pytest.raises(ValueError, match=needle):
            _check_remote_rl(rl_config, rollout_config)


def test_remote_rl_allows_every_recipe_algorithm_with_defaults():
    """The remote contract: EVERY rl_type passes with default knobs -- the policy, the critic,
    the frozen reference / teacher / reward models are each a served-model handle. A
    reintroduced rl_type whitelist (the old grpo-only guard) would break this.

    f695138b3: a run WITH a rollout needs an adapter (has_adapter): tuner=None is the
    full-parameter spelling and is refused for online RL, so the legal default here is lora."""
    for rl_type in ('grpo', 'ppo', 'rft', 'gkd', 'opsd', 'mopd', 'dpo', 'kto', 'cpo', 'orpo', 'simpo', 'rm'):
        _check_remote_rl(RLConfig(rl_type=rl_type), RolloutConfig(), None, TunerConfig(tuner='lora'))


def test_remote_rl_multi_turn_boundary_and_missing_rollout():
    """Remote multi-turn is supported (fa41237929): the rollout, sandbox env and driver run
    in-process in the client, sampling each turn through HTTPSampler, so max_turns>1 and tools
    pass for both grpo and ppo (no refusal). max_turns=None (off) and single-turn pass too; a
    None rollout_config (the offline preference family) must not dereference the rollout guards.
    Online runs carry lora: f695138b3 refuses a rollout with no adapter (tuner=None means full)."""
    for rl_type in ('grpo', 'ppo'):
        lora = TunerConfig(tuner='lora')
        _check_remote_rl(RLConfig(rl_type=rl_type), RolloutConfig(max_turns=None), None, lora)
        _check_remote_rl(RLConfig(rl_type=rl_type), RolloutConfig(max_turns=1), None, lora)
        _check_remote_rl(RLConfig(rl_type=rl_type), RolloutConfig(max_turns=4), None, lora)
        _check_remote_rl(RLConfig(rl_type=rl_type), RolloutConfig(max_turns=1, tools=['sandbox']), None, lora)
        _check_remote_rl(RLConfig(rl_type=rl_type), RolloutConfig(max_turns=4, tools=['sandbox']), None, lora)
    for rl_type in ('dpo', 'kto', 'rm'):
        _check_remote_rl(RLConfig(rl_type=rl_type), None)


def test_remote_rl_refuses_the_two_protocol_gaps():
    """The gaps that are protocol-level rather than local-fabric-level, each refused at the
    validate entry so neither surfaces as a silent wrong result deep in the loop.

    ``--tuner full`` gives RemoteWeightSync no adapter to publish: the channel hands the served
    sampler a twinkle:// adapter_uri which the server loads over its own base weights, so a
    full-parameter run would leave the rollout policy serving stale weights while training moved
    on. A remote PPO resume cannot find its step-aligned critic, which lives in its own
    server-side training run with no policy->value association crossing the protocol.
    """
    with pytest.raises(ValueError, match='--tuner full'):
        _check_remote_rl(RLConfig(rl_type='grpo'), RolloutConfig(), None, TunerConfig(tuner='full'))
    # f695138b3: tuner=None IS the full-parameter spelling (has_adapter is False for it), so the
    # refusal covers both spellings, not just the explicit TunerConfig(tuner='full').
    with pytest.raises(ValueError, match='--tuner full'):
        _check_remote_rl(RLConfig(rl_type='grpo'), RolloutConfig(), None, None)
    with pytest.raises(ValueError, match='PPO resume'):
        _check_remote_rl(RLConfig(rl_type='ppo'), RolloutConfig(),
                         CheckpointConfig(resume_from_checkpoint='/ckpts/step-10'))
    # The boundaries that must stay legal: lora IS the supported channel, an offline preference run
    # has no sampler and so no weight ring to publish over, and no resume requested is not a resume.
    _check_remote_rl(RLConfig(rl_type='grpo'), RolloutConfig(), None, TunerConfig(tuner='lora'))
    _check_remote_rl(RLConfig(rl_type='dpo'), None, None, TunerConfig(tuner='full'))
    _check_remote_rl(RLConfig(rl_type='dpo'), None, None, None)
    _check_remote_rl(RLConfig(rl_type='ppo'), RolloutConfig(), CheckpointConfig(), TunerConfig(tuner='lora'))


def test_sharding_strategy_without_megatron_fsdp_is_loud(caplog):
    """data_parallel_sharding_strategy is read only by mcore's Megatron-FSDP adapter; the plain DDP
    wrapper stores and ignores it. The shipped default is 'optim_grads_params', so a megatron run
    without use_megatron_fsdp replicated parameters while the config named a ZeRO level -- a real
    30B GRPO run OOMed the colocated sampler that way. The pairing must say so."""
    import logging

    with caplog.at_level(logging.WARNING):
        _check_megatron_fsdp(DistributedConfig(backend='megatron'), True)
    assert 'has no effect without use_megatron_fsdp' in caplog.text

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        _check_megatron_fsdp(DistributedConfig(backend='megatron',
                                               data_parallel_sharding_strategy='no_shard'), True)
    assert 'has no effect' not in caplog.text

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        _check_megatron_fsdp(DistributedConfig(backend='megatron', use_megatron_fsdp=True), True)
    assert 'has no effect' not in caplog.text

    # The transformers backend has its own FSDP path; this warning is megatron-only.
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        _check_megatron_fsdp(DistributedConfig(backend='hf'), False)
    assert 'has no effect' not in caplog.text
