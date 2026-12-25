# Copyright (c) ModelScope Contributors. All rights reserved.
"""Every validation refusal in config/validate.py, one behaviour per test, with the message
matched so a rewrite cannot lose the guidance.
"""
from __future__ import annotations

import copy
import os
import pytest
import tempfile

from swift.dev.config import (CheckpointConfig, DatasetConfig, DistributedConfig, LoggingConfig, ModelConfig,
                              RewardConfig, RLConfig, RolloutConfig, TemplateConfig, TrainConfig, TunerConfig)

from swift.dev.config.validate import (  # isort: skip
    _changed_fields, _check_async_mode, _check_auxiliary_adapters, _check_backend_specific, _check_channel_companions,
    _check_checkpoint_runtime, _check_chord, _check_deepspeed_autotp, _check_distillation, _check_dpo_loss,
    _check_dynamic_sampling, _check_eval_generation, _check_eval_iters, _check_galore, _check_group_by_length,
    _check_grpo_cached_dataset, _check_grpo_controls, _check_grpo_truncation_strategy, _check_lazy_tokenize,
    _check_logging, _check_megatron_attn_backend, _check_megatron_fsdp, _check_megatron_recompute, _check_muon,
    _check_param_groups, _check_pipeline_decoder_layers, _check_preference_data_mode, _check_preference_reference,
    _check_prm, _check_quantization, _check_reference_sync, _check_remote_rl, _check_rl_advanced,
    _check_rl_padding_free, _check_rl_padding_side, _check_rl_param_dtype, _check_rl_ref_model, _check_router_replay,
    _check_sampling_replay, _check_save_total_limit, _check_selective_recompute, _check_sequence_parallel_tp,
    _check_streaming_publication, _check_tp_comm_overlap, _check_unsloth_eval, _check_unsloth_strategy,
    _streams_under_none, _sync_only_feature, validate_convert_config, validate_infer_config, validate_multi_turn_config,
    validate_rollout_config)


def _explicit(config, *names):
    config._explicit_fields = set(getattr(config, '_explicit_fields', set())) | set(names)
    return config


# --- RL advanced knobs ----------------------------------------------------


def test_rlhf_advanced_grpo_only_gates():
    """chord/advantage_reweight/sdar/dynamic_sample/sync_ref_model are implemented only by
    the shared policy recipes (grpo/ppo/real); other families are refused naming the knob."""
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
    _check_rl_advanced(TrainConfig(), RLConfig(rl_type='grpo', num_generations=4), RewardConfig(orm=['accuracy']))


def test_dpo_loss_validation():
    """DPO's f_divergence must be one of the declared types; loss_weights must give one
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
    """KTO's reward AND z_KL are both log-ratios vs the reference, so reference-free KTO
    cannot be honoured; every other reference-free algorithm passes."""
    with pytest.raises(ValueError, match='KTO cannot be reference-free'):
        _check_preference_reference(RLConfig(rl_type='kto', reference_free=True))
    _check_preference_reference(RLConfig(rl_type='dpo', reference_free=True))


@pytest.mark.parametrize(
    'kwargs, message',
    [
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
    """The GRPO control/loss-type/knobs matrix -- GRPO-only knobs on other runs, the
    group-relative baseline bound, positive-control bounds, and the per-variant knob pairs."""
    kwargs.setdefault('num_generations', 4)
    with pytest.raises(ValueError, match=message):
        _check_grpo_controls(RLConfig(**kwargs))


def test_grpo_loss_type_gspo_is_sequence_level():
    """gspo IS sequence-level IS; an explicit token-level request is refused while
    the promoted default passes."""
    cfg = _explicit(
        RLConfig(rl_type='grpo', num_generations=4, loss_type=['gspo'], importance_sampling_level='token'),
        'importance_sampling_level')
    with pytest.raises(ValueError, match='contradicts'):
        _check_grpo_controls(cfg)
    cfg = RLConfig(rl_type='grpo', num_generations=4, loss_type=['gspo'], importance_sampling_level='sequence')
    _check_grpo_controls(cfg)


def test_grpo_cached_dataset_and_truncation_refusals():
    """GRPO rolls out from raw messages (cached_dataset would be ignored) and truncates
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
    """dynamic_sample filters by reward variance, so it needs the orm channel and >= 2
    generations per prompt, and the resample budget must be positive."""
    with pytest.raises(ValueError, match='orm channel'):
        _check_dynamic_sampling(RLConfig(rl_type='grpo', dynamic_sample=True, num_generations=4))
    with pytest.raises(ValueError, match='orm channel'):
        _check_dynamic_sampling(RLConfig(rl_type='grpo', dynamic_sample=True, num_generations=4), RewardConfig())
    with pytest.raises(ValueError, match='num_generations >= 2'):
        _check_dynamic_sampling(
            RLConfig(rl_type='grpo', dynamic_sample=True, num_generations=1), RewardConfig(orm=['accuracy']))
    with pytest.raises(ValueError, match='max_resample_times'):
        _check_dynamic_sampling(
            RLConfig(rl_type='grpo', dynamic_sample=True, num_generations=4, max_resample_times=0),
            RewardConfig(orm=['accuracy']))
    _check_dynamic_sampling(
        RLConfig(rl_type='grpo', dynamic_sample=True, num_generations=4), RewardConfig(orm=['accuracy']))


def test_reference_sync_bounds_and_parallel_spec():
    """EMA sync needs beta>0, steps>=1, mixup in (0,1], and an explicit reference spec
    matching the policy's sharding."""
    with pytest.raises(ValueError, match='beta > 0'):
        _check_reference_sync(RLConfig(rl_type='grpo', sync_ref_model=True, beta=0.0))
    with pytest.raises(ValueError, match='ref_model_sync_steps'):
        _check_reference_sync(RLConfig(rl_type='grpo', sync_ref_model=True, beta=0.04, ref_model_sync_steps=0))
    with pytest.raises(ValueError, match='ref_model_mixup_alpha'):
        _check_reference_sync(RLConfig(rl_type='grpo', sync_ref_model=True, beta=0.04, ref_model_mixup_alpha=0.0))
    distributed = DistributedConfig(backend='megatron', parallel_spec='tp2')
    with pytest.raises(ValueError, match='parallel_spec'):
        _check_reference_sync(
            RLConfig(rl_type='grpo', sync_ref_model=True, beta=0.04, ref_parallel_spec='tp4'), distributed)
    _check_reference_sync(
        RLConfig(rl_type='grpo', sync_ref_model=True, beta=0.04, ref_parallel_spec='tp2'), distributed)
    # an axis one side leaves out counts as 1 there, so 'tp2' does not match the policy's 'tp2dp2'
    with pytest.raises(ValueError, match='parallel_spec'):
        _check_reference_sync(
            RLConfig(rl_type='grpo', sync_ref_model=True, beta=0.04, ref_parallel_spec='tp2'),
            DistributedConfig(backend='megatron', parallel_spec='tp2dp2'))


def test_chord_router_replay_and_sampling_replay():
    """CHORD's schedule fields must all be explicit and ordered; router/sampling replay
    need the shared policy forward path (grpo/ppo/real); sampling replay forbids a
    loss-side KL and multi-turn."""
    with pytest.raises(ValueError, match='explicit CHORD schedule fields'):
        _check_chord(RLConfig(rl_type='grpo', chord_sft_dataset='d'))
    with pytest.raises(ValueError, match='chord_mu_valley'):
        _check_chord(
            RLConfig(
                rl_type='grpo',
                chord_sft_dataset='d',
                chord_sft_per_device_train_batch_size=2,
                chord_mu_warmup_steps=1,
                chord_mu_decay_steps=1,
                chord_mu_peak=0.5,
                chord_mu_valley=0.9))
    _check_chord(
        RLConfig(
            rl_type='grpo',
            chord_sft_dataset='d',
            chord_sft_per_device_train_batch_size=2,
            chord_mu_warmup_steps=1,
            chord_mu_decay_steps=1,
            chord_mu_peak=0.8,
            chord_mu_valley=0.2))

    with pytest.raises(ValueError, match='router_replay_mode'):
        _check_router_replay(RLConfig(rl_type='dpo', router_replay_mode='record'))
    _check_router_replay(RLConfig(rl_type='grpo', router_replay_mode='disabled'))
    with pytest.raises(ValueError, match='CHORD'):
        _check_router_replay(RLConfig(rl_type='grpo', router_replay_mode='R2', chord_sft_dataset=['d']))

    with pytest.raises(ValueError, match='enable_sampling_replay requires the shared policy forward path'):
        _check_sampling_replay(RLConfig(rl_type='dpo', enable_sampling_replay=True))
    with pytest.raises(ValueError, match='beta must be 0'):
        _check_sampling_replay(
            RLConfig(rl_type='grpo', enable_sampling_replay=True, beta=0.04, kl_in_reward=False, calculate_KL=True))
    with pytest.raises(ValueError, match='multi-turn'):
        _check_sampling_replay(
            RLConfig(rl_type='grpo', enable_sampling_replay=True, beta=0.0), RolloutConfig(max_turns=4))
    _check_sampling_replay(RLConfig(rl_type='grpo', enable_sampling_replay=True, beta=0.0))


def test_prm_channel_and_scorer_knobs():
    """PRM scorer knobs without a --prm channel do nothing (refused); prm_orm_mix is the
    convex-combination ratio in [0,1]; PRM cannot stack with RLSD/SDAR (both per-token). The same
    guards apply to PPO (its GAE fuses the process reward into the token rewards); other rl_types
    early-return (PRM is a grpo/ppo channel)."""
    # prm_orm_mix is refused even at its default value once set explicitly: with no --prm channel
    # there is nothing for the ratio to blend, so the knob would be silently dead.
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

    # PPO shares the PRM channel: the same mix/orm guards apply (its GAE token-reward fusion reads
    # prm_orm_mix/prm_weights); a non-grpo/ppo rl_type early-returns even with PRM knobs set.
    _check_prm(RLConfig(rl_type='ppo'), RewardConfig(prm=['Qwen/PRM-7B'], orm=['accuracy'], prm_orm_mix=0.5))
    _check_prm(RLConfig(rl_type='ppo'), RewardConfig(prm=['Qwen/PRM-7B'], prm_orm_mix=1.0))
    with pytest.raises(ValueError, match='blends an --orm half'):
        _check_prm(RLConfig(rl_type='ppo'), RewardConfig(prm=['Qwen/PRM-7B'], prm_orm_mix=0.5))
    with pytest.raises(ValueError, match='no --prm channel is set'):
        _check_prm(RLConfig(rl_type='ppo'), _explicit(RewardConfig(), 'prm_orm_mix'))
    _check_prm(RLConfig(rl_type='dpo'), _explicit(RewardConfig(), 'prm_orm_mix'))  # early-return, no PRM


@pytest.mark.parametrize(
    'overrides, distributed, message',
    [
        ({
            'teacher_deepspeed': 'zero3'
        }, None, 'mutually exclusive'),
        ({
            'teacher_model': None
        }, None, 'requires a separate frozen teacher_model'),
        ({
            'rl_type': 'grpo'
        }, None, 'only supported for rl_type=gkd'),
        ({
            'rl_type': 'mopd'
        }, None, 'only supported for rl_type=gkd'),
        ({
            'teacher_backend': 'sampler',
            'gkd_logits_topk': 4
        }, None, "requires teacher_backend='model'"),
        ({}, DistributedConfig(mode='remote'), 'requires an in-process Transformers teacher'),
        ({}, DistributedConfig(backend='megatron'), 'requires an in-process Transformers teacher'),
        ({}, DistributedConfig(backend='unsloth'), 'requires an in-process Transformers teacher'),
    ],
)
def test_teacher_fsdp_refuses_unsupported_configs(overrides, distributed, message):
    options = {'rl_type': 'gkd', 'teacher_model': ['teacher'], 'teacher_backend': 'model', 'teacher_fsdp': 'fsdp2'}
    options.update(overrides)
    cfg = RLConfig(**options)

    with pytest.raises(ValueError, match=message):
        _check_rl_advanced(TrainConfig(), cfg, distributed_config=distributed)


def test_teacher_fsdp_disabled_still_conflicts_with_teacher_deepspeed():
    cfg = RLConfig(
        rl_type='gkd', teacher_model=['teacher'], teacher_backend='model', teacher_fsdp='none',
        teacher_deepspeed='zero2')
    with pytest.raises(ValueError, match='mutually exclusive'):
        _check_rl_advanced(TrainConfig(), cfg, distributed_config=DistributedConfig(backend='hf'))


def test_teacher_fsdp_accepts_a_frozen_gkd_model_teacher():
    cfg = RLConfig(rl_type='gkd', teacher_model=['teacher'], teacher_backend='model', teacher_fsdp='fsdp2')

    _check_rl_advanced(TrainConfig(), cfg, distributed_config=DistributedConfig(backend='hf'))


def test_role_fsdp_validates_remote_megatron_and_critic_availability():
    hf = DistributedConfig(backend='hf')
    with pytest.raises(ValueError, match='ref_fsdp requires an in-process'):
        _check_rl_advanced(
            TrainConfig(),
            RLConfig(rl_type='grpo', ref_fsdp='fsdp2'),
            RewardConfig(orm=['accuracy']),
            distributed_config=DistributedConfig(mode='remote', server_base_url='http://x'))
    with pytest.raises(ValueError, match='critic_fsdp requires an in-process'):
        _check_rl_advanced(
            TrainConfig(),
            RLConfig(rl_type='ppo', critic_fsdp='fsdp2'),
            RewardConfig(orm=['accuracy']),
            distributed_config=DistributedConfig(backend='megatron'))
    with pytest.raises(ValueError, match='critic_fsdp requires an in-process'):
        _check_rl_advanced(
            TrainConfig(),
            RLConfig(rl_type='ppo', critic_fsdp='fsdp2'),
            RewardConfig(orm=['accuracy']),
            distributed_config=DistributedConfig(backend='unsloth'))
    with pytest.raises(ValueError, match='critic_fsdp requires a critic'):
        _check_rl_advanced(
            TrainConfig(),
            RLConfig(rl_type='grpo', advantage_estimator='grpo', critic_fsdp='fsdp2'),
            RewardConfig(orm=['accuracy']),
            distributed_config=hf)
    with pytest.raises(ValueError, match='critic_fsdp is only supported by the policy recipes'):
        _check_rl_advanced(
            TrainConfig(),
            RLConfig(rl_type='dpo', critic_fsdp='fsdp2'),
            distributed_config=hf)
    # enabled critic_fsdp on a real critic passes; 'none' is a valid explicit disable
    _check_rl_advanced(
        TrainConfig(),
        RLConfig(rl_type='grpo', advantage_estimator='gae', critic_fsdp='fsdp2'),
        RewardConfig(orm=['accuracy']),
        distributed_config=hf)
    _check_rl_advanced(
        TrainConfig(),
        RLConfig(rl_type='grpo', advantage_estimator='gae', critic_fsdp='none'),
        RewardConfig(orm=['accuracy']),
        distributed_config=hf)


def test_sync_ref_model_ref_fsdp_must_match_policy_fsdp():
    cfg = RLConfig(rl_type='grpo', sync_ref_model=True, beta=0.04, ref_fsdp='fsdp2')
    with pytest.raises(ValueError, match='reference FSDP selection to match the policy'):
        _check_reference_sync(cfg, DistributedConfig(fsdp='custom.json'))
    with pytest.raises(ValueError, match='reference FSDP selection to match the policy'):
        _check_reference_sync(cfg, DistributedConfig(fsdp=None))
    _check_reference_sync(cfg, DistributedConfig(fsdp='fsdp2', fsdp_config={'repeat': 1}))
    _check_reference_sync(RLConfig(rl_type='grpo', sync_ref_model=True, beta=0.04, ref_fsdp='none'),
                          DistributedConfig(fsdp=None))


def test_ref_fsdp_requires_a_separately_built_reference():
    from swift.dev.config import TunerConfig

    lora = TunerConfig(tuner='lora')
    with pytest.raises(ValueError, match='ref_fsdp.*is not used'):
        _check_rl_ref_model(lora, RLConfig(rl_type='dpo', ref_fsdp='fsdp2'))
    with pytest.raises(ValueError, match='ref_fsdp.*is not used'):
        _check_rl_ref_model(None, RLConfig(rl_type='cpo', ref_fsdp='fsdp2'))
    _check_rl_ref_model(None, RLConfig(rl_type='dpo', ref_fsdp='fsdp2'))
    _check_rl_ref_model(lora, RLConfig(rl_type='dpo', ref_model='m', ref_adapters=['a'], ref_fsdp='fsdp2'))


def test_distillation_family_and_self_distill():
    """GKD's JSD knobs are positive; RLSD/SDAR refuse each other and liger; RLSD needs ORM."""
    with pytest.raises(ValueError, match='lmbda'):
        _check_distillation(RLConfig(rl_type='gkd', lmbda=1.5))
    with pytest.raises(ValueError, match='sft_alpha'):
        _check_distillation(RLConfig(rl_type='gkd', sft_alpha=-1))
    _check_distillation(RLConfig(rl_type='gkd', lmbda=1.0, sft_alpha=0.1))

    from swift.dev.config.validate import _check_rlsd, _check_sdar, _check_self_distillation
    with pytest.raises(ValueError, match='orm channel'):
        _check_rlsd(RLConfig(rl_type='grpo', advantage_reweight='rlsd'))
    with pytest.raises(ValueError, match='cannot be enabled together'):
        _check_sdar(RLConfig(rl_type='grpo', sdar_loss_coef=0.1, advantage_reweight='rlsd'))
    with pytest.raises(ValueError, match='liger'):
        _check_self_distillation(
            RLConfig(rl_type='grpo', advantage_reweight='rlsd'), TrainConfig(use_liger_kernel=True),
            RewardConfig(orm=['accuracy']))


def test_fsdp_dead_combinations_are_refused():
    """--fsdp_config without --fsdp selects no strategy so the config is silently dead, and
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
    """ref/teacher adapters take exactly one; teacher_adapters need a teacher; each reward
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


# --- rollout / streaming ---------------------------------------------------


def test_multi_turn_and_rollout_basics():
    """Bounds live in validate_multi_turn_config; here the policy-recipe multi-turn gate and the
    sandbox guard run through validate_rollout_config. PPO shares the MultiTurnRollout mechanism
    (continuous GAE + turn_spans/loss_scale mask), so grpo/ppo/real are accepted; the other scalar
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
    """manual/estimate/adaptive; manual refuses inert resource knobs; estimate/adaptive
    are online-only; async is online-only, needs standalone, refuses remax/dynamic-sample and
    the off-policy distillation mix; fully_async is grpo/ppo only."""
    monkeypatch.delenv('WORLD_SIZE', raising=False)
    # manual + an explicitly set resource knob: inert, refused
    rollout = _explicit(RolloutConfig(resource_mode='manual'), 'resource_total_gpus')
    rollout.resource_total_gpus = 2
    with pytest.raises(ValueError, match='does not read'):
        validate_rollout_config(rollout, RLConfig(rl_type='grpo'))

    # a non-online recipe with estimate: refused
    rollout = RolloutConfig(resource_mode='estimate')
    with pytest.raises(ValueError, match='implemented only by the streaming online recipes'):
        validate_rollout_config(rollout, RLConfig(rl_type='dpo'))

    # async with a non-online type / colocate / remax / dynamic-sample
    with pytest.raises(ValueError, match='online loops'):
        _check_async_mode(RolloutConfig(async_mode='one_step_off'), RLConfig(rl_type='dpo'))
    grpo = RLConfig(rl_type='grpo', rollout_importance_sampling_mode='token_truncate')
    with pytest.raises(ValueError, match='standalone'):
        _check_async_mode(RolloutConfig(async_mode='one_step_off', sampler_mode='colocate'), grpo)
    with pytest.raises(ValueError, match='dynamic_sample'):
        _check_async_mode(
            RolloutConfig(async_mode='one_step_off', sampler_mode='standalone'),
            RLConfig(rl_type='grpo', rollout_importance_sampling_mode='token_truncate', dynamic_sample=True))
    with pytest.raises(ValueError, match='remax'):
        _check_async_mode(
            RolloutConfig(async_mode='one_step_off', sampler_mode='standalone'),
            RLConfig(rl_type='grpo', rollout_importance_sampling_mode='token_truncate', advantage_estimator='remax'))
    # grpo async without an IS correction
    with pytest.raises(ValueError, match='off-policy'):
        _check_async_mode(RolloutConfig(async_mode='one_step_off', sampler_mode='standalone'), RLConfig(rl_type='grpo'))
    # fully_async for distillation: single-step only
    with pytest.raises(ValueError, match='GRPO and PPO'):
        _check_async_mode(
            RolloutConfig(async_mode='fully_async', sampler_mode='standalone'),
            RLConfig(rl_type='gkd', lmbda=1.0, rollout_importance_sampling_mode='token_truncate'))

    # the streaming-driver helpers the gates lean on
    assert _streams_under_none(RLConfig(rl_type='grpo')) is True
    assert _streams_under_none(RLConfig(rl_type='dpo')) is False
    assert _sync_only_feature(None) is True
    assert _sync_only_feature(RLConfig(rl_type='gkd', lmbda=0.5)) is True
    assert _sync_only_feature(RLConfig(rl_type='gkd', lmbda=1.0)) is False


# Each case carries exactly ONE publication-guard violation; the off-policy rl_config satisfies
# the upstream async gate (off-policy correction) so the named guard is the one that fires.
_OFF_POLICY_GRPO = RLConfig(rl_type='grpo', rollout_importance_sampling_mode='token_truncate')
_ON_POLICY_GRPO = RLConfig(rl_type='grpo')


def _standalone(**overrides):
    return RolloutConfig(async_mode='one_step_off', sampler_mode='standalone', **overrides)


def _pinned_staleness_violation():
    rollout = _explicit(_standalone(), 'max_staleness')
    rollout.max_staleness = 2
    return rollout


_STREAMING_VIOLATIONS = [
    ('sync_step_zero', _standalone(parameter_sync_step=0), _OFF_POLICY_GRPO, 'must be >= 1'),
    ('one_step_off_staleness', _pinned_staleness_violation(), _OFF_POLICY_GRPO,
     'cannot be set under --async_mode one_step_off'),
    ('fully_async_staleness', RolloutConfig(async_mode='fully_async', sampler_mode='standalone', max_staleness=0),
     _OFF_POLICY_GRPO, 'must be >= 1 under --async_mode fully_async'),
    ('colocate_sync_step', RolloutConfig(async_mode='none', sampler_mode='colocate', parameter_sync_step=2),
     _ON_POLICY_GRPO, 'colocate needs --parameter_sync_step 1'),
]


@pytest.mark.parametrize(
    'rollout,rl_config,match', [case[1:] for case in _STREAMING_VIOLATIONS],
    ids=[case[0] for case in _STREAMING_VIOLATIONS])
def test_streaming_publication_guard(rollout, rl_config, match):
    """The publication guards, reached through the public entry: validate_rollout_config ->
    _check_async_mode -> _check_streaming_publication(rollout_config, mode)."""
    with pytest.raises(ValueError, match=match):
        validate_rollout_config(rollout, rl_config)


def test_streaming_publication_valid_corners():
    """The valid corners: pinned staleness, a deeper fully_async buffer, colocate syncing every step."""
    validate_rollout_config(_standalone(), _OFF_POLICY_GRPO)
    validate_rollout_config(
        RolloutConfig(async_mode='fully_async', sampler_mode='standalone', max_staleness=4), _OFF_POLICY_GRPO)
    validate_rollout_config(RolloutConfig(async_mode='none', sampler_mode='colocate'), _ON_POLICY_GRPO)


def test_offload_knobs_and_rollout_sampler(caplog):
    """colocate honours offload_model on its own; standalone sleep_level warns as inert;
    a rollout engine without weight sync is refused."""
    import logging
    with caplog.at_level(logging.WARNING, logger='swift.dev'):
        rollout = _explicit(RolloutConfig(sampler_mode='colocate'), 'offload_model')
        rollout.offload_model = False
        validate_rollout_config(rollout)
        assert not any('atomic' in rec.message or 'ignoring' in rec.message.lower() for rec in caplog.records)

        caplog.clear()
        rollout = _explicit(RolloutConfig(sampler_mode='standalone'), 'sleep_level')
        validate_rollout_config(rollout)
        assert any('sleep_level' in rec.message for rec in caplog.records)

    with pytest.raises(ValueError, match='offload_model'):
        validate_rollout_config(
            RolloutConfig(resource_mode='adaptive', sampler_mode='standalone'), RLConfig(rl_type='grpo'))

    with pytest.raises(ValueError, match='cannot back an online-RL rollout'):
        validate_rollout_config(RolloutConfig(rollout_sampler='transformers'))


# --- backend / parallel -----------------------------------------------------


def test_unsloth_strategy_refusals():
    """unsloth rebuilds the graph for whole unsharded weights: deepspeed, fsdp, and
    Ulysses SP are all refused with the plain-backend alternative."""
    with pytest.raises(NotImplementedError, match='DeepSpeed'):
        _check_unsloth_strategy(
            DistributedConfig(backend='unsloth', deepspeed={'zero_optimization': {}}), TemplateConfig())
    with pytest.raises(NotImplementedError, match='FSDP'):
        _check_unsloth_strategy(DistributedConfig(backend='unsloth', fsdp='full_shard'), TemplateConfig())
    with pytest.raises(NotImplementedError, match='sequence_parallel_size'):
        _check_unsloth_strategy(DistributedConfig(backend='unsloth'), TemplateConfig(sequence_parallel_size=2))
    _check_unsloth_strategy(DistributedConfig(backend='unsloth'), TemplateConfig())


def test_unsloth_eval_refusals():
    """backend=unsloth refuses in-training evaluation: an eval forward between training steps
    breaks the non-reentrant checkpoint recompute (CheckpointError, then DDP reduction errors)."""
    with pytest.raises(NotImplementedError, match='in-training evaluation'):
        _check_unsloth_eval(TrainConfig(eval_strategy='steps'), DistributedConfig(backend='unsloth'))
    with pytest.raises(NotImplementedError, match='in-training evaluation'):
        _check_unsloth_eval(TrainConfig(eval_on_start=True), DistributedConfig(backend='unsloth'))
    _check_unsloth_eval(TrainConfig(eval_strategy='no', eval_on_start=False), DistributedConfig(backend='unsloth'))
    _check_unsloth_eval(TrainConfig(), DistributedConfig(backend='unsloth'))
    _check_unsloth_eval(TrainConfig(eval_strategy='steps', eval_on_start=True), DistributedConfig())


def test_deepspeed_autotp_refused():
    """DeepSpeed AutoTP has no TP-aware sampler on the twinkle strategy; refused rather
    than half-wired."""
    with pytest.raises(NotImplementedError, match='AutoTP'):
        _check_deepspeed_autotp(DistributedConfig(deepspeed_autotp_size=2))
    _check_deepspeed_autotp(DistributedConfig())  # unset: no-op


def test_sequence_parallel_tp_needs_tp2():
    """sequence_parallel shards activations along the TP ranks, so TP=1 is refused."""
    distributed = DistributedConfig(backend='megatron', sequence_parallel=True, tensor_model_parallel_size=1)
    with pytest.raises(ValueError, match='tensor_model_parallel_size > 1'):
        _check_sequence_parallel_tp(distributed, True)
    distributed.tensor_model_parallel_size = 2
    _check_sequence_parallel_tp(distributed, True)
    _check_sequence_parallel_tp(DistributedConfig(backend='hf', sequence_parallel=True), False)


def test_megatron_fsdp_config_gates():
    """megatron fsdp needs the megatron backend and the distributed optimizer. By user ruling,
    use_megatron_fsdp x CP is ACCEPTED at config time (megatron only asserts the pairing for
    hybrid CP); its loss/gradnorm truth is carried by the e2e runs, not a refusal here."""
    with pytest.raises(ValueError, match='only applies to the megatron backend'):
        _check_megatron_fsdp(DistributedConfig(backend='hf', use_megatron_fsdp=True), False)
    with pytest.raises(ValueError, match='use_distributed_optimizer'):
        _check_megatron_fsdp(
            DistributedConfig(backend='megatron', use_megatron_fsdp=True, use_distributed_optimizer=False), True)
    # CP is no longer a config-time refusal: an ordinary CP run stays legal (see docstring).
    _check_megatron_fsdp(DistributedConfig(backend='megatron', use_megatron_fsdp=True, context_parallel_size=2), True)
    _check_megatron_fsdp(DistributedConfig(backend='megatron', use_megatron_fsdp=True), True)


def test_cp_partition_mode_contiguous_is_rejected_for_training():
    """only the checkpoint-repartition path honours contiguous CP; a training run would split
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
    """on megatron recompute is driven by recompute_granularity alone -- flag-off with a
    granularity set is a contradiction; padding_free refuses the unfused kernel."""
    with pytest.raises(ValueError, match='contradicts'):
        _check_megatron_recompute(
            TrainConfig(gradient_checkpointing=False),
            DistributedConfig(backend='megatron', recompute_granularity='full'), True)
    _check_megatron_recompute(TrainConfig(gradient_checkpointing=True), DistributedConfig(backend='megatron'),
                              True)  # warn-only path

    pytest.importorskip('megatron.core')
    with pytest.raises(ValueError, match='unfused'):
        _check_megatron_attn_backend(ModelConfig(attn_impl='unfused'), TemplateConfig(padding_free=True), True)
    _check_megatron_attn_backend(ModelConfig(attn_impl='flash'), TemplateConfig(padding_free=True), True)
    _check_megatron_attn_backend(ModelConfig(attn_impl='unfused'), TemplateConfig(padding_free=False), True)


def test_pipeline_layout_and_tp_overlap_gates():
    """decoder first/last layer overrides need pp>1; freeze_parameters_ratio refuses
    megatron PP; tp_comm_overlap needs sequence_parallel; selective recompute refuses a method."""
    distributed = DistributedConfig(backend='megatron', decoder_first_pipeline_num_layers=2)
    with pytest.raises(ValueError, match='pipeline_model_parallel_size > 1'):
        _check_pipeline_decoder_layers(distributed, True)
    distributed = DistributedConfig(
        backend='megatron', pipeline_model_parallel_size=2, decoder_first_pipeline_num_layers=2)
    _check_pipeline_decoder_layers(distributed, True)

    from swift.dev.config.validate import _check_freeze_ratio_pp
    with pytest.raises(ValueError, match='freeze_parameters_ratio'):
        _check_freeze_ratio_pp(
            TrainConfig(freeze_parameters_ratio=0.1),
            DistributedConfig(backend='megatron', pipeline_model_parallel_size=2), True, None)

    with pytest.raises(ValueError, match='sequence_parallel'):
        _check_tp_comm_overlap(DistributedConfig(backend='megatron', tp_comm_overlap=True), True)

    with pytest.raises(ValueError, match='selective'):
        _check_selective_recompute(
            DistributedConfig(backend='megatron', recompute_granularity='selective', recompute_method='uniform'), True)


def test_fp4_fp8_quantization_matrix():
    """format-adjacent knobs need the format; the format is megatron-only;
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


# --- data / optimizer / checkpoint ------------------------------------------


def test_padding_free_needs_flash_attn():
    """padding_free / packing on the transformers backend requires a flash kernel; None
    and sdpa are both refused."""
    from swift.dev.config.validate import _check_padding_free_attn
    for attn in (None, 'sdpa', 'eager'):
        with pytest.raises(ValueError, match='flash attention'):
            _check_padding_free_attn(
                ModelConfig(attn_impl=attn), TemplateConfig(padding_free=True), DatasetConfig(), False)
    _check_padding_free_attn(
        ModelConfig(attn_impl='flash_attn'), TemplateConfig(padding_free=True), DatasetConfig(), False)
    _check_padding_free_attn(ModelConfig(attn_impl=None), TemplateConfig(padding_free=True), DatasetConfig(),
                             True)  # the megatron path has its own check


def test_data_knob_conflicts():
    """group_by_length refuses padding_free/packing/streaming/lazy; lazy_tokenize refuses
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


def test_preference_packing_is_refused_by_validation():
    for rl_type in ('dpo', 'kto', 'cpo', 'orpo', 'simpo', 'rm'):
        with pytest.raises(ValueError, match='streaming packing'):
            _check_preference_data_mode(DatasetConfig(streaming=True, packing=True), RLConfig(rl_type=rl_type))
    with pytest.raises(ValueError, match='does not support packing'):
        _check_preference_data_mode(DatasetConfig(packing=True), RLConfig(rl_type='kto'))
    for rl_type in ('dpo', 'cpo', 'orpo', 'simpo', 'rm'):
        _check_preference_data_mode(DatasetConfig(packing=True), RLConfig(rl_type=rl_type))
    _check_preference_data_mode(DatasetConfig(packing=True), RLConfig(rl_type='grpo'))
    for rl_type in ('dpo', 'kto', 'cpo', 'orpo', 'simpo', 'rm'):
        _check_preference_data_mode(DatasetConfig(streaming=True, packing=False), RLConfig(rl_type=rl_type))
    _check_preference_data_mode(DatasetConfig(streaming=True, packing=True), None)


def test_optimizer_knob_gates():
    """GaLore refuses an adapter tuner and the unimplemented legacy knobs; LoRA+ needs a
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
    """save_strategy 'best' is offline-only (the online RL family runs no eval pass) and needs an
    eval to run; resume_only_model=false without a resume point would silently start from scratch;
    async_save refuses push_to_hub; transformers refuses the megatron-only selective save/load
    knobs; megatron pins safetensors; ppo needs limit>=2."""
    training = {'training': True}
    online = RLConfig(rl_type='grpo')

    # Offline: every strategy is accepted (epoch saves from the epoch loop, best from the eval).
    for strategy in ('steps', 'epoch', 'no', 'best'):
        _check_checkpoint_runtime(
            TrainConfig(eval_strategy='steps'), CheckpointConfig(save_strategy=strategy), DistributedConfig(), None,
            None, False, **training)

    # Online: epoch saves at the delivery boundary, steps/no as before; only best is refused.
    for strategy in ('steps', 'epoch', 'no'):
        _check_checkpoint_runtime(
            TrainConfig(eval_strategy='no'), CheckpointConfig(save_strategy=strategy), DistributedConfig(), None,
            online, False, **training)
    with pytest.raises(ValueError, match='runs no evaluation pass'):
        _check_checkpoint_runtime(
            TrainConfig(eval_strategy='no'), CheckpointConfig(save_strategy='best'), DistributedConfig(), None, online,
            False, **training)

    # best with no eval to improve on would never save anything.
    with pytest.raises(ValueError, match='nothing would ever be saved'):
        _check_checkpoint_runtime(
            TrainConfig(eval_strategy='no'), CheckpointConfig(save_strategy='best'), DistributedConfig(), None, None,
            False, **training)

    checkpoint = _explicit(CheckpointConfig(resume_only_model=False), 'resume_only_model')
    with pytest.raises(ValueError, match='silently start from scratch'):
        _check_checkpoint_runtime(TrainConfig(), checkpoint, DistributedConfig(), None, None, False, **training)

    with pytest.raises(ValueError, match='push_to_hub'):
        _check_checkpoint_runtime(TrainConfig(), CheckpointConfig(async_save=True, push_to_hub=True),
                                  DistributedConfig(), None, None, False, **training)

    checkpoint = _explicit(CheckpointConfig(no_save_rng=True), 'no_save_rng')
    with pytest.raises(NotImplementedError, match='selectively omit'):
        _check_checkpoint_runtime(TrainConfig(), checkpoint, DistributedConfig(backend='hf'), None, None, False,
                                  **training)

    with pytest.raises(NotImplementedError, match='safetensors'):
        _check_checkpoint_runtime(TrainConfig(), CheckpointConfig(save_safetensors=False),
                                  DistributedConfig(backend='megatron'), None, None, True, **training)

    with pytest.raises(ValueError, match='save_total_limit >= 2'):
        _check_checkpoint_runtime(TrainConfig(), CheckpointConfig(save_total_limit=1), DistributedConfig(backend='hf'),
                                  None, RLConfig(rl_type='ppo'), False, **training)
    _check_checkpoint_runtime(TrainConfig(), CheckpointConfig(), DistributedConfig(backend='hf'), None, None, False,
                              **training)


def test_save_total_limit_bounds():
    """limit < 1 refused; async_save conflicts with the rolling delete (cannot tell whether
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
    """a ref model passed to an algorithm that never loads one is refused; ref_adapters
    without a ref model is refused; padding_free/packing is wired for every RLHF type including
    ppo/gkd; an unwired algorithm is still refused; RL requires right padding."""
    with pytest.raises(ValueError, match='ref_adapters requires'):
        _check_rl_ref_model(None, RLConfig(rl_type='dpo', ref_adapters=['a']))
    with pytest.raises(ValueError, match='not used by rl_type'):
        _check_rl_ref_model(TunerConfig(tuner='lora'), RLConfig(rl_type='cpo', ref_model='m'))
    _check_rl_ref_model(None, RLConfig(rl_type='dpo', ref_model='m'))

    # LoRA + sync_ref_model + explicit ref_model is the legal separate-frozen-reference lane;
    # a stray ref without sync is refused, and beta=0 drops uses_ref even under sync.
    lora = TunerConfig(tuner='lora')
    _check_rl_ref_model(lora, RLConfig(rl_type='grpo', beta=0.04, sync_ref_model=True, ref_model='m'))
    with pytest.raises(ValueError, match='not used by rl_type'):
        _check_rl_ref_model(lora, RLConfig(rl_type='grpo', beta=0.04, ref_model='m'))
    with pytest.raises(ValueError, match='not used by rl_type'):
        _check_rl_ref_model(lora, RLConfig(rl_type='grpo', beta=0.0, sync_ref_model=True, ref_model='m'))
    _check_rl_ref_model(lora, RLConfig(rl_type='grpo', beta=0.04, ref_adapters=['a'], ref_model='m'))

    # ppo/gkd implement the variable-length training path, so padding_free AND packing
    # are legal for them.
    for rl_type in ('ppo', 'gkd', 'grpo'):
        _check_rl_padding_free(TemplateConfig(padding_free=True), DatasetConfig(), RLConfig(rl_type=rl_type))
        _check_rl_padding_free(TemplateConfig(), DatasetConfig(packing=True), RLConfig(rl_type=rl_type))
    # an algorithm outside the wired set is still refused fail-closed, naming the feature.
    with pytest.raises(ValueError, match='does not support padding_free'):
        _check_rl_padding_free(TemplateConfig(padding_free=True), DatasetConfig(), RLConfig(rl_type='not_a_real_algo'))
    with pytest.raises(ValueError, match='does not support packing'):
        _check_rl_padding_free(TemplateConfig(), DatasetConfig(packing=True), RLConfig(rl_type='not_a_real_algo'))
    # An SP policy with a value-head critic is accepted: the critic shards the same whole batch on
    # its own mesh and the collected values align by sample order.
    from swift.dev.config.validate import _check_rl_sequence_parallel
    _check_rl_sequence_parallel(ModelConfig(), TemplateConfig(sequence_parallel_size=2), DatasetConfig(),
                                DistributedConfig(parallel_spec='dp2'), RLConfig(rl_type='ppo'), False)

    with pytest.raises(ValueError, match='padding_side="right"'):
        _check_rl_padding_side(TemplateConfig(padding_side='left'), RLConfig(rl_type='dpo'))
    _check_rl_padding_side(TemplateConfig(padding_side='right'), RLConfig(rl_type='dpo'))

    # actor_param_dtype reaches one place (the online recipes' build_model call); every run that would
    # not read it refuses instead of training on as if the knob had landed.
    with pytest.raises(ValueError, match='main_params_dtype'):
        _check_rl_param_dtype(
            RLConfig(rl_type='grpo', actor_param_dtype='bfloat16'), TunerConfig(tuner='lora'),
            DistributedConfig(backend='megatron'), True)
    with pytest.raises(ValueError, match='server owns'):
        _check_rl_param_dtype(
            RLConfig(rl_type='grpo', actor_param_dtype='bfloat16'), TunerConfig(tuner='lora'),
            DistributedConfig(mode='remote'), False)
    with pytest.raises(ValueError, match='pins no parameter dtype'):
        _check_rl_param_dtype(
            RLConfig(rl_type='dpo', actor_param_dtype='bfloat16'), TunerConfig(tuner='lora'), DistributedConfig(),
            False)
    with pytest.raises(ValueError, match='full-parameter policy'):
        _check_rl_param_dtype(RLConfig(rl_type='grpo', actor_param_dtype='bfloat16'), None, DistributedConfig(), False)
    _check_rl_param_dtype(
        RLConfig(rl_type='grpo', actor_param_dtype='bfloat16'), TunerConfig(tuner='lora'), DistributedConfig(), False)
    _check_rl_param_dtype(RLConfig(rl_type='dpo'), None, DistributedConfig(backend='megatron'), True)


def test_eval_and_logging_gates(monkeypatch):
    """predict_with_generate needs an eval_dataset; the transformers eval sampler refuses
    SP; vllm/sglang eval needs ray; eval_iters is -1 or positive; report_to refuses unknown
    trackers and 'none' mixed with an active one; swanlab email needs its fields."""
    monkeypatch.delenv('WORLD_SIZE', raising=False)
    monkeypatch.setenv('WORLD_SIZE', '1')
    with pytest.raises(ValueError, match='eval_dataset'):
        _check_eval_generation(TrainConfig(predict_with_generate=True), TemplateConfig(), DistributedConfig())

    with pytest.raises(ValueError, match='sequence_parallel'):
        _check_eval_generation(
            TrainConfig(predict_with_generate=True, eval_dataset=['arc']), TemplateConfig(sequence_parallel_size=2),
            DistributedConfig())
    with pytest.raises(NotImplementedError, match='mode'):
        _check_eval_generation(
            TrainConfig(predict_with_generate=True, eval_dataset=['arc'], eval_sampler_backend='vllm'),
            TemplateConfig(), DistributedConfig(mode='local'))

    with pytest.raises(ValueError, match='eval_iters'):
        _check_eval_iters(TrainConfig(eval_iters=0))
    _check_eval_iters(TrainConfig(eval_iters=-1))
    _check_eval_iters(TrainConfig(eval_iters=5))

    with pytest.raises(ValueError, match='Unsupported.*report_to'):
        _check_logging(LoggingConfig(report_to=['mlflow']))
    with pytest.raises(ValueError, match='cannot combine'):
        _check_logging(LoggingConfig(report_to=['none', 'tensorboard']))
    with pytest.raises(ValueError, match='SwanLab email'):
        _check_logging(LoggingConfig(logging_strategy='steps', logging_steps=5, swanlab_notification_method='email'))
    _check_logging(LoggingConfig(report_to=['tensorboard'], logging_steps=5))


def test_infer_store_and_multi_turn_surface():
    """a non-incremental store_format refuses resume; validate_multi_turn passes a sane surface."""
    from swift.dev.config import InferConfig
    with pytest.raises(ValueError, match='cannot be combined with resume'):
        validate_infer_config(InferConfig(store_format='arrow', resume=True))
    validate_infer_config(InferConfig(store_format='jsonl', resume=True))
    validate_multi_turn_config(RolloutConfig(max_turns=4, max_trajectory_tokens=1024))


# --- orchestration / dispatch -------------------------


def test_sft_full_orchestration_smoke(tmp_path):
    """process_and_validate_configs runs every process derivation and every
    validate check over a parsed sft config set -- the last gate before a real run. A local model
    directory keeps the hub off; no accelerator is touched (resolve stops before weights)."""
    from swift.dev.cli.sft import parse_sft_configs
    from swift.dev.config import process_and_validate_configs

    model_dir = tmp_path / 'model'
    model_dir.mkdir()
    configs = parse_sft_configs([
        '--model',
        str(model_dir),
        '--load_args',
        'false',
        '--dataset',
        'd',
        '--output_dir',
        str(tmp_path / 'out'),
        '--logging_strategy',
        'steps',
        '--logging_steps',
        '5',
    ])
    process_and_validate_configs(configs)
    # the orchestration wrote its versioned output dir -- read it back from disk, not memory
    output = configs['checkpoint_config'].output_dir
    assert os.path.isdir(output) and str(tmp_path / 'out') in output

    # and the orchestration really runs validate_configs: a backend-illegal knob in the same
    # argv shape must be refused HERE, not silently pass into the run
    configs = parse_sft_configs([
        '--model',
        str(model_dir),
        '--load_args',
        'false',
        '--dataset',
        'd',
        '--output_dir',
        str(tmp_path / 'out2'),
        '--logging_strategy',
        'steps',
        '--logging_steps',
        '5',
        '--tensor_model_parallel_size',
        '2',
    ])
    with pytest.raises(ValueError, match='only implemented by the megatron backend'):
        process_and_validate_configs(configs)


def test_changed_fields_reports_only_user_touched():
    """with no _explicit_fields the diff-vs-defaults path lists what differs; once the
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

    # Construction records the same for a programmatic holder: a named field counts even at its
    # default, a positional binds by declaration order, and a deepcopy keeps the record.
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
    """None or a run without to_cached_dataset skips the store check; the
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
    """_check_backend_specific dispatches on the backend -- a transformers run refuses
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
    _check_backend_specific(
        ModelConfig(model='m'),
        DatasetConfig(dataset=['d']),
        TrainConfig(),
        DistributedConfig(backend=backend),
        is_megatron,
        tuner_config=None)


# --- _check_remote_rl (mode='remote' + RL: the client-port guard set) ---------------------


def test_remote_rl_refuses_only_the_local_fabric_gaps():
    """mode='remote' + RL refuses exactly the local-fabric gaps with no client port: the
    in-process replay engines, the EMA reference sync, the colocate / elastic devices, and the
    delta weight transports. Multi-turn rollout / tools are NOT refused: the rollout, its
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
    """EVERY rl_type passes with default knobs -- the policy, the critic, the frozen reference /
    teacher / reward models are each a served-model handle. A run WITH a rollout needs an
    adapter (full-parameter is refused by ``_check_remote_mode``), so the default here is lora."""
    for rl_type in ('grpo', 'ppo', 'rft', 'gkd', 'dpo', 'kto', 'cpo', 'orpo', 'simpo', 'rm'):
        _check_remote_rl(RLConfig(rl_type=rl_type), RolloutConfig())


def test_remote_rl_multi_turn_boundary_and_missing_rollout():
    """Remote multi-turn is supported: the rollout, sandbox env and driver run in-process in the
    client, sampling each turn through HTTPSampler, so max_turns>1 and tools pass for grpo/ppo.
    max_turns=None and single-turn pass too; a None rollout_config (the offline preference
    family) must not dereference the rollout guards."""
    for rl_type in ('grpo', 'ppo'):
        _check_remote_rl(RLConfig(rl_type=rl_type), RolloutConfig(max_turns=None))
        _check_remote_rl(RLConfig(rl_type=rl_type), RolloutConfig(max_turns=1))
        _check_remote_rl(RLConfig(rl_type=rl_type), RolloutConfig(max_turns=4))
        _check_remote_rl(RLConfig(rl_type=rl_type), RolloutConfig(max_turns=1, tools=['sandbox']))
        _check_remote_rl(RLConfig(rl_type=rl_type), RolloutConfig(max_turns=4, tools=['sandbox']))
    for rl_type in ('dpo', 'kto', 'rm'):
        _check_remote_rl(RLConfig(rl_type=rl_type), None)


def test_remote_rl_refuses_the_interrupted_ppo_resume():
    """A remote PPO resume cannot find its step-aligned critic, which lives in its own
    server-side training run with no policy->value association crossing the protocol. The
    full-parameter refusal is recipe-wide and lives in ``_check_remote_mode``
    (test_validate_guards)."""
    with pytest.raises(ValueError, match='PPO resume'):
        _check_remote_rl(
            RLConfig(rl_type='ppo'), RolloutConfig(), CheckpointConfig(resume_from_checkpoint='/ckpts/step-10'))
    # No resume requested is not a resume.
    _check_remote_rl(RLConfig(rl_type='ppo'), RolloutConfig(), CheckpointConfig())


def test_sharding_strategy_without_megatron_fsdp_is_loud(caplog):
    """data_parallel_sharding_strategy is read only by mcore's Megatron-FSDP adapter; the plain
    DDP wrapper ignores it, so a megatron run without use_megatron_fsdp must warn that the named
    ZeRO level has no effect (parameters would silently replicate)."""
    import logging

    with caplog.at_level(logging.WARNING):
        _check_megatron_fsdp(DistributedConfig(backend='megatron'), True)
    assert 'has no effect without use_megatron_fsdp' in caplog.text

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        _check_megatron_fsdp(DistributedConfig(backend='megatron', data_parallel_sharding_strategy='no_shard'), True)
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


def test_reference_sync_compares_the_layouts_axis_by_axis():
    """A written ref_parallel_spec has to describe the policy's layout on every axis: one left out
    counts as 1, so 'tp2' does not match a 'tp2dp2' policy."""
    distributed = DistributedConfig(backend='megatron', parallel_spec='tp2dp2')
    synced = dict(rl_type='grpo', sync_ref_model=True, beta=0.04)
    _check_reference_sync(RLConfig(**synced, ref_parallel_spec='dp2tp2'), distributed)
    for written in ('tp2', 'tp2cp2', 'dp4tp2'):
        with pytest.raises(ValueError, match='match the policy layout'):
            _check_reference_sync(RLConfig(**synced, ref_parallel_spec=written), distributed)
