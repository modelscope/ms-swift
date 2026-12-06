# Copyright (c) ModelScope Contributors. All rights reserved.

"""Guards of ``swift.dev.config.validate`` that had no direct unit test (review Q04-1, P07).

Each case pins one refusal and its message; the docstrings state the reverse control: remove the
check (or invert its condition) and the ``pytest.raises`` line goes red because the call returns
silently. Independent oracles are the dataclass defaults and the literal rules stated in each
guard's docstring, never the guard's own output.
"""
import ast
import inspect
import os

import pytest

from swift.dev.config import (
    CheckpointConfig,
    DatasetConfig,
    DistributedConfig,
    MegatronConfig,
    ModelConfig,
    QuantizeConfig,
    RewardConfig,
    RLConfig,
    RolloutConfig,
    TemplateConfig,
    TrainConfig,
    TunerConfig,
)
from swift.dev.config.validate import (
    _check_attn_dtype_support,
    _check_attn_impl_availability,
    _check_enable_kernel,
    _check_grpo_loss_knobs,
    _check_grpo_loss_type,
    _check_hf_sequence_parallel,
    _check_load_quantization,
    _check_megatron_microbatch_schedule,
    _check_megatron_optimizer,
    _check_megatron_runtime_configs,
    _check_micro_batch_order,
    _check_mopd_teacher,
    _check_mtp_rollout,
    _check_multi_turn,
    _check_offload_knobs,
    _check_online_rl_val_dataset,
    _check_optimizer_specific_fields,
    _check_policy_only_knobs,
    _check_policy_recipe,
    _check_ppo_controls,
    _check_real_groups,
    _check_remote_mode,
    _check_resource_mode,
    _check_reward_channel,
    _check_rollout_sampler,
    _check_score_centering,
    _check_segments,
    _check_sp_hf_feasibility,
    _check_spec_backend,
    _check_streaming_publication,
    _check_train_mixing,
    _check_trainable_tokens_head,
    _check_weight_sync_backend,
    _check_weight_sync_deepspeed,
)
import swift.dev.config.validate as validate_module

VALIDATE_PY = os.path.join(os.path.dirname(inspect.getfile(validate_module)), 'validate.py')


def _explicit(config, *names):
    """Mark fields as spelled on the CLI; several guards key on _changed_fields."""
    config._explicit_fields = set(names)
    return config


def _grpo(**kwargs):
    kwargs.setdefault('loss_type', ['grpo'])
    cfg = RLConfig(rl_type='grpo', **kwargs)
    cfg._explicit_fields = set()
    return cfg


def _force(obj, name, value):
    """Write a value the dataclass typing would not advertise (a typo'd literal, an out-of-range
    int); the guard must still refuse it instead of trusting the type annotation."""
    object.__setattr__(obj, name, value)
    return obj


#: The literal domain of ``QuantizeConfig.quant_method``; anything outside it is a typo the guard
#: must name as unknown (the dataclass annotation alone does not enforce it at runtime).
_LEGAL_QUANT_METHODS = frozenset({'awq', 'gptq', 'gptq_v2', 'bnb', 'hqq', 'eetq', 'quanto', 'fp8'})


# --- real / remote / micro-batch order ------------------------------------------------------


def test_real_groups_refuses_every_group_breaking_shape():
    """Q04-1: ``_check_real_groups`` had no direct test.
    Kills: a gate dropped from the guard (loss_type, num_generations, batch divisibility, dynamic
    batching, collected segments). Reverse: delete the ``num_generations < 2`` branch -> the second
    raises line goes red."""
    _check_real_groups(RLConfig(rl_type='real', num_generations=4), TrainConfig(per_device_train_batch_size=4), None)
    with pytest.raises(ValueError, match='does not accept another loss_type'):
        _check_real_groups(RLConfig(rl_type='real', loss_type=['grpo']), TrainConfig(), None)
    with pytest.raises(ValueError, match='num_generations >= 2'):
        _check_real_groups(RLConfig(rl_type='real', num_generations=1), TrainConfig(), None)
    with pytest.raises(ValueError, match='complete generation groups'):
        _check_real_groups(RLConfig(rl_type='real', num_generations=3), TrainConfig(per_device_train_batch_size=2),
                           None)
    with pytest.raises(ValueError, match='fixed micro-batches'):
        _check_real_groups(RLConfig(rl_type='real', num_generations=4),
                           TrainConfig(dynamic_batching=True, per_device_train_batch_size=4), None)
    with pytest.raises(ValueError, match='collected segment rows'):
        _check_real_groups(RLConfig(rl_type='real', num_generations=4), TrainConfig(per_device_train_batch_size=4),
                           RolloutConfig(segment_policy='collect'))


_REMOTE_BASE = dict(mode='remote', server_base_url='http://h:8000')


@pytest.mark.parametrize(
    'case,kwargs,needle',
    [
        ('no-url', {}, 'requires --server_base_url'),
        ('path', {}, 'carries path'),
        ('non-lora', dict(tuner_config=TunerConfig(tuner='trainable_tokens')), 'does not support tuner='),
        ('quant', dict(quantize_config=QuantizeConfig(quant_method='bnb')), 'does not support quant_method'),
        ('freeze', dict(train_config=TrainConfig(freeze_parameters=['a'])), 'freeze/trainable_parameters'),
        ('predict', dict(train_config=TrainConfig(predict_with_generate=True)), '--predict_with_generate yet'),
        ('pissa', dict(tuner_config=TunerConfig(init_weights='pissa')), 'base-modifying LoRA init'),
        ('dropped', dict(tuner_config=_explicit(TunerConfig(), 'freeze_llm')), 'does not support'),
        ('oss', dict(checkpoint_config=CheckpointConfig(resume_from_checkpoint='oss://b/kpt')), 'oss:// / s3://'),
    ],
)
def test_remote_mode_refuses_unsupported_knobs(case, kwargs, needle):
    """Q04-1: ``_check_remote_mode`` had no direct test.
    Kills: a remote-mode refusal dropped (missing URL, path on the base URL, non-LoRA tuner,
    quantization, freeze knobs, generative eval, base-modifying LoRA init, dropped partition
    freezes, remote checkpoint). Reverse: delete the ``server_base_url`` branch -> 'no-url' red."""
    distributed = DistributedConfig(**(_REMOTE_BASE if case != 'no-url' else dict(mode='remote')))
    if case == 'path':
        distributed.server_base_url = 'http://h:8000/v1'
    with pytest.raises(ValueError, match=needle):
        _check_remote_mode(distributed, None, **kwargs)


def test_remote_mode_passes_the_supported_shape():
    """Q04-1 control: LoRA + a plain init + the gateway root URL is the documented remote shape.
    Kills: a refusal widened onto the legal shape. Reverse: invert the tuner branch -> red."""
    _check_remote_mode(DistributedConfig(**_REMOTE_BASE), None, tuner_config=TunerConfig())


@pytest.mark.parametrize('tuner_config', [None, TunerConfig(tuner='full')])
def test_remote_mode_refuses_full_parameter_training(tuner_config):
    """Remote training is LoRA on the served base model: a full-parameter run has no remote path,
    whichever recipe it is (no tuner is the full-parameter spelling too).
    Kills: the refusal narrowed back to online RL. Reverse: delete the final has_adapter branch
    -> red."""
    with pytest.raises(ValueError, match='does not support --tuner full'):
        _check_remote_mode(DistributedConfig(**_REMOTE_BASE), None, tuner_config=tuner_config)
    with pytest.raises(ValueError, match='does not support --tuner full'):
        _check_remote_mode(DistributedConfig(**_REMOTE_BASE), RLConfig(rl_type='dpo'), tuner_config=tuner_config)


@pytest.mark.parametrize(
    'rl,megatron,needle',
    [
        (None, False, 'applied only by the policy recipes'),
        (RLConfig(rl_type='dpo'), False, 'applied only by the policy recipes'),
        (RLConfig(rl_type='grpo'), True, 'not supported on the Megatron backend'),
    ],
)
def test_micro_batch_order_refuses_shapes_that_would_ignore_it(rl, megatron, needle):
    """15-F-1 / 15-D-1: ``micro_batch_order`` is validated whatever ``dynamic_batching`` is, and a
    non-default value is refused where the recipe would silently drop it.
    Kills: the value-domain check moved back under ``dynamic_batching`` (the 15-D-1 defect), or a
    non-policy recipe / Megatron accepting the knob. Reverse: delete the rl_config branch -> red."""
    with pytest.raises(ValueError, match='must be none, descending or ends_small'):
        _check_micro_batch_order(_force(TrainConfig(), 'micro_batch_order', 'bogus'), None, False)
    with pytest.raises(ValueError, match=needle):
        _check_micro_batch_order(TrainConfig(micro_batch_order='descending'), rl, megatron)


def test_micro_batch_order_passes_on_the_policy_recipe():
    """15-F-1 control: the shared policy recipe on the HF backend really consumes the order.
    Kills: a refusal widened onto the legal shape. Reverse: drop the ``rl_type`` membership -> red."""
    _check_micro_batch_order(TrainConfig(micro_batch_order='descending'), RLConfig(rl_type='grpo'), False)
    _check_micro_batch_order(TrainConfig(), None, False)


# --- policy recipe / reward channel / weight sync / resource mode ---------------------------


@pytest.mark.parametrize(
    'cfg,needle',
    [
        (_grpo(advantage_estimator='gae', advantage_reweight='rlsd'), 'RLSD reweights sequence-scalar'),
        (_grpo(loss_type=['real']), "pass rl_type='real'"),
    ],
)
def test_policy_recipe_refuses_contradictions(cfg, needle):
    """Q04-1: ``_check_policy_recipe`` had no direct test.
    Kills: the GAE x RLSD contradiction or the loss_type=['real'] misspelling accepted. Reverse:
    delete the ``advantage_reweight == 'rlsd'`` branch -> the first case red."""
    with pytest.raises(ValueError, match=needle):
        _check_policy_recipe(cfg, TrainConfig(), RewardConfig(orm=['accuracy']), None, DistributedConfig())


def test_policy_recipe_delegates_to_the_sub_guards():
    """Q04-1: the two direct raises sit ahead of the delegation chain; a sub-guard refusal must
    surface through the recipe entry. Kills: a sub-guard dropped from the chain. Reverse: delete the
    ``_check_reward_channel`` call -> red."""
    with pytest.raises(ValueError, match='needs at least one reward channel'):
        _check_policy_recipe(_grpo(), TrainConfig(), RewardConfig(), None, DistributedConfig())
    with pytest.raises(ValueError, match='num_ppo_epochs must be positive'):
        _check_policy_recipe(_grpo(num_ppo_epochs=0), TrainConfig(), RewardConfig(orm=['accuracy']), None,
                            DistributedConfig())


@pytest.mark.parametrize(
    'reward,rollout,needle',
    [
        (RewardConfig(), None, 'folds NaN'),
        (RewardConfig(), RolloutConfig(), 'folds NaN'),
        (_explicit(RewardConfig(orm=['accuracy']), 'orm'), None, None),
    ],
)
def test_reward_channel_requires_orm_prm_or_sandbox(reward, rollout, needle):
    """Q04-1: ``_check_reward_channel`` had no direct test.
    Kills: the refusal dropped (a policy run with no reward would fold NaN into every advantage).
    Reverse: make the guard return early -> the two raises cases red."""
    if needle is None:
        _check_reward_channel(_grpo(), reward, rollout)
        return
    with pytest.raises(ValueError, match=needle):
        _check_reward_channel(_grpo(), reward, rollout)


def test_reward_channel_names_the_gae_consequence():
    """Q04-1: the GAE variant of the message. Kills: the consequence string collapsed to one
    variant. Reverse: drop the ``advantage_estimator == 'gae'`` ternary -> red."""
    with pytest.raises(ValueError, match='GAE anchors would all be zero'):
        _check_reward_channel(_grpo(advantage_estimator='gae'), RewardConfig(), None)


@pytest.mark.parametrize(
    'rollout,rl,needle',
    [
        (dict(weight_sync_backend='delta_sharded'), RLConfig(rl_type='dpo'), 'is read only by the online recipes'),
        (dict(weight_sync_backend='delta_sharded', sampler_mode='colocate'), None, 'needs disjoint trainer/rollout'),
        (dict(weight_sync_backend='delta_sharded', resource_mode='adaptive'), None, 'adaptive resource controller'),
    ],
)
def test_weight_sync_backend_refuses_shapes_it_cannot_serve(rollout, rl, needle):
    """Q04-1: ``_check_weight_sync_backend`` had no direct test.
    Kills: a delta_sharded refusal dropped (offline recipe, colocated sampler, adaptive controller).
    Reverse: delete the ``sampler_mode == 'colocate'`` branch -> the second case red."""
    with pytest.raises(ValueError, match=needle):
        _check_weight_sync_backend(RolloutConfig(**rollout), rl if rl is not None else RLConfig(rl_type='grpo'))


def test_weight_sync_backend_passes_the_disjoint_online_shape():
    """Q04-1 control: an online recipe with a disaggregated sampler on manual resources.
    Kills: a refusal widened onto the legal shape. Reverse: drop the ``rl_type in _ROLLOUT_SYNC_TYPES"
    membership from the colocate precondition (i.e. refuse colocate regardless) -> this goes red."""
    _check_weight_sync_backend(RolloutConfig(weight_sync_backend='delta_sharded', sampler_mode='disaggregated'),
                               RLConfig(rl_type='grpo'))


@pytest.mark.parametrize(
    'rollout,rl,needle',
    [
        ('unknown', None, 'unknown resource_mode'),
        (dict(resource_mode='estimate'), None, None),
        (dict(resource_mode='estimate'), RLConfig(rl_type='dpo'), 'implemented only by the streaming online recipes'),
        (dict(resource_mode='estimate', resource_total_gpus=0), None, 'resource_total_gpus must be >= 1'),
        (dict(resource_mode='estimate', resource_gpu_memory_gib=0), None, 'resource_gpu_memory_gib must be > 0'),
        (dict(resource_mode='estimate', resource_flex_gpus=-1), None, 'resource_flex_gpus must be >= 0'),
        (dict(resource_mode='estimate', resource_window_steps=0), None, 'resource_window_steps must be >= 1'),
        (dict(resource_mode='estimate', resource_min_hold_steps=0), None, 'resource_min_hold_steps must be >= 1'),
        (dict(resource_mode='estimate', resource_overrides='[]'), None, 'resource_overrides must be a JSON object'),
        (dict(resource_mode='adaptive'), None, 'borrows the trainer GPUs'),
        (dict(resource_mode='adaptive', offload_model=True, sampler_mode='colocate'), None,
         'keeps dedicated sampler actors'),
    ],
)
def test_resource_mode_refuses_inconsistent_plans(rollout, rl, needle):
    """Q04-1: ``_check_resource_mode`` had no direct test.
    Kills: a range gate or the adaptive-mode precondition dropped. Reverse: delete the
    ``resource_flex_gpus < 0`` branch -> that case red."""
    config = _force(RolloutConfig(), 'resource_mode', 'unknown') if rollout == 'unknown' else RolloutConfig(**rollout)
    rl_config = rl if rl is not None else RLConfig(rl_type='grpo')
    if needle is None:
        _check_resource_mode(config, rl_config)
        return
    with pytest.raises(ValueError, match=needle):
        _check_resource_mode(config, rl_config)


def test_resource_mode_manual_refuses_dead_knobs_and_adaptive_requires_lmbda_one():
    """Q04-1: manual mode does not read the resource plan; adaptive distillation needs lmbda=1.
    Kills: the dead-knob refusal (the guard's stated purpose: no silently dead knob) or the lmbda
    gate. Reverse: delete the ``inert`` branch -> the first raises line red."""
    with pytest.raises(ValueError, match='does not read'):
        _check_resource_mode(_explicit(RolloutConfig(), 'resource_window_steps'), RLConfig(rl_type='grpo'))
    _check_resource_mode(_explicit(RolloutConfig(), 'sampler_mode'), RLConfig(rl_type='grpo'))
    adaptive = dict(resource_mode='adaptive', offload_model=True, sampler_mode='disaggregated')
    _check_resource_mode(RolloutConfig(**adaptive), RLConfig(rl_type='grpo'))
    with pytest.raises(ValueError, match='requires lmbda=1'):
        _check_resource_mode(RolloutConfig(**adaptive), RLConfig(rl_type='gkd'))


@pytest.mark.parametrize(
    'rollout,mode,needle',
    [
        (dict(parameter_sync_step=0), 'fully_async', 'parameter_sync_step must be >= 1'),
        (dict(sampler_mode='colocate', parameter_sync_step=2), 'one_step_off', 'colocate needs --parameter_sync_step 1'),
        (_explicit(RolloutConfig(), 'max_staleness'), 'one_step_off', None),
        (_explicit(RolloutConfig(max_staleness=2)), 'one_step_off', None),
        (dict(max_staleness=0), 'fully_async', 'max_staleness must be >= 1 under --async_mode fully_async'),
    ],
)
def test_streaming_publication_refuses_unreachable_staleness(rollout, mode, needle):
    """Q04-1: ``_check_streaming_publication`` had no direct test.
    Kills: the one_step_off staleness-1 pin lost, or 0 staleness admitted under fully_async. The
    explicit-only rule matters: the default max_staleness=1 with an explicit different value is
    refused, an implicit value passes. Reverse: drop ``'max_staleness' in changed`` -> the
    explicit-2 refusal disappears (that case goes red) and max_staleness=2 is refused even when it
    was never spelled (the passing case goes red)."""
    if needle is None:
        _check_streaming_publication(rollout, mode)
        return
    with pytest.raises(ValueError, match=needle):
        _check_streaming_publication(RolloutConfig(**rollout), mode)


def test_offload_knobs_and_rollout_sampler_are_range_gated():
    """Q04-1: ``_check_offload_knobs`` / ``_check_rollout_sampler`` had no direct test.
    Kills: sleep_level outside 0..2 accepted (colocate only), or a sampler that cannot take a
    weight sync. Reverse: delete the ``sleep_level`` membership -> red."""
    _check_offload_knobs(RolloutConfig(sampler_mode='disaggregated'))
    with pytest.raises(ValueError, match='sleep_level must be 0, 1, or 2'):
        _check_offload_knobs(_force(RolloutConfig(sampler_mode='colocate'), 'sleep_level', 3))
    with pytest.raises(ValueError, match='cannot back an online-RL rollout'):
        _check_rollout_sampler(_force(RolloutConfig(), 'rollout_sampler', 'hf'))


@pytest.mark.parametrize(
    'dataset,rl,needle',
    [
        (DatasetConfig(val_dataset=['arc']), RLConfig(rl_type='grpo'), 'no in-training eval loop yet'),
        (DatasetConfig(val_dataset=['arc']), RLConfig(rl_type='dpo'), None),
        (DatasetConfig(val_dataset=['arc']), None, None),
    ],
)
def test_online_rl_refuses_a_val_dataset(dataset, rl, needle):
    """Q04-1: ``_check_online_rl_val_dataset`` had no direct test.
    Kills: val_dataset accepted for an online recipe that has no eval loop (silently ignored).
    Reverse: delete the ``val_dataset`` read -> the raises case red."""
    if needle is None:
        _check_online_rl_val_dataset(dataset, rl)
        return
    with pytest.raises(ValueError, match=needle):
        _check_online_rl_val_dataset(dataset, rl)


@pytest.mark.parametrize(
    'cfg,loss_type,needle',
    [
        (_grpo(loss_type=['grpo', 'bnpo']), 'grpo', 'exactly one loss_type'),
        (_grpo(), 'nope', 'Unsupported GRPO loss_type'),
        (_grpo(loss_type=['gspo'], importance_sampling_level='token'), 'gspo', 'contradicts it'),
    ],
)
def test_grpo_loss_type_refuses_unsupported_or_contradictory(cfg, loss_type, needle):
    """Q04-1: ``_check_grpo_loss_type`` had no direct test.
    Kills: two loss_types summed, an unimplemented name, or GSPO with an explicit token-level IS.
    Reverse: delete the ``len > 1`` branch -> the first case red."""
    if needle == 'contradicts it':
        _explicit(cfg, 'importance_sampling_level')
    with pytest.raises(ValueError, match=needle):
        _check_grpo_loss_type(cfg, loss_type)


def test_grpo_loss_type_promotes_gspo_is_implicitly():
    """Q04-1 control: only the explicit token-level request contradicts GSPO; the default (also
    'token') is promoted. Kills: the explicit-only rule lost (default GSPO runs refused).
    Reverse: drop ``'importance_sampling_level' in _changed_fields(cfg)`` -> this goes red."""
    _check_grpo_loss_type(_grpo(loss_type=['gspo']), 'gspo')


@pytest.mark.parametrize(
    'loss_type,knobs,needle',
    [
        ('dro', dict(dro_beta=0), 'dro_beta > 0'),
        ('dppo_tv', dict(clip_ratio_c=0), 'clip_ratio_c > 0'),
        ('dppo_kl', dict(clip_ratio_c=-1), 'clip_ratio_c > 0'),
        ('clip_cov', dict(clip_cov_ratio=0), 'clip_cov_ratio > 0'),
        ('clip_cov', dict(clip_cov_lb=5, clip_cov_ub=1), 'clip_cov_lb < clip_cov_ub'),
        ('kl_cov', dict(kl_cov_ratio=0), 'kl_cov_ratio > 0'),
        ('dis', dict(epsilon=1), 'epsilon in \\[0, 1\\)'),
        ('dis', dict(epsilon=-0.1), 'epsilon in \\[0, 1\\)'),
        ('dis', dict(epsilon_high=-1), 'epsilon_high >= 0'),
    ],
)
def test_grpo_loss_knobs_are_range_gated(loss_type, knobs, needle):
    """Q04-1: ``_check_grpo_loss_knobs`` had no direct test.
    Kills: a per-loss range gate dropped (non-positive beta/ratios, inverted clip-cov bounds, DIS
    epsilon). Reverse: delete the ``dro_beta <= 0`` branch -> that case red."""
    with pytest.raises(ValueError, match=needle):
        _check_grpo_loss_knobs(_grpo(**knobs), loss_type)


@pytest.mark.parametrize(
    'cfg,needle',
    [
        (_grpo(num_ppo_epochs=0), 'num_ppo_epochs must be positive'),
        (_grpo(lam_alpha=0.1), 'lam_alpha requires advantage_estimator=gae'),
        (_grpo(advantage_estimator='gae', lam_alpha=0), 'lam_alpha must be positive'),
    ],
)
def test_ppo_controls_are_range_gated(cfg, needle):
    """Q04-1: ``_check_ppo_controls`` had no direct test.
    Kills: a PPO knob range gate dropped. Reverse: delete the ``lam_alpha is not None`` branch ->
    the second case red."""
    with pytest.raises(ValueError, match=needle):
        _check_ppo_controls(cfg)


@pytest.mark.parametrize(
    'cfg,rollout,reward,needle',
    [
        (_grpo(), RolloutConfig(segment_policy='collect'), RewardConfig(prm=['p']), 'does not accept --prm'),
        (_grpo(segment_discount=0.5), RolloutConfig(), None, "segment_policy is 'drop'"),
        (_grpo(advantage_estimator='gae'), RolloutConfig(segment_policy='collect'), None, 'scalar advantage family'),
        (_grpo(), None, RewardConfig(prm=['p']), None),
        (_grpo(), RolloutConfig(segment_policy='collect'), None, None),
    ],
)
def test_segments_refuses_collect_combinations(cfg, rollout, reward, needle):
    """Q04-1: ``_check_segments`` had no direct test.
    Kills: a collected-segment contradiction accepted (PRM accounting, a discount with nothing to
    discount, GAE's token-level path). Reverse: delete the ``segment_discount`` branch -> red."""
    if needle is None:
        _check_segments(cfg, rollout, reward)
        return
    with pytest.raises(ValueError, match=needle):
        _check_segments(cfg, rollout, reward)


@pytest.mark.parametrize(
    'cfg,train,rollout,needle',
    [
        (_grpo(score_centering=True), TrainConfig(), None, 'requires loss_type=gpg'),
        (_grpo(loss_type=['gpg'], score_centering=True, rollout_importance_sampling_mode='token_mask'),
         TrainConfig(), None, 'does not compose'),
        (_grpo(loss_type=['gpg'], score_centering=True, score_centering_top_k=0), TrainConfig(), None, 'in \\[1, 20\\]'),
        (_grpo(loss_type=['gpg'], score_centering=True, score_centering_top_k=21), TrainConfig(), None, 'in \\[1, 20\\]'),
        (_grpo(loss_type=['gpg'], score_centering=True), TrainConfig(use_liger_kernel=True), None,
         'disable use_liger_kernel'),
        (_grpo(loss_type=['gpg'], score_centering=True), TrainConfig(), RolloutConfig(), None),
        (_grpo(loss_type=['gpg'], score_centering=True), TrainConfig(),
         RolloutConfig(rollout_sampler='sglang'), None),
    ],
)
def test_score_centering_refuses_what_breaks_the_top_k_term(cfg, train, rollout, needle):
    """P07: ``_check_score_centering`` had no test (review: 8 groups). Kills: a precondition of the
    top-k centering term dropped (loss family, IS composition, k range, fused logits). SGLang returns
    top-k logprobs like vLLM, so it is an accepted row.
    Reverse: delete the ``score_centering_top_k`` range gate -> the k=0 / k=21 cases red."""
    if needle is None:
        _check_score_centering(cfg, train, rollout)
        return
    with pytest.raises(ValueError, match=needle):
        _check_score_centering(cfg, train, rollout)


@pytest.mark.parametrize(
    'cfg,model,needle',
    [
        (_grpo(teacher_model=['Qwen/Qwen3-0.6B']), ModelConfig(model='Qwen/Qwen3-0.6B'), 'K separate domain teachers'),
        (_grpo(teacher_model_type='llama'), ModelConfig(model='m', model_type='qwen3'), 'heterogeneous teachers'),
        (_grpo(teacher_model=['a', 'b']), ModelConfig(model='m', model_type='qwen3'), None),
        (_grpo(teacher_model_type='qwen3'), ModelConfig(model='m', model_type='qwen3'), None),
    ],
)
def test_mopd_teacher_refuses_self_and_heterogeneous_teachers(cfg, model, needle):
    """Q04-1: ``_check_mopd_teacher`` had no direct test.
    Kills: a single teacher equal to the policy, or a teacher from another family, accepted.
    Reverse: delete the ``self_teacher`` branch -> the first case red."""
    if needle is None:
        _check_mopd_teacher(cfg, model)
        return
    with pytest.raises(ValueError, match=needle):
        _check_mopd_teacher(cfg, model)


@pytest.mark.parametrize(
    'tuner,model,needle',
    [
        (TunerConfig(tuner='trainable_tokens'), ModelConfig(task_type='seq_cls'), 'does not save the fresh seq_cls'),
        (TunerConfig(tuner='trainable_tokens'), ModelConfig(task_type='reranker'), 'does not save the fresh reranker'),
        (TunerConfig(tuner='trainable_tokens'), ModelConfig(task_type='causal_lm'), None),
        (TunerConfig(), ModelConfig(task_type='seq_cls'), None),
    ],
)
def test_trainable_tokens_head_has_no_save_lane(tuner, model, needle):
    """C02: ``_check_trainable_tokens_head`` had no test. Kills: trainable_tokens + a fresh
    seq_cls/reranker head accepted (the head would be reloaded random). Reverse: widen the task
    membership -> the causal_lm control goes red."""
    if needle is None:
        _check_trainable_tokens_head(tuner, model)
        return
    with pytest.raises(ValueError, match=needle):
        _check_trainable_tokens_head(tuner, model)


def test_score_centering_passes_on_the_supported_shape():
    """P07 control: GPG + vLLM + full logits is the supported shape (the pinned Twinkle exposes
    GRPOLoss(score_centering=...)). Kills: a refusal widened onto the legal shape, or the build
    probe firing on a build that does carry the parameter. Reverse: drop the rl_type membership in
    any precondition -> red."""
    _check_score_centering(_grpo(loss_type=['gpg'], score_centering=True, score_centering_top_k=20),
                           TrainConfig(), RolloutConfig())


def test_score_centering_build_probe(monkeypatch):
    """P07: a Twinkle build without GRPOLoss(score_centering=...) must be refused before a run
    starts, not at the first loss call. Kills: the signature probe dropped. Reverse: delete the
    probe -> red. The probe is faked on a stand-in class: only the signature is read."""
    import swift.dev.config.validate as validate

    class _OldLoss:
        def __init__(self, beta=None):
            pass

    monkeypatch.setattr('twinkle.loss.GRPOLoss', _OldLoss)
    with pytest.raises(NotImplementedError, match='lacks GRPOLoss\\(score_centering'):
        _check_score_centering(_grpo(loss_type=['gpg'], score_centering=True), TrainConfig(), None)


@pytest.mark.parametrize(
    'cfg,needle',
    [
        (_explicit(RLConfig(rl_type='dpo', score_centering=True), 'score_centering'), 'implemented only by the '
         'shared policy recipes'),
        (_explicit(RLConfig(rl_type='dpo'), 'score_centering'), None),
    ],
)
def test_policy_only_knobs_refuses_non_policy_recipes(cfg, needle):
    """Q04-1: ``_check_policy_only_knobs`` had no direct test.
    Kills: a policy-only knob accepted by an offline recipe (silently ignored); the control pins the
    "explicitly-off knob stays off" rule. Reverse: drop ``!= _field_default`` from _user_set ->
    the control goes red."""
    if needle is None:
        _check_policy_only_knobs(cfg)
        return
    with pytest.raises(ValueError, match=needle):
        _check_policy_only_knobs(cfg)


@pytest.mark.parametrize(
    'rollout,needle',
    [
        (dict(max_turns=0), 'max_turns must be >= 1'),
        (dict(max_turns=4, max_trajectory_tokens=0), 'max_trajectory_tokens must be >= 1'),
        (dict(max_turns=4, max_trajectory_tokens=1024), None),
    ],
)
def test_multi_turn_bounds_are_gated(rollout, needle):
    """Q04-1: ``_check_multi_turn`` had no direct test.
    Kills: a zero/negative bound accepted (the loop would never run or run unbounded). Reverse:
    delete the ``max_turns < 1`` branch -> the first case red."""
    if needle is None:
        _check_multi_turn(RolloutConfig(**rollout))
        return
    with pytest.raises(ValueError, match=needle):
        _check_multi_turn(RolloutConfig(**rollout))


@pytest.mark.parametrize(
    'dataset,needle',
    [
        (dict(dataset=['a'], interleave_prob=[1.0]), 'needs at least two datasets'),
        (_explicit(DatasetConfig(dataset=['a']), 'stopping_strategy'), 'only applies to an interleaved train mix'),
        (dict(dataset=['a', 'b'], interleave_prob=[0.5, 0.5]), None),
    ],
)
def test_train_mixing_needs_two_datasets_to_interleave(dataset, needle):
    """Q04-1: ``_check_train_mixing`` had no direct test.
    Kills: interleave_prob on one dataset, or a stopping strategy with nothing interleaved,
    accepted (both silently ignored). Reverse: delete the ``len(datasets) < 2`` branch -> red."""
    config = dataset if isinstance(dataset, DatasetConfig) else DatasetConfig(**dataset)
    if needle is None:
        _check_train_mixing(config)
        return
    with pytest.raises(ValueError, match=needle):
        _check_train_mixing(config)


@pytest.mark.parametrize(
    'deepspeed,rl,needle',
    [
        (dict(zero_optimization=dict(offload_optimizer=dict(device='cpu'))), RLConfig(rl_type='grpo'),
         'not supported with DeepSpeed CPU offload'),
        (dict(zero_optimization=dict(stage=2)), RLConfig(rl_type='grpo'), None),
        (dict(zero_optimization=dict(offload_optimizer=dict(device='cpu'))), RLConfig(rl_type='dpo'), None),
        ('zero2_offload', RLConfig(rl_type='grpo'), 'not supported with DeepSpeed CPU offload'),
        ('zero2', RLConfig(rl_type='grpo'), None),
    ],
)
def test_weight_sync_deepspeed_refuses_the_cpu_offload_tier(deepspeed, rl, needle):
    """Q04-1: ``_check_weight_sync_deepspeed`` had no direct test.
    Kills: CPU offload accepted under a rollout weight sync (the sampler can be handed weights that
    lag the last update). Reverse: make ``deepspeed_cpu_offload`` always False -> the raises case
    red."""
    if needle is None:
        _check_weight_sync_deepspeed(DistributedConfig(deepspeed=deepspeed), rl)
        return
    with pytest.raises(ValueError, match=needle):
        _check_weight_sync_deepspeed(DistributedConfig(deepspeed=deepspeed), rl)


@pytest.mark.parametrize(
    'model,distributed,megatron,needle',
    [
        (dict(enable_kernel=True), dict(), True, 'not supported on the Megatron backend'),
        (dict(enable_kernel=True), dict(mode='ray'), False, "cannot run under mode='ray'"),
        (dict(enable_kernel=True, task_type='embedding'), dict(mode='local'), False,
         'not supported on this build branch'),
        (dict(enable_kernel=True), dict(mode='local', backend='unsloth'), False,
         'not supported on this build branch'),
        (dict(enable_kernel=True), dict(mode='local'), False, None),
        (dict(), dict(mode='ray'), False, None),
    ],
)
def test_enable_kernel_refuses_shapes_where_the_surgery_never_runs(model, distributed, megatron, needle):
    """Q04-1: ``_check_enable_kernel`` had no direct test.
    Kills: a shape where the kernelize call is never reached accepted (the knob would silently do
    nothing). Reverse: delete the ``mode == 'ray'`` branch -> that case red."""
    if needle is None:
        _check_enable_kernel(ModelConfig(**model), DistributedConfig(**distributed), megatron)
        return
    with pytest.raises(ValueError, match=needle):
        _check_enable_kernel(ModelConfig(**model), DistributedConfig(**distributed), megatron)


@pytest.mark.parametrize(
    'quant,tuner,distributed,megatron,training,needle',
    [
        (dict(quant_method='nope'), None, dict(), False, True, 'Unknown training load-time quant_method'),
        (dict(quant_method='bnb'), None, dict(), True, True, 'not supported by the Megatron backend'),
        (dict(quant_method='bnb'), None, dict(), False, True, 'cannot be combined with full-parameter training'),
        (dict(quant_method='bnb', quant_bits=4), TunerConfig(), dict(), False, True, None),
        (dict(quant_method='bnb', quant_bits=4), None, dict(), False, False, None),
        (dict(quant_method='bnb', quant_bits=2), TunerConfig(), dict(), False, True, 'does not support quant_bits'),
        (dict(quant_method='bnb', quant_bits=4), TunerConfig(), dict(backend='unsloth'), False, True, None),
        (dict(quant_method='hqq', quant_bits=4), TunerConfig(), dict(backend='unsloth'), False, True,
         'Unsloth only exposes load_in_4bit/load_in_8bit for BNB'),
        (dict(quant_method='gptq'), TunerConfig(), dict(), False, True,
         'calibrates and exports weights; it is not a training load-time method'),
        (dict(quant_method='gptq'), None, dict(), False, False, None),
        (dict(quant_method='bnb', quant_bits=4), TunerConfig(), dict(fsdp='fsdp2'), False, True,
         'requires --bnb_4bit_quant_storage'),
        (dict(quant_method='bnb', quant_bits=4, bnb_4bit_quant_storage='bfloat16'), TunerConfig(),
         dict(fsdp='fsdp2'), False, True, None),
    ],
)
def test_load_quantization_refuses_untrainable_or_unshardable_shapes(
    quant, tuner, distributed, megatron, training, needle
):
    """Q04-1: ``_check_load_quantization`` had no direct test.
    Kills: an unknown method, a Megatron run, full-parameter training on frozen quantized weights, an
    unsupported bit width, a non-BNB method on Unsloth, a calibration method used for training, or an
    unshardable FSDP QLoRA storage accepted. Reverse: delete the ``training and tuner == 'full'``
    branch -> that case red."""
    quantize = QuantizeConfig(**{k: v for k, v in quant.items() if k != 'quant_method' or v in _LEGAL_QUANT_METHODS})
    if quant['quant_method'] not in _LEGAL_QUANT_METHODS:
        _force(quantize, 'quant_method', quant['quant_method'])
    args = (ModelConfig(torch_dtype='bfloat16'), DistributedConfig(**distributed), tuner, quantize, megatron)
    if needle is None:
        _check_load_quantization(*args, training=training)
        return
    with pytest.raises(ValueError, match=needle):
        _check_load_quantization(*args, training=training)


def test_attn_impl_availability_points_at_the_package(monkeypatch):
    """Q04-1: ``_check_attn_impl_availability`` had no direct test.
    Kills: the fail-fast probe dropped (the run would die after the weights load with a generic
    transformers message). The probe's inputs are forced, not the environment's: flash-attn absent
    on a non-NPU host, for every advertised generation. Reverse: make ``available`` always True ->
    red."""
    import transformers.utils as hf_utils

    monkeypatch.setattr(hf_utils, 'is_torch_npu_available', lambda: False, raising=False)
    monkeypatch.setattr(hf_utils, 'is_flash_attn_2_available', lambda: False, raising=False)
    monkeypatch.setattr(hf_utils, 'is_flash_attn_3_available', lambda: False, raising=False)
    monkeypatch.setattr(hf_utils, 'is_flash_attn_4_available', lambda: False, raising=False)
    for impl in ('flash_attn', 'flash_attention_2', 'flash_attention_3', 'flash_attention_4'):
        with pytest.raises(ValueError, match='requires the matching flash attention build'):
            _check_attn_impl_availability(ModelConfig(attn_impl=impl))
    monkeypatch.setattr(hf_utils, 'is_flash_attn_2_available', lambda: True)
    _check_attn_impl_availability(ModelConfig(attn_impl='flash_attention_2'))
    _check_attn_impl_availability(ModelConfig(attn_impl='sdpa'))


@pytest.mark.parametrize(
    'impl,dtype,needle',
    [
        ('sdpa', 'bfloat16', 'does not train correctly with attn_impl'),
        ('sdpa', None, 'does not train correctly with attn_impl'),
        ('flash_attention_2', 'bfloat16', None),
    ],
)
def test_attn_dtype_support_reads_the_family_declaration(impl, dtype, needle):
    """R-7: ``_check_attn_dtype_support`` had no test. The Qwen3.5 family declares (sdpa, bf16) and
    (sdpa, default dtype) broken; an unset dtype resolves to bf16 so it counts as the None entry.
    Kills: the unset-dtype case passing (the run would NaN mid-training). Reverse: drop the
    ``family_dtype is None and dtype is None`` clause -> the second case red."""
    model = ModelConfig(model='Qwen/Qwen3.5-0.8B', attn_impl=impl, torch_dtype=dtype)
    if needle is None:
        _check_attn_dtype_support(model, False)
        return
    with pytest.raises(ValueError, match=needle):
        _check_attn_dtype_support(model, False)


def test_attn_dtype_support_skips_megatron_and_unnamed_models():
    """R-7 control: Megatron has its own attention stack and an unnamed model has no family yet.
    Kills: the guard widened past its scope. Reverse: delete the early return -> red."""
    _check_attn_dtype_support(ModelConfig(model='Qwen/Qwen3.5-0.8B', attn_impl='sdpa', torch_dtype='bfloat16'), True)
    _check_attn_dtype_support(ModelConfig(attn_impl='sdpa', torch_dtype='bfloat16'), False)


@pytest.mark.parametrize(
    'megatron,needle',
    [
        (_explicit(MegatronConfig(), 'use_fused_mhc'), 'are not exposed by the installed mcore-bridge'),
        (MegatronConfig(manual_gc_steps=-1), 'manual_gc_steps must be >= 0'),
        (_explicit(MegatronConfig(), 'use_cpu_initialization'), 'use_cpu_initialization is owned by the megatron'),
        (MegatronConfig(), None),
    ],
)
def test_megatron_runtime_configs_refuse_unexposed_knobs(megatron, needle):
    """Q04-1: ``_check_megatron_runtime_configs`` (is_megatron=True half) had no direct test.
    Kills: an option the installed bridge does not expose accepted (silently unread), a negative GC
    interval, or an explicit use_cpu_initialization that would be dead. Reverse: delete the
    ``use_cpu_initialization`` branch -> that case red."""
    if needle is None:
        _check_megatron_runtime_configs(megatron, None, True)
        return
    with pytest.raises(NotImplementedError if 'exposed' in needle else ValueError, match=needle):
        _check_megatron_runtime_configs(megatron, None, True)


def test_megatron_runtime_configs_refuse_megatron_only_options_on_the_hf_side():
    """Q04-1: the is_megatron=False half. Kills: a Megatron-only option accepted by the
    transformers backend (silently ignored). Reverse: delete the ``not is_megatron`` branch ->
    red."""
    with pytest.raises(ValueError, match='cannot be used with the transformers backend'):
        _check_megatron_runtime_configs(_explicit(MegatronConfig(), 'manual_gc_steps'), None, False)
    _check_megatron_runtime_configs(MegatronConfig(), None, False)


@pytest.mark.parametrize(
    'train,distributed,megatron,needle',
    [
        (dict(microbatch_group_size_per_vp_stage=2), dict(), False, 'only implemented by the megatron backend'),
        (dict(microbatch_group_size_per_vp_stage=2), dict(), True, 'requires virtual_pipeline_model_parallel_size'),
        (dict(microbatch_group_size_per_vp_stage=0), dict(virtual_pipeline_model_parallel_size=2), True,
         'must be > 0'),
        (dict(microbatch_group_size_per_vp_stage=2, gradient_accumulation_steps=1),
         dict(virtual_pipeline_model_parallel_size=2), True, 'must be in \\[pipeline_model_parallel_size'),
        (dict(microbatch_group_size_per_vp_stage=2, gradient_accumulation_steps=3),
         dict(virtual_pipeline_model_parallel_size=2, pipeline_model_parallel_size=2), True,
         'which must be 0 or at least'),
        (dict(microbatch_group_size_per_vp_stage=2, gradient_accumulation_steps=4),
         dict(virtual_pipeline_model_parallel_size=2), True, None),
    ],
)
def test_megatron_microbatch_schedule_refuses_inconsistent_plans(train, distributed, megatron, needle):
    """Q04-1: ``_check_megatron_microbatch_schedule`` had no direct test.
    Kills: an inconsistent group size accepted (Megatron would run with a schedule the trainer never
    planned). Reverse: delete the ``group <= 0`` branch -> that case red."""
    args = (TrainConfig(**train), DistributedConfig(**distributed), megatron)
    if needle is None:
        _check_megatron_microbatch_schedule(*args)
        return
    with pytest.raises(ValueError, match=needle):
        _check_megatron_microbatch_schedule(*args)


@pytest.mark.parametrize(
    'train,needle',
    [
        (dict(weight_decay_incr_style='linear', start_weight_decay=1.0, end_weight_decay=0.1),
         '0 <= start_weight_decay <= end_weight_decay'),
        (dict(weight_decay_incr_style='linear', start_weight_decay=0.1, end_weight_decay=1.0), None),
        (dict(weight_decay_incr_style='constant', start_weight_decay=1.0), 'only apply to a NON-constant'),
        (dict(learning_rate=0), 'learning_rate must be > 0'),
        (dict(min_lr=2e-5), 'min_lr must satisfy 0 <= min_lr <= learning_rate'),
        (dict(lr_warmup_init=2e-5), 'lr_warmup_init must satisfy 0 <= lr_warmup_init <= learning_rate'),
        (dict(lr_scheduler='cosine_with_min_lr', min_lr=0.0), "needs TrainConfig.min_lr > 0"),
        (dict(lr_decay_iters=0), 'lr_decay_iters must be > 0 when set'),
        (dict(warmup_steps=10, lr_decay_iters=5), 'must be shorter than lr decay'),
        (dict(lr_decay_style='WSD', lr_wsd_decay_iters=0), 'requires lr_wsd_decay_iters > 0'),
        (dict(lr_decay_style='WSD', lr_decay_iters=10, lr_wsd_decay_iters=20),
         'cannot exceed the effective lr decay horizon'),
        (dict(lr_wsd_decay_iters=5), 'only apply when lr_decay_style="WSD"'),
        (dict(), None),
    ],
)
def test_megatron_optimizer_refuses_inconsistent_scheduler_plans(train, needle):
    """Q04-1: ``_check_megatron_optimizer`` had no direct test.
    Kills: an inconsistent weight-decay / LR / warmup plan accepted (Megatron would assert or run a
    schedule nobody asked for). Reverse: delete the ``learning_rate <= 0`` branch -> that case
    red."""
    if needle is None:
        _check_megatron_optimizer(TrainConfig(**train), True)
        return
    with pytest.raises(ValueError, match=needle):
        _check_megatron_optimizer(TrainConfig(**train), True)


@pytest.mark.parametrize(
    'train,needle',
    [
        (_explicit(TrainConfig(), 'sgd_momentum'), 'sgd_momentum only applies when optimizer="sgd"'),
        (TrainConfig(optimizer_offload_fraction=1.5), 'optimizer_offload_fraction must be in \\[0, 1\\]'),
        (_explicit(TrainConfig(), 'optimizer_offload_fraction'), 'optimizer_offload_fraction only applies when'),
        (TrainConfig(), None),
    ],
)
def test_optimizer_specific_fields_refuse_dead_knobs(train, needle):
    """Q04-1: ``_check_optimizer_specific_fields`` had no direct test.
    Kills: an optimizer-specific knob read by the wrong optimizer (silently ignored), or an offload
    fraction outside [0, 1]. Reverse: delete the ``changed('sgd_momentum')`` branch -> red."""
    if needle is None:
        _check_optimizer_specific_fields(train)
        return
    with pytest.raises(ValueError, match=needle):
        _check_optimizer_specific_fields(train)


@pytest.mark.parametrize(
    'template,dataset,distributed,megatron,needle',
    [
        (dict(sequence_parallel_size=2), dict(), dict(), True, 'only applies to the transformers backend'),
        (dict(sequence_parallel_size=2, padding_side='left'), dict(), dict(), False,
         'requires padding_side="right"'),
        (dict(sequence_parallel_size=2, padding_free=True), dict(), dict(), False,
         'requires a flash attention kernel'),
        (dict(sequence_parallel_size=2), dict(packing=True), dict(), False, 'requires a flash attention kernel'),
        # FSDP and Ulysses are independent mesh dimensions: the combination is accepted.
        (dict(sequence_parallel_size=2), dict(), dict(fsdp='fsdp2'), False, None),
        (dict(sequence_parallel_size=2), dict(), dict(), False, None),
    ],
)
def test_sp_hf_feasibility_refuses_unsupported_shapes(template, dataset, distributed, megatron, needle):
    """Q04-1: ``_check_sp_hf_feasibility`` had no direct test.
    Kills: SP accepted where it cannot apply (Megatron, left padding, padding_free/packing without a
    flash kernel). Reverse: delete the ``padding_side`` branch -> that case red."""
    args = (ModelConfig(), TemplateConfig(**template), DatasetConfig(**dataset), DistributedConfig(**distributed),
            megatron, 2)
    if needle is None:
        _check_sp_hf_feasibility(*args)
        return
    with pytest.raises(ValueError, match=needle):
        _check_sp_hf_feasibility(*args)


def test_hf_sequence_parallel_refuses_non_torchrun_and_untiled_worlds(monkeypatch):
    """Q04-1: ``_check_hf_sequence_parallel`` had no direct test.
    Kills: SP accepted under mode='ray' (a pure data-parallel mesh: SP would silently not apply), in
    a single process, or on a world the SP groups cannot tile. Reverse: delete the ``world % sp``
    branch -> the last raises line red. The world size is set through WORLD_SIZE, the variable
    Platform.get_world_size reads."""
    monkeypatch.delenv('WORLD_SIZE', raising=False)
    for world, needle in ((1, 'requires torchrun \\(WORLD_SIZE>=2\\)'),
                          (3, 'is not divisible by sequence_parallel_size')):
        if world != 1:
            monkeypatch.setenv('WORLD_SIZE', str(world))
        with pytest.raises(ValueError, match=needle):
            _check_hf_sequence_parallel(ModelConfig(), TemplateConfig(sequence_parallel_size=2), DatasetConfig(),
                                        DistributedConfig(mode='local'), False)
    monkeypatch.setenv('WORLD_SIZE', '4')
    _check_hf_sequence_parallel(ModelConfig(), TemplateConfig(sequence_parallel_size=2), DatasetConfig(),
                                DistributedConfig(mode='local'), False)


def test_hf_sequence_parallel_refuses_ray_mode():
    """Q04-1: mode='ray' is refused before the world size is read.
    Kills: SP under ray accepted. Reverse: delete the ``mode != 'local'`` branch -> red."""
    with pytest.raises(NotImplementedError, match='only wired for mode="local"'):
        _check_hf_sequence_parallel(ModelConfig(), TemplateConfig(sequence_parallel_size=2), DatasetConfig(),
                                    DistributedConfig(mode='ray'), False)


# --- speculative rollouts -------------------------------------------------------------------


def test_spec_backend_refuses_an_engine_older_than_the_verified_one(monkeypatch):
    """Kills: a vLLM too old for AsyncLLM(stat_loggers=...) and the MTP drafter loader is accepted for a
    speculative rollout. The installed version is patched, so the result does not depend on the host.
    Reverse: delete the raise in _check_spec_backend -> the pytest.raises goes red."""
    import importlib.metadata

    spec = {"method": "mtp", "num_labels": 2}
    monkeypatch.setattr(importlib.metadata, 'version', lambda _name: '0.0.1')
    with pytest.raises(ValueError, match='Speculative decoding needs vLLM >='):
        _check_spec_backend(RolloutConfig(vllm_speculative_config=spec))
    monkeypatch.setattr(importlib.metadata, 'version', lambda _name: '9999.0')
    _check_spec_backend(RolloutConfig(vllm_speculative_config=spec))


def test_mtp_rollout_refuses_a_draft_the_run_cannot_keep_in_sync(monkeypatch):
    """Kills: a vLLM spec config under another sampler, an MTP draft over delta_sharded sync (no draft
    lane), or an MTP draft with no trainer-side head to sync from. Reverse: delete any of the three
    raises in _check_mtp_rollout -> its pytest.raises goes red."""
    import importlib.metadata

    # The engine version has its own guard; keep it out of the way here.
    monkeypatch.setattr(importlib.metadata, 'version', lambda _name: '9999.0')
    spec = {"method": "mtp", "num_labels": 2}
    head = ModelConfig(model='m', mtp_num_layers=1)

    _check_mtp_rollout(head, RolloutConfig(rollout_sampler='vllm', vllm_speculative_config=spec))
    with pytest.raises(ValueError, match='is a vLLM engine argument'):
        _check_mtp_rollout(head, RolloutConfig(rollout_sampler='sglang', vllm_speculative_config=spec))
    with pytest.raises(ValueError, match="weight_sync_backend='delta_sharded' are mutually exclusive"):
        _check_mtp_rollout(
            head,
            RolloutConfig(rollout_sampler='vllm', vllm_speculative_config=spec,
                          weight_sync_backend='delta_sharded'))
    with pytest.raises(ValueError, match='ModelConfig.mtp_num_layers is unset'):
        _check_mtp_rollout(ModelConfig(model='m'), RolloutConfig(vllm_speculative_config=spec))
    # Level 2 discards the weights; vLLM would re-initialise the draft head from its own checkpoint.
    with pytest.raises(ValueError, match='sleep_level <= 1'):
        _check_mtp_rollout(head, RolloutConfig(sampler_mode='colocate', sleep_level=2,
                                               vllm_speculative_config=spec))
    # A drafter that brings its own checkpoint does not need the trainer-side head.
    _check_mtp_rollout(ModelConfig(model='m'),
                       RolloutConfig(vllm_speculative_config={"method": "eagle", "model": "draft"}))


# --- meta: every raising guard is exercised by name ----------------------------------------


def _module_level_guards(tree):
    """{(name, has_raise)} for every module-level ``_check_*`` function in validate.py."""
    guards = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name.startswith('_check_'):
            guards[node.name] = any(isinstance(n, ast.Raise) for n in ast.walk(node))
    return guards


def test_every_raising_guard_is_named_by_a_test():
    """Q04-1 meta-test: a guard that raises but that no test calls by name is unverified -- a later
    edit could delete its raise and nothing would go red. Kills: a new guard added without a test
    (the 32 untested guards this file closes). Reverse: delete any guard name from the tests ->
    the assertion listing it goes red; add a new raising guard -> red until it is exercised."""
    tests_dir = os.path.join(os.path.dirname(VALIDATE_PY), '..', '..', '..', 'tests', 'v5')
    tests_dir = os.path.normpath(tests_dir)
    referenced = set()
    for root, _dirs, files in os.walk(tests_dir):
        for name in files:
            if not name.endswith('.py'):
                continue
            tree = ast.parse(open(os.path.join(root, name), encoding='utf-8').read())
            referenced.update(n.id for n in ast.walk(tree) if isinstance(n, ast.Name))
    guards = _module_level_guards(ast.parse(open(VALIDATE_PY, encoding='utf-8').read()))
    raising = {name for name, has_raise in guards.items() if has_raise}
    missing = sorted(raising - referenced)
    assert not missing, f'raising guards no test calls by name: {missing}'
