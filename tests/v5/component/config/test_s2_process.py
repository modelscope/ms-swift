# Copyright (c) ModelScope Contributors. All rights reserved.
"""Every cross-Config derivation in config/process.py, one behaviour per test; each mirrors a
legacy rule. CPU-fast Config-only -- no model, no hub (the resolution steps monkeypatch
``safe_snapshot_download``).
"""
from __future__ import annotations

import dataclasses
import os
import pytest

from swift.dev.builder.model import resolve_mtp_auto
from swift.dev.config import (CheckpointConfig, DatasetConfig, DistributedConfig, ModelConfig, QuantizeConfig,
                              RewardConfig, RLConfig, RolloutConfig, TemplateConfig, TrainConfig, TunerConfig,
                              process_configs)

from swift.dev.config.process import (  # isort: skip
    _derive_async_mode, _derive_best_model_metric, _derive_bnb_compute_dtype, _derive_eval_schedule,
    _derive_grad_accum_dtype, _derive_gradient_accumulation_steps, _derive_grpo_reward_defaults, _derive_lr_decay_style,
    _derive_packing, _derive_per_token_loss, _derive_rl_beta, _derive_rl_loss_scale, _derive_rl_ref_model,
    _derive_rl_task_type, _derive_rl_teacher, _derive_sampler_parallel_spec, _derive_sandbox_rewards,
    _derive_split_dataset_ratio, _derive_streaming_dataloader_workers, _derive_virtual_pipeline,
    _derive_vit_gradient_checkpointing, _export_model_kwargs, _login_hub, _normalize_recompute_granularity, _derive_mtp,
    _prepare_output_dir, _resolve_adapters, _resolve_model, split_served_name)


def _explicit(config, *names):
    """Mark fields as CLI-explicit, the way parse_configs does (derivations branch on this)."""
    config._explicit_fields = set(getattr(config, '_explicit_fields', set())) | set(names)
    return config


# --- batch size / steps ---------------------------------------------------------------


@pytest.mark.parametrize(
    'world, tp, pp, cp, micro, gbs, expected',
    [
        (None, 1, 1, 1, 2, 8, 4),  # no WORLD_SIZE: the card count is NPROC_PER_NODE
        (None, 1, 1, 1, 4, 8, 2),
        ('2', 1, 1, 1, 2, 8, 2),  # WORLD_SIZE wins over NPROC_PER_NODE
        ('4', 2, 1, 1, 2, 16, 4),  # tp=2 halves the data-parallel size
        ('4', 1, 2, 1, 2, 16, 4),  # pp=2 likewise
        ('2', 1, 1, 2, 2, 8, 4),  # cp=2 likewise (cp is model-parallel too)
    ])
def test_ga_derivation_from_global_batch_size(monkeypatch, world, tp, pp, cp, micro, gbs, expected):
    """GA = global_batch_size / (micro_batch * data_parallel); WORLD_SIZE takes precedence."""
    monkeypatch.delenv('WORLD_SIZE', raising=False)
    # Without a launcher the trainer is sized by NPROC_PER_NODE, else by the machine's visible devices.
    monkeypatch.setenv('NPROC_PER_NODE', '1')
    if world is not None:
        monkeypatch.setenv('WORLD_SIZE', world)
    train = TrainConfig(global_batch_size=gbs, per_device_train_batch_size=micro)
    distributed = DistributedConfig(
        backend='megatron', tensor_model_parallel_size=tp, pipeline_model_parallel_size=pp, context_parallel_size=cp)
    _derive_gradient_accumulation_steps(train, distributed, True)
    assert train.gradient_accumulation_steps == expected


def test_ga_derivation_refusals(monkeypatch):
    """Refusals: transformers backend rejects global_batch_size outright; a non-divisible
    model-parallel split and a non-divisible batch both fail loudly; an explicit conflicting GA
    is an error while the matching value passes."""
    monkeypatch.delenv('WORLD_SIZE', raising=False)
    monkeypatch.setenv('NPROC_PER_NODE', '1')
    train = TrainConfig(global_batch_size=8, per_device_train_batch_size=2)
    with pytest.raises(ValueError, match='Megatron-only'):
        _derive_gradient_accumulation_steps(train, DistributedConfig(backend='hf'), False)

    train = TrainConfig(global_batch_size=8, per_device_train_batch_size=2)
    distributed = DistributedConfig(backend='megatron', tensor_model_parallel_size=3)
    with pytest.raises(ValueError, match='divisible by tp'):
        _derive_gradient_accumulation_steps(train, distributed, True)

    train = TrainConfig(global_batch_size=7, per_device_train_batch_size=2)
    with pytest.raises(ValueError, match='divisible by'):
        _derive_gradient_accumulation_steps(train, DistributedConfig(backend='megatron'), True)

    conflicting = _explicit(
        TrainConfig(global_batch_size=8, per_device_train_batch_size=2, gradient_accumulation_steps=3),
        'gradient_accumulation_steps')
    with pytest.raises(ValueError, match='conflicts with'):
        _derive_gradient_accumulation_steps(conflicting, DistributedConfig(backend='megatron'), True)

    agreeing = _explicit(
        TrainConfig(global_batch_size=8, per_device_train_batch_size=2, gradient_accumulation_steps=4),
        'gradient_accumulation_steps')
    _derive_gradient_accumulation_steps(agreeing, DistributedConfig(backend='megatron'), True)
    assert agreeing.gradient_accumulation_steps == 4


def test_eval_schedule_derivation():
    """No eval data -> 'no' (and eval_steps dropped, split ratio zeroed); eval_strategy
    inherits save_strategy; 'steps' inherits save_steps; an explicit strategy is kept."""
    # no eval data at all
    train, dataset, checkpoint = TrainConfig(), DatasetConfig(dataset=['d']), CheckpointConfig()
    _derive_eval_schedule(train, dataset, checkpoint)
    assert train.eval_strategy == 'no' and train.eval_steps is None

    # a val dataset makes save_strategy the default eval strategy
    train, dataset = TrainConfig(), DatasetConfig(dataset=['d'], val_dataset=['v'])
    checkpoint = CheckpointConfig(save_strategy='steps', save_steps=500)
    _derive_eval_schedule(train, dataset, checkpoint)
    assert train.eval_strategy == 'steps' and train.eval_steps == 500

    # an explicit eval_strategy survives
    train = TrainConfig(eval_strategy='epoch')
    _derive_eval_schedule(train, DatasetConfig(dataset=['d'], val_dataset=['v']),
                          CheckpointConfig(save_strategy='steps'))
    assert train.eval_strategy == 'epoch'

    # the strategy is a free string: it is lowercased once here, so every consumer can compare it as is
    # (reverse: drop the lowercasing -> 'NO' stays upper-case and this row goes red)
    train = TrainConfig(eval_strategy='NO')
    _derive_eval_schedule(train, DatasetConfig(dataset=['d'], val_dataset=['v']), CheckpointConfig())
    assert train.eval_strategy == 'no' and train.eval_steps is None

    # an explicit eval_strategy='no' zeroes a positive split ratio (nothing would validate it);
    # a dataset with split_ratio>0 alone would have carved a val split, so eval stays on there
    train = _explicit(TrainConfig(eval_strategy='no'), 'eval_strategy')
    dataset = DatasetConfig(dataset=['d'], split_dataset_ratio=0.05)
    _derive_eval_schedule(train, dataset, CheckpointConfig())
    assert dataset.split_dataset_ratio == 0.0

    # predict_with_generate looks at train_config.eval_dataset instead
    train, dataset = TrainConfig(predict_with_generate=True, eval_dataset=['e']), DatasetConfig(dataset=['d'])
    _derive_eval_schedule(train, dataset, None)
    assert train.eval_strategy != 'no'


def test_streaming_dataloader_workers_derivation():
    """A streaming dataset forces dataloader_num_workers down to 1 (never raises it); a
    non-streaming dataset is untouched."""
    dataset = DatasetConfig(streaming=True, dataloader_num_workers=4)
    _derive_streaming_dataloader_workers(dataset)
    assert dataset.dataloader_num_workers == 1
    dataset = DatasetConfig(streaming=True, dataloader_num_workers=None)  # None stays None
    _derive_streaming_dataloader_workers(dataset)
    assert dataset.dataloader_num_workers is None
    dataset = DatasetConfig(streaming=False, dataloader_num_workers=8)
    _derive_streaming_dataloader_workers(dataset)
    assert dataset.dataloader_num_workers == 8


# --- megatron scheduler / pipeline -----------------------------------------------------


@pytest.mark.parametrize(
    'scheduler, expected',
    [
        ('cosine', 'cosine'),
        ('linear', 'linear'),
        ('constant', 'constant'),
        ('inverse_sqrt', 'inverse-square-root'),  # the mcore spelling of the same curve
    ])
def test_lr_decay_style_mapping(scheduler, expected):
    """An unset lr_decay_style is derived from lr_scheduler through the mcore style map."""
    train = TrainConfig(lr_scheduler=scheduler)
    _derive_lr_decay_style(train, True)
    assert train.lr_decay_style == expected


@pytest.mark.parametrize('train_scheduler', ['cosine', 'linear'])
def test_lr_decay_style_explicit_and_conflict(train_scheduler):
    """An explicit style stands; an explicit style conflicting with an explicit
    scheduler is refused; a scheduler with no mcore mapping leaves the style alone."""
    train = _explicit(TrainConfig(lr_decay_style='linear'), 'lr_decay_style')
    _derive_lr_decay_style(train, True)
    assert train.lr_decay_style == 'linear'

    train = _explicit(TrainConfig(lr_scheduler='cosine', lr_decay_style='linear'), 'lr_scheduler', 'lr_decay_style')
    with pytest.raises(ValueError, match='conflicts with'):
        _derive_lr_decay_style(train, True)

    train = _explicit(TrainConfig(lr_scheduler='wsd'), 'lr_scheduler')  # 'WSD' has no mcore mapping
    _derive_lr_decay_style(train, True)
    assert train.lr_decay_style == 'cosine'  # TrainConfig's own default stays

    # the transformers backend never derives
    train = TrainConfig(lr_scheduler='linear')
    _derive_lr_decay_style(train, False)
    assert train.lr_decay_style == 'cosine'


def test_virtual_pipeline_derivation(monkeypatch):
    """A layout implies the vpp width (stages / pp); 1 normalises to None; no vpp pins the
    two overlaps off and defaults batch_p2p_comm to its complement; a layout not divisible by pp
    is refused."""
    monkeypatch.setattr('swift.dev.config.process._layout_num_stages', lambda layout: {
        'dummy-circle-4': 4,
        'dummy-circle-8': 8
    }.get(layout))
    distributed = DistributedConfig(
        backend='megatron', pipeline_model_parallel_size=2, pipeline_model_parallel_layout='dummy-circle-4')
    _derive_virtual_pipeline(distributed, True)
    assert distributed.virtual_pipeline_model_parallel_size == 2
    assert distributed.batch_p2p_comm is (not distributed.overlap_p2p_comm)

    # vpp=1 normalises to None, and the overlaps go off
    distributed = DistributedConfig(backend='megatron', virtual_pipeline_model_parallel_size=1)
    _derive_virtual_pipeline(distributed, True)
    assert distributed.virtual_pipeline_model_parallel_size is None
    assert distributed.overlap_p2p_comm is False and distributed.align_param_gather is False
    assert distributed.batch_p2p_comm is True

    # a layout whose stage count is not divisible by pp is refused
    distributed = DistributedConfig(
        backend='megatron', pipeline_model_parallel_size=3, pipeline_model_parallel_layout='dummy-circle-8')
    with pytest.raises(ValueError, match='divisible by'):
        _derive_virtual_pipeline(distributed, True)


def test_grad_accum_dtype_derivation():
    """A megatron bf16 run with fp32 master grads accumulates in fp32; explicit or
    non-bf16 runs are untouched."""
    train = TrainConfig(main_grads_dtype='fp32')
    _derive_grad_accum_dtype(ModelConfig(torch_dtype='bfloat16'), train, True)
    assert train.accumulate_allreduce_grads_in_fp32 is True

    train = _explicit(TrainConfig(main_grads_dtype='fp32'), 'accumulate_allreduce_grads_in_fp32')
    _derive_grad_accum_dtype(ModelConfig(torch_dtype='bfloat16'), train, True)
    assert train.accumulate_allreduce_grads_in_fp32 is False  # explicit stays

    train = TrainConfig(main_grads_dtype='fp32')
    _derive_grad_accum_dtype(ModelConfig(torch_dtype='float16'), train, True)
    assert train.accumulate_allreduce_grads_in_fp32 is False  # fp16 not auto-upgraded

    train = TrainConfig(main_grads_dtype='fp32')
    _derive_grad_accum_dtype(ModelConfig(torch_dtype='bfloat16'), train, False)
    assert train.accumulate_allreduce_grads_in_fp32 is False  # transformers untouched


def test_recompute_granularity_none_normalisation():
    """The string 'none' becomes the None every downstream check tests against."""
    distributed = DistributedConfig(recompute_granularity='none')
    _normalize_recompute_granularity(distributed)
    assert distributed.recompute_granularity is None
    distributed = DistributedConfig(recompute_granularity='full')
    _normalize_recompute_granularity(distributed)
    assert distributed.recompute_granularity == 'full'


# --- multimodal / quantization ---------------------------------------------------------


def test_vit_gradient_checkpointing_derivation():
    """The vision tower follows the LLM tower's gradient checkpointing, an explicit value wins,
    and ``freeze_vit`` is deliberately not consulted."""
    train = TrainConfig()
    _derive_vit_gradient_checkpointing(train, TunerConfig(tuner='lora', freeze_vit=False))
    assert train.vit_gradient_checkpointing is True

    # The rule mirrors the LLM tower even on a frozen tower: `not freeze_vit` would silently
    # disable ViT checkpointing while the LLM tower keeps checkpointing.
    train = TrainConfig()
    _derive_vit_gradient_checkpointing(train, TunerConfig(tuner='lora', freeze_vit=True))
    assert train.vit_gradient_checkpointing is True

    train = TrainConfig(vit_gradient_checkpointing=False)
    _derive_vit_gradient_checkpointing(train, TunerConfig(tuner='lora', freeze_vit=False))
    assert train.vit_gradient_checkpointing is False  # explicit stays

    train = TrainConfig()
    _derive_vit_gradient_checkpointing(train, None)
    # Full-param runs get the same derivation: the tuner is irrelevant to the rule now.
    assert train.vit_gradient_checkpointing is True


@pytest.mark.parametrize('torch_dtype, expected', [('float16', 'float32'), ('float32', 'float32'),
                                                   ('bfloat16', 'bfloat16')])
def test_bnb_compute_dtype_mapping(torch_dtype, expected):
    """bnb's dequant compute dtype tracks the model dtype (fp16 computes in fp32 -- range)."""
    quantize = QuantizeConfig(quant_method='bnb')
    _derive_bnb_compute_dtype(ModelConfig(torch_dtype=torch_dtype), quantize)
    assert quantize.bnb_4bit_compute_dtype == expected
    # an explicit value and a non-bnb run are untouched
    quantize = QuantizeConfig(quant_method='bnb', bnb_4bit_compute_dtype='float16')
    _derive_bnb_compute_dtype(ModelConfig(torch_dtype='bfloat16'), quantize)
    assert quantize.bnb_4bit_compute_dtype == 'float16'
    # the derivation keys on the unset compute dtype only -- even a quant_method=None Config
    # carries the tracking default (anchoring actual behaviour: nothing branches on quant_method)
    quantize = QuantizeConfig()
    _derive_bnb_compute_dtype(ModelConfig(torch_dtype='bfloat16'), quantize)
    assert quantize.bnb_4bit_compute_dtype == 'bfloat16'
    quantize = QuantizeConfig()
    _derive_bnb_compute_dtype(ModelConfig(torch_dtype='awq'), quantize)  # unmapped dtype: no-op
    assert quantize.bnb_4bit_compute_dtype is None
    quantize = QuantizeConfig()
    _derive_bnb_compute_dtype(ModelConfig(torch_dtype='bfloat16'), None)  # no Config: no-op
    assert quantize.bnb_4bit_compute_dtype is None


# --- RL derivations ---------------------------------------------------------------------


def test_async_mode_folding():
    """legacy async_generate=True folds to one_step_off; an explicit async_mode wins."""
    rollout = RolloutConfig(async_generate=True, async_mode='none')
    _derive_async_mode(rollout)
    assert rollout.async_mode == 'one_step_off'
    rollout = RolloutConfig(async_generate=True, async_mode='fully_async')
    _derive_async_mode(rollout)
    assert rollout.async_mode == 'fully_async'
    rollout = RolloutConfig(async_generate=False, async_mode='none')
    _derive_async_mode(rollout)
    assert rollout.async_mode == 'none'


def test_rollout_derivations_reach_the_recipe_entry_point():
    """The colocate sleep level and the legacy async folding must run inside process_configs,
    which both entry points share -- not only in process_and_validate_configs, or a colocate
    run built in Python keeps its engine resident until the trainer OOMs."""

    def run(rollout):
        process_configs(
            ModelConfig(model='m'),
            TemplateConfig(),
            DatasetConfig(),
            TrainConfig(),
            DistributedConfig(),
            tuner_config=TunerConfig(tuner='lora'),
            rl_config=RLConfig(rl_type='grpo'),
            rollout_config=rollout,
        )
        return rollout

    rollout = run(RolloutConfig(sampler_mode='colocate', async_generate=True))
    assert rollout.sleep_level == 1
    assert rollout.async_mode == 'one_step_off'

    # An explicit sleep level, 0 included, is the caller's decision.
    assert run(_explicit(RolloutConfig(sampler_mode='colocate'), 'sleep_level')).sleep_level == 0
    # A sampler that does not time-share the trainer's GPUs keeps the engine resident.
    assert run(RolloutConfig(sampler_mode='standalone')).sleep_level == 0


def test_rm_task_type_derivation():
    """rl_type=rm trains a seq_cls head with num_labels=1; other rl_types and explicit
    task_types are untouched."""
    model = ModelConfig(model='m')
    _derive_rl_task_type(model, RLConfig(rl_type='rm'))
    assert model.task_type == 'seq_cls' and model.num_labels == 1

    model = ModelConfig(model='m', task_type='causal_lm', num_labels=3)
    _derive_rl_task_type(model, RLConfig(rl_type='rm'))
    assert model.task_type == 'causal_lm' and model.num_labels == 3  # only fills defaults

    model = ModelConfig(model='m')
    _derive_rl_task_type(model, RLConfig(rl_type='dpo'))
    assert model.task_type is None


@pytest.mark.parametrize(
    'rl_type, expected',
    [
        ('grpo', 0.04),
        ('gkd', 0.5),
        ('simpo', 2.0),
        ('rft', 0.0),
        ('dpo', 0.1),  # not in the table -> the generic 0.1
    ])
def test_rlhf_beta_defaults(rl_type, expected):
    """Each algorithm's default beta (the collected legacy table); explicit wins, and
    --beta 0 is preserved rather than overwritten."""
    rl = RLConfig(rl_type=rl_type)
    _derive_rl_beta(rl)
    assert rl.beta == expected
    rl = RLConfig(rl_type=rl_type, beta=0.0)
    _derive_rl_beta(rl)
    assert rl.beta == 0.0


def test_rlhf_loss_scale_derivation():
    """Every rl_type defaults loss_scale to last_round except grpo/ppo-with-max_turns
    (default -- both train every assistant turn via the shared multi-turn mask); an explicit
    loss_scale survives."""
    template = TemplateConfig()
    _derive_rl_loss_scale(template, RLConfig(rl_type='dpo'))
    assert template.loss_scale == 'last_round'

    template = TemplateConfig()
    _derive_rl_loss_scale(template, RLConfig(rl_type='rm'))
    assert template.loss_scale == 'last_round'

    template = TemplateConfig()
    _derive_rl_loss_scale(template, RLConfig(rl_type='grpo'), RolloutConfig(max_turns=4))
    assert template.loss_scale == 'default'

    template = TemplateConfig()
    _derive_rl_loss_scale(template, RLConfig(rl_type='grpo'))  # single-turn grpo stays last_round
    assert template.loss_scale == 'last_round'

    template = TemplateConfig()
    _derive_rl_loss_scale(template, RLConfig(rl_type='ppo'), RolloutConfig(max_turns=4))
    assert template.loss_scale == 'default'  # PPO multi-turn trains every turn

    template = TemplateConfig()
    _derive_rl_loss_scale(template, RLConfig(rl_type='ppo'))  # single-turn ppo stays last_round
    assert template.loss_scale == 'last_round'

    template = TemplateConfig(loss_scale='all')  # named programmatically: no parser, still explicit
    _derive_rl_loss_scale(template, RLConfig(rl_type='dpo'))
    assert template.loss_scale == 'all'


def test_mode_defaults_to_ray_on_both_entries():
    """The Config default is ray for every entry, so a programmatic run and the CLI agree; naming
    mode in the constructor is what opts out, without a parser-side _explicit_fields patch."""
    assert DistributedConfig().mode == 'ray'
    assert DistributedConfig()._explicit_fields == set()
    local = DistributedConfig(mode='local')
    assert local.mode == 'local' and local._explicit_fields == {'mode'}
    # The parser keeps the argv spelling as the record: a default it filled in is NOT explicit.
    from swift.dev.cli.parser import parse_configs

    (configs, _) = parse_configs([DistributedConfig], ['--parallel_spec', 'dp2'])
    (parsed, ) = configs
    assert parsed.mode == 'ray' and parsed._explicit_fields == {'parallel_spec'}
    (configs, _) = parse_configs([DistributedConfig], ['--mode', 'local'])
    (parsed, ) = configs
    assert parsed.mode == 'local' and parsed._explicit_fields == {'mode'}


def test_rlhf_ref_model_derivation():
    """full-param dpo/kto/ppo/grpo default ref_model to the policy model; grpo beta=0
    drops the reference; lora without ref_adapters needs an explicit one; a str ref_adapters
    is listified."""
    model = ModelConfig(model='m', model_type='qwen2')
    rl = RLConfig(rl_type='dpo')
    _derive_rl_ref_model(model, None, rl)
    assert rl.ref_model == 'm' and rl.ref_model_type == 'qwen2'

    rl = RLConfig(rl_type='grpo', beta=0.0, ref_model='someone')
    _derive_rl_ref_model(model, None, rl)
    assert rl.ref_model is None  # reference-free grpo needs none

    rl = RLConfig(rl_type='dpo')  # lora student: no silent adapter-based ref
    _derive_rl_ref_model(model, TunerConfig(tuner='lora'), rl)
    assert rl.ref_model is None

    rl = RLConfig(rl_type='dpo', ref_adapters='a')
    _derive_rl_ref_model(model, TunerConfig(tuner='lora'), rl)
    assert rl.ref_adapters == ['a'] and rl.ref_model == 'm'

    # LoRA + sync_ref_model suppresses the disable_adapter reference, so without an explicit ref
    # the EMA/KL anchor would silently not exist -- fail loudly instead.
    lora = TunerConfig(tuner='lora')
    with pytest.raises(ValueError, match='needs an explicit --ref_model'):
        _derive_rl_ref_model(model, lora, RLConfig(rl_type='grpo', beta=0.04, sync_ref_model=True))
    rl = RLConfig(rl_type='grpo', beta=0.04, sync_ref_model=True, ref_model='m')
    _derive_rl_ref_model(model, lora, rl)
    assert rl.ref_model == 'm'
    rl = RLConfig(rl_type='grpo', beta=0.04)
    _derive_rl_ref_model(model, None, rl)
    assert rl.ref_model == 'm' and rl.ref_model_type == 'qwen2'


def test_grpo_reward_defaults():
    """kl_in_reward only for the reinforce-family estimators; scale_rewards follows the
    per-estimator table."""
    rl = RLConfig(rl_type='grpo', advantage_estimator='rloo')
    _derive_grpo_reward_defaults(rl)
    assert rl.kl_in_reward is True and rl.scale_rewards == 'none'

    rl = RLConfig(rl_type='grpo')  # default estimator 'grpo'
    _derive_grpo_reward_defaults(rl)
    assert rl.kl_in_reward is False and rl.scale_rewards == 'group'

    rl = RLConfig(rl_type='grpo', advantage_estimator='reinforce_plus_plus')
    _derive_grpo_reward_defaults(rl)
    assert rl.kl_in_reward is True and rl.scale_rewards == 'batch'

    rl = RLConfig(rl_type='dpo')  # non-grpo untouched
    _derive_grpo_reward_defaults(rl)
    assert rl.kl_in_reward is None and rl.scale_rewards is None


@pytest.mark.parametrize(
    'rl_type, predict_with_generate, metric',
    [
        ('grpo', False, 'reward'),
        ('ppo', False, None),  # ppo stays unset: loss is not monotone in quality
        (None, True, 'rouge-l'),
        (None, False, 'eval_loss'),
        ('dpo', False, 'eval_loss'),
    ])
def test_best_model_metric_derivation(rl_type, predict_with_generate, metric):
    """grpo selects reward, generation eval selects rouge-l, plain training selects
    eval_loss (the supervised eval dict publishes prefixed keys), ppo leaves it unset;
    greater_is_better flips for loss."""
    train = TrainConfig(predict_with_generate=predict_with_generate)
    _derive_best_model_metric(train, RLConfig(rl_type=rl_type) if rl_type else None)
    assert train.metric_for_best_model == metric
    if metric is not None:
        assert train.greater_is_better == ('loss' not in metric)


# --- dataset-side derivations -----------------------------------------------------------


def test_packing_and_split_ratio_derivation():
    """packing forces the padding-free representation and inherits max_length as the
    packing length; split_dataset_ratio is zeroed once a real val set (or streaming) exists."""
    dataset, template = DatasetConfig(packing=True), TemplateConfig(max_length=512)
    _derive_packing(dataset, template)
    assert template.padding_free is True and dataset.packing_length == 512

    dataset = DatasetConfig(dataset=['d'], val_dataset=['v'], split_dataset_ratio=0.05)
    _derive_split_dataset_ratio(dataset)
    assert dataset.split_dataset_ratio == 0.0

    dataset = DatasetConfig(dataset=['d'], streaming=True, split_dataset_ratio=0.05)
    _derive_split_dataset_ratio(dataset)
    assert dataset.split_dataset_ratio == 0.0

    dataset = DatasetConfig(dataset=['d'], split_dataset_ratio=0.05)
    _derive_split_dataset_ratio(dataset)
    assert dataset.split_dataset_ratio == 0.05  # no val / no streaming: keep carving


def test_per_token_loss_derivation():
    """plain megatron causal-LM training averages per token; an RL run averages per batch;
    an explicit value and the transformers backend are untouched."""
    train = TrainConfig()
    _derive_per_token_loss(ModelConfig(task_type='causal_lm'), train, None, True)
    assert train.calculate_per_token_loss is True

    train = TrainConfig()
    _derive_per_token_loss(ModelConfig(task_type='causal_lm'), train, RLConfig(rl_type='grpo'), True)
    assert train.calculate_per_token_loss is False

    train = TrainConfig(calculate_per_token_loss=False)
    _derive_per_token_loss(ModelConfig(task_type='causal_lm'), train, None, True)
    assert train.calculate_per_token_loss is False

    train = TrainConfig()
    _derive_per_token_loss(ModelConfig(task_type='causal_lm'), train, None, False)
    assert train.calculate_per_token_loss is None


# --- resolution steps (hub monkeypatched) ------------------------------------------------


def test_resolve_model_snapshots_and_keeps_id(monkeypatch):
    """bootstrap resolves the model id to its local snapshot while preserving the portable
    id on a transient attribute (args.json records it)."""
    calls = []

    def fake_download(model, *, revision=None, use_hf=None, hub_token=None):
        calls.append((model, revision))
        return '/cache/models/m'

    monkeypatch.setattr('swift.dev.utils.hub.safe_snapshot_download', fake_download)
    model = ModelConfig(model='m', model_revision='v2')
    _resolve_model(model, DatasetConfig())
    assert model.model == '/cache/models/m'
    assert model._model_id_or_path == 'm'
    assert calls == [('m', 'v2')]
    # an empty model is a no-op
    model = ModelConfig()
    _resolve_model(model, None)
    assert model.model is None


def test_resolve_adapters_keeps_served_names(monkeypatch):
    """each adapter path is resolved to its local snapshot with the served name re-attached,
    so deploy's routing label survives the resolution."""

    def fake_download(path, *, revision=None, use_hf=None, hub_token=None):
        return f'/cache/{path}'

    monkeypatch.setattr('swift.dev.utils.hub.safe_snapshot_download', fake_download)
    tuner = TunerConfig(adapters=['pol=a', 'b'])
    _resolve_adapters(tuner, None)
    assert tuner.adapters == ['pol=/cache/a', '/cache/b']


def test_split_served_name():
    """``name=path`` splits only when the head is a bare name; paths containing ``=`` and
    windows-style heads survive; a bare path reads as (None, path)."""
    assert split_served_name('a=/tmp/l1') == ('a', '/tmp/l1')
    assert split_served_name('/tmp/x=1') == (None, '/tmp/x=1')  # '/' in head: no split
    assert split_served_name('rel/path') == (None, 'rel/path')
    assert split_served_name('name') == (None, 'name')
    assert split_served_name('C:\\x') == (None, 'C:\\x')  # '\\' in head: no split
    assert split_served_name('a=C:\\x') == ('a', 'C:\\x')  # head 'a' is a bare name: splits


# --- bootstrap side effects ---------------------------------------------------------------


def test_prepare_output_dir_versioning(tmp_path):
    """the output dir is absolutised; add_version stamps a version subdir; create_output_dir
    off leaves the filesystem untouched; a missing resume path is refused."""
    checkpoint = CheckpointConfig(output_dir=str(tmp_path / 'run'))
    _prepare_output_dir(checkpoint, add_version=True, create_output_dir=True)
    assert checkpoint.output_dir.startswith(str((tmp_path / 'run').resolve()))
    assert 'v' in os.path.basename(checkpoint.output_dir)  # the version stamp
    assert os.path.isdir(checkpoint.output_dir)

    checkpoint = CheckpointConfig(output_dir=str(tmp_path / 'plain'))
    _prepare_output_dir(checkpoint, add_version=False, create_output_dir=False)
    assert checkpoint.output_dir == str((tmp_path / 'plain').resolve())
    assert not os.path.exists(checkpoint.output_dir)

    checkpoint = CheckpointConfig(resume_from_checkpoint=str(tmp_path / 'missing'))
    with pytest.raises(ValueError, match='does not exist'):
        _prepare_output_dir(checkpoint, add_version=False, create_output_dir=False)


def test_prepare_output_dir_keeps_a_remote_resume_handle_verbatim(tmp_path):
    """remote: the resume handle names a checkpoint in the SERVER's store, so it is kept
    verbatim -- no abspath gluing of the client cwd and no local existence probe."""
    uri = 'twinkle://training_0e1f02a197944f3fbe348bbc4713c9f0/weights/checkpoint-10'
    checkpoint = CheckpointConfig(output_dir=str(tmp_path / 'run'), resume_from_checkpoint=uri)
    _prepare_output_dir(checkpoint, add_version=False, create_output_dir=False, remote_mode=True)
    assert checkpoint.resume_from_checkpoint == uri
    # The same handle under a local run has no resolver: the hub download refuses any scheme it
    # does not know instead of parsing it as a hub organisation name.
    checkpoint = CheckpointConfig(resume_from_checkpoint=uri)
    with pytest.raises(ValueError, match='is not a source this function resolves'):
        _prepare_output_dir(checkpoint, add_version=False, create_output_dir=False)


def test_export_model_kwargs_uppercases_into_environ(monkeypatch):
    """model_kwargs entries are exported as UPPERCASE env vars (the twinkle pre-import knobs)."""
    for key in ('CLI_RUNTIME_TEST', ):
        monkeypatch.delenv(key, raising=False)
    _export_model_kwargs(ModelConfig(model_kwargs={'cli_runtime_test': 'yes'}))
    assert os.environ['CLI_RUNTIME_TEST'] == 'yes'
    _export_model_kwargs(ModelConfig())  # None is a no-op


def test_login_hub_only_with_token(monkeypatch):
    """a hub_token triggers the hub login; without one the login is never attempted."""
    logins = []
    monkeypatch.setattr('swift.dev.utils.hub.get_hub',
                        lambda use_hf: type('H', (), {'try_login': staticmethod(lambda token: logins.append(token))})())
    _login_hub(DatasetConfig(hub_token='tok'))
    assert logins == ['tok']
    _login_hub(DatasetConfig())
    _login_hub(None)
    assert logins == ['tok']


def test_mtp_compat_fix(monkeypatch):
    """The megatron shim clears the loss scaling factor when there are no MTP layers, or
    validate_configs rejects an otherwise ordinary run; ``--mtp_num_layers`` is the whole switch.
    """
    from swift.dev.cli._megatron_compat import _fix_mtp

    monkeypatch.delenv('WORLD_SIZE', raising=False)
    model = ModelConfig(mtp_num_layers=None, mtp_loss_scaling_factor=0.1)
    _fix_mtp(model)
    assert model.mtp_loss_scaling_factor is None

    model = ModelConfig(mtp_num_layers=1, mtp_loss_scaling_factor=0.1)
    _fix_mtp(model)
    assert model.mtp_loss_scaling_factor == 0.1 and not model.mtp_freeze


def test_rlhf_teacher_self_distillation_detection():
    """A teacher that IS the student with no teacher_adapters is self-distillation -- the flag
    is set and the teacher list drops to None; a str teacher_model is listified; a distinct
    teacher keeps the list."""
    model = ModelConfig(model='m')
    rl = RLConfig(rl_type='gkd', teacher_model='m')
    _derive_rl_teacher(model, TunerConfig(tuner='lora'), rl)
    assert rl._teacher_use_disable_adapter is True and rl.teacher_model is None

    rl = RLConfig(rl_type='gkd', teacher_model='other')
    _derive_rl_teacher(model, None, rl)
    assert rl.teacher_model == ['other'] and not getattr(rl, '_teacher_use_disable_adapter', False)

    rl = RLConfig(rl_type='gkd', teacher_model='m', teacher_adapters='t')
    _derive_rl_teacher(model, None, rl)
    assert rl.teacher_model == ['m'] and rl.teacher_adapters == ['t']  # adapters: not self-distill


# --- sampler parallel spec ---------------------------------------------------------------


def test_sampler_parallel_spec_splits_into_vllm_knobs():
    """The sampler's spec lands on the vllm knobs; the other engine's knobs stay untouched."""
    rollout = RolloutConfig(sampler_parallel_spec='tp2pp1dp2')
    _derive_sampler_parallel_spec(rollout)
    assert (rollout.vllm_tensor_parallel_size, rollout.vllm_pipeline_parallel_size,
            rollout.vllm_data_parallel_size) == (2, 1, 2)
    assert (rollout.sglang_tp_size, rollout.sglang_pp_size, rollout.sglang_dp_size) == (1, 1, 1)


def test_sampler_parallel_spec_follows_the_engine():
    """Under rollout_sampler='sglang' the same spec lands on the sglang knobs instead."""
    rollout = RolloutConfig(rollout_sampler='sglang', sampler_parallel_spec='tp2')
    _derive_sampler_parallel_spec(rollout)
    assert rollout.sglang_tp_size == 2
    assert rollout.vllm_tensor_parallel_size == 1


def test_sampler_parallel_spec_leaves_unnamed_axes_alone():
    """Only the axes named in the spec are written; a partial spec never resets the rest."""
    rollout = RolloutConfig(vllm_data_parallel_size=4, sampler_parallel_spec='tp2')
    rollout._explicit_fields = {'vllm_data_parallel_size'}
    _derive_sampler_parallel_spec(rollout)
    assert rollout.vllm_tensor_parallel_size == 2
    assert rollout.vllm_data_parallel_size == 4  # not named by the spec, explicit value stands


def test_sampler_parallel_spec_conflicts_with_a_different_explicit_knob():
    """An engine knob the user set to a different value is a conflict; an equal one is fine."""
    rollout = _explicit(RolloutConfig(sampler_parallel_spec='tp2'), 'vllm_tensor_parallel_size')
    rollout.vllm_tensor_parallel_size = 4
    with pytest.raises(ValueError, match='different sampler TP'):
        _derive_sampler_parallel_spec(rollout)
    rollout.vllm_tensor_parallel_size = 2
    _derive_sampler_parallel_spec(rollout)
    assert rollout.vllm_tensor_parallel_size == 2


def test_sampler_parallel_spec_is_idempotent():
    """A second run (process_configs is repeatable) must not trip its own conflict check."""
    rollout = RolloutConfig(sampler_parallel_spec='tp2dp2')
    _derive_sampler_parallel_spec(rollout)
    _derive_sampler_parallel_spec(rollout)
    assert (rollout.vllm_tensor_parallel_size, rollout.vllm_data_parallel_size) == (2, 2)


def test_sampler_parallel_spec_rejects_axes_the_engine_lacks():
    """Only tp/pp/dp map onto a sampler engine; a training-only axis or the sp flag is refused."""
    for spec in ('tp2cp2', 'tp2ep2', 'sp'):
        with pytest.raises(ValueError, match='only tp/pp/dp'):
            _derive_sampler_parallel_spec(RolloutConfig(sampler_parallel_spec=spec))


def test_sampler_parallel_spec_reaches_process_configs():
    """The split must run inside process_configs, which both entry points share."""
    rollout = RolloutConfig(sampler_parallel_spec='tp2')
    process_configs(
        ModelConfig(model='m'),
        TemplateConfig(),
        DatasetConfig(),
        TrainConfig(),
        DistributedConfig(),
        rollout_config=rollout,
    )
    assert rollout.vllm_tensor_parallel_size == 2


# --- trainer world size --------------------------------------------------------------


def test_world_size_comes_from_the_parallel_spec():
    """parallel_spec names the width through its axes; nothing has to repeat the card count."""
    assert DistributedConfig(mode='ray', parallel_spec='dp2').world_size == 2
    assert DistributedConfig(mode='ray', parallel_spec='dp2tp2').world_size == 4
    assert DistributedConfig(mode='local', parallel_spec='tp2').world_size == 2


def test_world_size_falls_back_to_visible_devices(monkeypatch):
    """Without a spec a ray driver takes every visible device, unless NPROC_PER_NODE seeds it."""
    import sys
    import types

    # Inject the utils module rather than importing it: its real import pulls the model stack.
    fake = types.SimpleNamespace(visible_device_count=lambda: 3)
    monkeypatch.setitem(sys.modules, 'swift.dev.utils.torch_utils', fake)
    for name in ('NPROC_PER_NODE', 'WORLD_SIZE'):
        monkeypatch.delenv(name, raising=False)
    assert DistributedConfig(mode='ray').world_size == 3
    monkeypatch.setenv('NPROC_PER_NODE', '2')
    assert DistributedConfig(mode='ray').world_size == 2


def test_world_size_fallback_is_resolved_once_on_the_driver(monkeypatch):
    """A worker actor only sees its own card(s): the count resolved on the driver is the one kept."""
    import sys
    import types

    visible = {'count': 3}
    fake = types.SimpleNamespace(visible_device_count=lambda: visible['count'])
    monkeypatch.setitem(sys.modules, 'swift.dev.utils.torch_utils', fake)
    for name in ('NPROC_PER_NODE', 'WORLD_SIZE'):
        monkeypatch.delenv(name, raising=False)
    dc = DistributedConfig(mode='ray')
    assert dc.world_size == 3
    visible['count'] = 1
    assert dc.world_size == 3
    assert DistributedConfig(mode='ray').world_size == 1


def test_world_size_reads_the_torchrun_launcher_in_local_mode(monkeypatch):
    """A torchrun-launched Megatron trainer declares its count in WORLD_SIZE; the transformers
    backend keeps None in local mode and reads the process group when it builds."""
    monkeypatch.delenv('NPROC_PER_NODE', raising=False)
    monkeypatch.setenv('WORLD_SIZE', '3')
    assert DistributedConfig(backend='megatron', mode='local').world_size == 3
    assert DistributedConfig(mode='local').world_size is None
    monkeypatch.delenv('WORLD_SIZE', raising=False)
    assert DistributedConfig(backend='megatron', mode='local').world_size is None


# --- bare card count ------------------------------------------------------------------


@pytest.mark.parametrize('bare', [4, '4', ' 4 ', '04'])
def test_bare_card_count_is_normalized_at_construction(bare):
    """Every reader sees the canonical spelling, also before process_configs runs (the Megatron shim,
    the webui) or without it (a config built in Python)."""
    assert DistributedConfig(mode='ray', parallel_spec=bare).parallel_spec == 'dp4'


@pytest.mark.parametrize('bare', [True, 0, -1, 4.5, '4.5'])
def test_bare_card_count_is_refused(bare):
    with pytest.raises(ValueError, match='bare card count must be a positive integer'):
        DistributedConfig(mode='ray', parallel_spec=bare)


def test_megatron_shim_reads_a_bare_card_count_before_process_configs(monkeypatch):
    """configure_megatron derives the gradient accumulation before process_configs is reached."""
    from swift.dev.cli._megatron_compat import configure_megatron
    from swift.dev.config import ModelConfig, TunerConfig

    for name in ('NPROC_PER_NODE', 'WORLD_SIZE'):
        monkeypatch.delenv(name, raising=False)
    distributed = DistributedConfig(mode='ray', backend='megatron', parallel_spec='4')
    train = TrainConfig(per_device_train_batch_size=1, global_batch_size=32)
    configure_megatron(ModelConfig(model='m'), train, distributed, TunerConfig())
    assert distributed.parallel_spec == 'dp4'
    assert train.gradient_accumulation_steps == 8


def test_every_parallel_spec_field_is_normalized_by_process_configs():
    """The other holders (sampler, critic, reward channels) are normalized where they are derived;
    a reward channel's per-model LIST normalizes element-wise (a bare count inside a list too)."""
    rollout, rl = RolloutConfig(sampler_parallel_spec='2'), RLConfig(rl_type='grpo', critic_parallel_spec='4')
    reward = RewardConfig(orm_parallel_spec=['2', 'dp1'], prm_parallel_spec=['4'])
    process_configs(
        ModelConfig(model='m'),
        TemplateConfig(),
        DatasetConfig(),
        TrainConfig(),
        DistributedConfig(),
        rollout_config=rollout,
        rl_config=rl,
        reward_config=reward,
    )
    assert rollout.sampler_parallel_spec == 'dp2'
    assert rl.critic_parallel_spec == 'dp4'
    assert reward.orm_parallel_spec == ['dp2', 'dp1']
    assert reward.prm_parallel_spec == ['dp4']
    # Idempotent: a second pass leaves the normalized lists alone.
    process_configs(
        ModelConfig(model='m'),
        TemplateConfig(),
        DatasetConfig(),
        TrainConfig(),
        DistributedConfig(),
        rollout_config=rollout,
        rl_config=rl,
        reward_config=reward,
    )
    assert reward.orm_parallel_spec == ['dp2', 'dp1']


# --- sandbox_rewards legacy spellings ---------------------------------------------------


@pytest.mark.parametrize(
    'names, expected',
    [
        (['true'], ['org/rm-a', 'org/rm-b']),  # the old --sandbox_rewards true serves every model id
        (['TRUE'], ['org/rm-a', 'org/rm-b']),  # case-insensitive, like the old bool parsing
        (True, ['org/rm-a', 'org/rm-b']),  # a Python-built bool takes the same path
        (['false'], None),  # the old off spelling serves nothing
        ([], None),
        (None, None),
        (False, None),
        (['org/rm-a'], ['org/rm-a']),  # a real subset list is left to validate's subset check
    ])
def test_derive_sandbox_rewards_maps_legacy_spellings(names, expected):
    rollout = RolloutConfig()
    rollout.sandbox_rewards = names
    _derive_sandbox_rewards(rollout, RewardConfig(orm=['accuracy', 'org/rm-a', 'org/rm-b']))
    assert rollout.sandbox_rewards == expected  # rules never enter the served list
    _derive_sandbox_rewards(rollout, RewardConfig(orm=['accuracy', 'org/rm-a', 'org/rm-b']))
    assert rollout.sandbox_rewards == expected  # idempotent


def test_derive_sandbox_rewards_true_without_models_is_refused():
    """true asks to serve the --orm models; a channel of rules alone has nothing to serve."""
    rollout = RolloutConfig()
    rollout.sandbox_rewards = ['true']
    with pytest.raises(ValueError, match='names none'):
        _derive_sandbox_rewards(rollout, RewardConfig(orm=['accuracy']))
    with pytest.raises(ValueError, match='names none'):
        _derive_sandbox_rewards(rollout, None)


def test_derive_sandbox_rewards_true_maps_adapter_service_names():
    """true serves every model SLOT by service name: an adapter slot by its directory basename (one base
    broadcasting to N adapters yields N served names), a bare RM by its model id."""
    reward = RewardConfig(orm=['accuracy', 'org/base'], orm_adapters=['/ckpts/rm_page', '/ckpts/rm_style'])
    rollout = RolloutConfig()
    rollout.sandbox_rewards = ['true']
    _derive_sandbox_rewards(rollout, reward)
    assert rollout.sandbox_rewards == ['rm_page', 'rm_style']  # rules never enter the served list
    _derive_sandbox_rewards(rollout, reward)
    assert rollout.sandbox_rewards == ['rm_page', 'rm_style']  # idempotent


# --- sampler layout -------------------------------------------------------------------


def test_colocate_sampler_defaults_to_one_replica_per_card():
    """Under colocate a sampler without a layout of its own takes every trainer card."""
    rollout = RolloutConfig(sampler_mode='colocate')
    process_configs(
        ModelConfig(model='m'),
        TemplateConfig(),
        DatasetConfig(),
        TrainConfig(),
        DistributedConfig(parallel_spec='dp2'),
        rollout_config=rollout,
    )
    assert rollout.sampler_parallel_spec == 'dp2'
    assert rollout.vllm_data_parallel_size == 2


def test_colocate_sampler_spec_leaves_an_engine_it_cannot_split_to_validation():
    """An engine with no width knobs is refused by validation, not by a KeyError in the derivation."""
    rollout = RolloutConfig(sampler_mode='colocate', rollout_sampler='transformers', sampler_parallel_spec='dp1')
    process_configs(
        ModelConfig(model='m'),
        TemplateConfig(),
        DatasetConfig(),
        TrainConfig(),
        DistributedConfig(parallel_spec='dp1'),
        rollout_config=rollout,
    )
    assert rollout.sampler_parallel_spec == 'dp1'


def test_colocate_sampler_spec_waits_for_a_declared_card_count():
    """Nothing declares the trainer's cards (a local run): no layout is written, not 'dpNone'."""
    rollout = RolloutConfig(sampler_mode='colocate')
    process_configs(
        ModelConfig(model='m'),
        TemplateConfig(),
        DatasetConfig(),
        TrainConfig(),
        DistributedConfig(mode='local'),
        rollout_config=rollout,
    )
    assert rollout.sampler_parallel_spec is None


# --- the sampler's layout where the sampler IS the run (infer / eval / deploy) -----------


def _sampler_parallel(distributed_config, rollout_config=None, backend='vllm'):
    from swift.dev.config import sampler_engine_parallel

    return sampler_engine_parallel(distributed_config, rollout_config, backend)


def test_sampler_engine_parallel_reads_the_layout_axes(monkeypatch):
    """parallel_spec is the sampler's layout: tp/pp are the engine width, dp the replica count, and
    an unnamed replica count leaves every card to one more worker."""
    import sys
    import types

    fake = types.SimpleNamespace(visible_device_count=lambda: 8)
    monkeypatch.setitem(sys.modules, 'swift.dev.utils.torch_utils', fake)
    for name in ('NPROC_PER_NODE', 'WORLD_SIZE'):
        monkeypatch.delenv(name, raising=False)

    assert _sampler_parallel(DistributedConfig(parallel_spec='tp2')) == (2, 1, None)
    assert _sampler_parallel(DistributedConfig(parallel_spec='tp2pp2')) == (2, 2, None)
    assert _sampler_parallel(DistributedConfig(parallel_spec='dp2tp2')) == (2, 1, 2)
    # a bare card count is one replica per card
    assert _sampler_parallel(DistributedConfig(parallel_spec=8)) == (1, 1, 8)
    # no layout: the engine's own size knobs spell the same widths, one size at a time
    assert _sampler_parallel(DistributedConfig(), RolloutConfig(vllm_tensor_parallel_size=4)) == (4, 1, None)
    # dp is the replica count, so a layout spelling both axes must agree with both knobs
    assert _sampler_parallel(
        DistributedConfig(parallel_spec='dp4tp2'),
        RolloutConfig(vllm_tensor_parallel_size=2, vllm_data_parallel_size=4)) == (2, 1, 4)
    # a knob left alone is filled from the layout
    assert _sampler_parallel(DistributedConfig(parallel_spec='tp2'), RolloutConfig()) == (2, 1, None)
    # SGLang reads its own knobs
    assert _sampler_parallel(DistributedConfig(), RolloutConfig(sglang_tp_size=2, sglang_pp_size=2),
                             'sglang') == (2, 2, None)


def test_sampler_engine_parallel_refuses_what_it_cannot_honour():
    """A knob disagreeing with the layout, a training-only axis and a replica count that does not
    span the cards are errors, never a silently dropped half of the layout."""
    # the two spellings describe different widths
    with pytest.raises(ValueError, match='different sampler layouts'):
        _sampler_parallel(DistributedConfig(parallel_spec='tp4'), RolloutConfig(vllm_tensor_parallel_size=2))
    # the dp axis names replicas as well: 8 of them cannot agree with a knob naming 4
    with pytest.raises(ValueError, match='different sampler layouts'):
        _sampler_parallel(DistributedConfig(parallel_spec='dp8'), RolloutConfig(vllm_data_parallel_size=4))
    # the same width through both spellings is fine
    assert _sampler_parallel(DistributedConfig(parallel_spec='tp2'),
                             RolloutConfig(vllm_tensor_parallel_size=2)) == (2, 1, None)
    # the sampler engine has no cp / ep / ... axis
    with pytest.raises(ValueError, match=r"no \['cp_size'\] axis"):
        _sampler_parallel(DistributedConfig(parallel_spec='tp2cp2'))
    # transformers ('pt') has no tensor parallelism either
    with pytest.raises(ValueError, match='transformers sampler has no'):
        _sampler_parallel(DistributedConfig(parallel_spec='tp2'), backend='pt')
    assert _sampler_parallel(DistributedConfig(parallel_spec='dp2'), backend='transformers') == (1, 1, 2)
    # a written replica count spans the run's cards exactly: 2 replicas of a 4-way engine are 8
    # cards, and a 2-card run cannot hold them
    with pytest.raises(ValueError, match=r'\(8 cards\), but the run has 2 cards'):
        _sampler_parallel(DistributedConfig(parallel_spec='dp2'), RolloutConfig(vllm_tensor_parallel_size=4))
    # 'openai' / 'no' build no engine: no layout of theirs to refuse
    assert _sampler_parallel(DistributedConfig(parallel_spec='tp2'), backend='openai') == (1, 1, None)


def test_sampler_engine_parallel_matches_a_written_replica_count_to_the_visible_cards(monkeypatch):
    """Without a layout the run's cards are the visible ones: a dp knob naming fewer replicas than
    those cards hold is refused, because the engine's data parallelism is replaced by the workers."""
    import sys
    import types

    fake = types.SimpleNamespace(visible_device_count=lambda: 8)
    monkeypatch.setitem(sys.modules, 'swift.dev.utils.torch_utils', fake)
    for name in ('NPROC_PER_NODE', 'WORLD_SIZE'):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(ValueError, match=r'--vllm_data_parallel_size=2 .* \(2 cards\), but the run has 8 cards'):
        _sampler_parallel(DistributedConfig(), RolloutConfig(vllm_data_parallel_size=2))
    # an in-process run declares no card count: nothing to match against
    assert _sampler_parallel(DistributedConfig(mode='local'), RolloutConfig(vllm_data_parallel_size=2)) == (1, 1, 2)


def test_learning_rate_default_follows_the_family_and_the_tuner():
    """A learning rate nobody wrote is filled where both entry points meet: 1e-5 for SFT and 1e-6 for RL,
    ten times that under an adapter. A written rate stands, a default-valued one included. A command that
    only runs a model (``training=False``) leaves the placeholder TrainConfig alone."""

    def run(*, tuner=None, rl=None, train=None, training=True):
        train = train or TrainConfig()
        process_configs(
            ModelConfig(model='m'),
            TemplateConfig(),
            DatasetConfig(),
            train,
            DistributedConfig(),
            tuner_config=tuner,
            rl_config=rl,
            training=training)
        return train.learning_rate

    assert run() == 1e-5
    assert run(tuner=TunerConfig(tuner='full')) == 1e-5
    assert run(tuner=TunerConfig()) == 1e-4
    assert run(tuner=TunerConfig(tuner='trainable_tokens')) == 1e-4
    assert run(tuner=TunerConfig(tuner='full'), rl=RLConfig(rl_type='grpo')) == 1e-6
    assert run(tuner=TunerConfig(), rl=RLConfig(rl_type='grpo')) == 1e-5
    assert run(tuner=TunerConfig(), rl=RLConfig(rl_type='dpo')) == 1e-5
    # a rate the user wrote is never replaced
    assert run(tuner=TunerConfig(), train=TrainConfig(learning_rate=1e-5)) == 1e-5
    assert run(
        tuner=TunerConfig(tuner='full'), rl=RLConfig(rl_type='grpo'), train=TrainConfig(learning_rate=3e-4)) == 3e-4
    # idempotent: the second pass derives the same rate
    train = TrainConfig()
    assert run(tuner=TunerConfig(), train=train) == run(tuner=TunerConfig(), train=train) == 1e-4
    # infer / eval / deploy / export / merge train nothing: no rate is derived, not even the adapter's
    assert run(tuner=TunerConfig(), training=False) == TrainConfig().learning_rate == 1e-5
    assert run(rl=RLConfig(rl_type='grpo'), training=False) == TrainConfig().learning_rate == 1e-5


# --- MTP depth: config stage must not reach the hub --------------------------------------


def test_mtp_auto_defers_past_config_processing(monkeypatch):
    """'auto' reads the checkpoint, so config processing keeps the sentinel instead of downloading:
    a hub id on a cold cache must not be resolved here (v4 resolves it in get_mcore_model_config)."""

    def refuse(*args, **kwargs):
        raise AssertionError('config processing reached the hub resolver')

    monkeypatch.setattr('swift.dev.utils.hub.safe_snapshot_download', refuse)
    model = ModelConfig(model='some-org/some-mtp-model', mtp_num_layers='auto')
    _derive_mtp(model, True, DistributedConfig(backend='megatron'))
    assert model.mtp_num_layers == 'auto'
    # The factor stays until the depth is known; clearing it here would mute a detected head.
    assert model.mtp_loss_scaling_factor == 0.1


def test_mtp_auto_degrades_loudly_without_a_local_dir(caplog):
    """A served id is only probeable on the backend: say MTP is off and why, never silently."""
    model = ModelConfig(model='served-model-id', mtp_num_layers='auto')
    with caplog.at_level('WARNING'):
        resolve_mtp_auto(model)
    assert model.mtp_num_layers is None and model.mtp_loss_scaling_factor is None
    assert 'needs a resolved local checkpoint directory' in caplog.text


def test_explicit_mtp_depth_is_untouched(monkeypatch):

    def refuse(*args, **kwargs):
        raise AssertionError('an explicit depth must not resolve anything')

    monkeypatch.setattr('swift.dev.utils.hub.safe_snapshot_download', refuse)
    model = ModelConfig(model='some-org/some-mtp-model', mtp_num_layers=2)
    _derive_mtp(model, True, DistributedConfig(backend='megatron'))
    resolve_mtp_auto(model)
    assert model.mtp_num_layers == 2 and model.mtp_loss_scaling_factor == 0.1


def test_fused_log_probs_option_lands_on_train_config():
    # D3 (#10951): the fused_log_probs CLI option must land on TrainConfig (not silently dropped),
    # both explicitly true and default false. The builder reads it at model.py:1406/1984.
    from swift.dev.cli.sft import parse_sft_configs
    on = parse_sft_configs(['--model', 'Qwen/Qwen3.5-4B', '--fused_log_probs', 'true'])
    assert on['train_config'].fused_log_probs is True
    off = parse_sft_configs(['--model', 'Qwen/Qwen3.5-4B'])
    assert off['train_config'].fused_log_probs is False
