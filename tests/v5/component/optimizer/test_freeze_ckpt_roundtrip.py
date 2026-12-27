# Copyright (c) ModelScope Contributors. All rights reserved.
"""freeze_llm / freeze_vit / freeze_aligner survive the full->None fold and a checkpoint args.json roundtrip."""

import json
import os

from swift.dev.cli.parser import _restore_checkpoint_args, select_tuner
from swift.dev.config import CheckpointConfig, GenerationConfig, ModelConfig, RLConfig, TemplateConfig, TunerConfig
from swift.dev.recipe.utils import write_ckpt_args_json

FREEZE_KEYS = ('freeze_llm', 'freeze_vit', 'freeze_aligner')


def test_default_full_folds_to_none():
    assert select_tuner(TunerConfig(tuner='full')) is None
    assert select_tuner(None) is None


def test_explicit_freeze_llm_true_full_is_kept():
    tuner = TunerConfig(tuner='full', freeze_llm=True)
    assert 'freeze_llm' in tuner._explicit_fields
    assert select_tuner(tuner) is tuner


def test_explicit_knob_equal_to_default_folds_like_the_default():
    # keeps_full_freeze compares VALUES, not the explicit-field set: a knob equal to the class default
    # folds to None (same defaults apply); only non-default knob-carrying configs survive.
    assert select_tuner(TunerConfig(tuner='full', freeze_vit=True)) is None


def test_adapter_config_is_always_kept():
    tuner = TunerConfig(tuner='lora')
    assert select_tuner(tuner) is tuner


def test_restored_freeze_values_survive_without_explicit_fields(tmp_path):
    # The resume path: values land on the config via setattr (NOT named at construction), so they
    # are absent from _explicit_fields; select_tuner must compare VALUES, not the explicit set.
    tuner = TunerConfig(tuner='full')
    tuner.freeze_vit = False  # what _restore_checkpoint_args does, spelled out
    assert 'freeze_vit' not in tuner._explicit_fields
    assert select_tuner(tuner) is tuner


def test_write_ckpt_args_json_persists_freeze_keys(tmp_path):
    ckpt = str(tmp_path)
    tuner = TunerConfig(tuner='full', freeze_llm=True, freeze_vit=False, freeze_aligner=False)
    write_ckpt_args_json(ckpt, None, ModelConfig(model=ckpt), TemplateConfig(), tuner)
    with open(os.path.join(ckpt, 'args.json'), encoding='utf-8') as f:
        args = json.load(f)
    assert args['tuner_type'] == 'full'
    assert args['freeze_llm'] is True
    assert args['freeze_vit'] is False
    assert args['freeze_aligner'] is False


def test_freeze_keys_roundtrip_through_restore(tmp_path):
    # Write side: a full run that froze the LLM and unfroze vit/aligner.
    ckpt = str(tmp_path)
    writer_tuner = TunerConfig(tuner='full', freeze_llm=True, freeze_vit=False, freeze_aligner=False)
    write_ckpt_args_json(ckpt, None, ModelConfig(model=ckpt), TemplateConfig(), writer_tuner)

    # Read side: a fresh default full config resumes with --load_args (default_load_args=True).
    reader_tuner = TunerConfig(tuner='full')
    configs = [ModelConfig(model=ckpt), reader_tuner, CheckpointConfig()]
    _restore_checkpoint_args(configs, default_load_args=True)
    assert reader_tuner.freeze_llm is True
    assert reader_tuner.freeze_vit is False
    assert reader_tuner.freeze_aligner is False
    # Restored by setattr: none of the three was named by the holder.
    assert not set(FREEZE_KEYS) & set(reader_tuner._explicit_fields)
    # ...and the restored config survives the full->None fold (the resume keeps its towers frozen).
    assert select_tuner(reader_tuner) is reader_tuner


def test_teacher_config_roundtrip_through_restore(tmp_path):
    ckpt = str(tmp_path)
    writer_rl = RLConfig(
        rl_type='gkd',
        teacher_model=['teacher'],
        teacher_backend='model',
        gkd_logits_topk=None,
        lmbda=0.5,
        teacher_deepspeed='zero2',
        offload_teacher_model=True)
    write_ckpt_args_json(ckpt, None, ModelConfig(model=ckpt), TemplateConfig(), rl_config=writer_rl)
    with open(os.path.join(ckpt, 'args.json'), encoding='utf-8') as f:
        args = json.load(f)
    assert args['teacher_model'] == ['teacher']
    assert args['teacher_backend'] == 'model'
    assert args['gkd_logits_topk'] is None
    assert args['lmbda'] == 0.5
    assert args['teacher_deepspeed'] == 'zero2'
    assert args['offload_teacher_model'] is True
    assert 'teacher_fsdp' not in args and 'ref_fsdp' not in args and 'critic_fsdp' not in args

    reader_rl = RLConfig(rl_type='gkd')
    configs = [ModelConfig(model=ckpt), reader_rl, CheckpointConfig()]
    _restore_checkpoint_args(configs, default_load_args=True)
    assert reader_rl.teacher_model == ['teacher']
    assert reader_rl.teacher_backend == 'model'
    assert reader_rl.gkd_logits_topk is None
    assert reader_rl.lmbda == 0.5
    assert reader_rl.teacher_deepspeed == 'zero2'
    assert reader_rl.offload_teacher_model is True


def test_role_fsdp_fields_roundtrip_through_restore(tmp_path):
    ckpt = str(tmp_path)
    writer_rl = RLConfig(
        rl_type='gkd',
        teacher_model=['teacher'],
        teacher_backend='model',
        teacher_fsdp='fsdp2',
        ref_fsdp='fsdp2',
        critic_fsdp='none')
    write_ckpt_args_json(ckpt, None, ModelConfig(model=ckpt), TemplateConfig(), rl_config=writer_rl)
    with open(os.path.join(ckpt, 'args.json'), encoding='utf-8') as f:
        args = json.load(f)
    assert args['teacher_fsdp'] == 'fsdp2'
    assert args['ref_fsdp'] == 'fsdp2'
    assert args['critic_fsdp'] == 'none'

    reader_rl = RLConfig(rl_type='gkd')
    configs = [ModelConfig(model=ckpt), reader_rl, CheckpointConfig()]
    _restore_checkpoint_args(configs, default_load_args=True)
    assert reader_rl.teacher_fsdp == 'fsdp2'
    assert reader_rl.ref_fsdp == 'fsdp2'
    assert reader_rl.critic_fsdp == 'none'


def test_gkd_temperature_roundtrip_through_restore(tmp_path):
    ckpt = str(tmp_path)
    writer_rl = RLConfig(rl_type='gkd', teacher_model=['teacher'], teacher_backend='model')
    write_ckpt_args_json(
        ckpt,
        None,
        ModelConfig(model=ckpt),
        TemplateConfig(),
        rl_config=writer_rl,
        generation_config=GenerationConfig(temperature=0.7))
    with open(os.path.join(ckpt, 'args.json'), encoding='utf-8') as f:
        args = json.load(f)
    assert args['temperature'] == 0.7
    assert 'distill_temperature' not in args and 'sampling_temperature' not in args

    reader_generation = GenerationConfig()
    configs = [ModelConfig(model=ckpt), RLConfig(rl_type='gkd'), reader_generation, CheckpointConfig()]
    _restore_checkpoint_args(configs, default_load_args=True)
    assert reader_generation.temperature == 0.7

    explicit_generation = GenerationConfig(temperature=0.4)
    configs = [ModelConfig(model=ckpt), RLConfig(rl_type='gkd'), explicit_generation, CheckpointConfig()]
    _restore_checkpoint_args(configs, default_load_args=True)
    assert explicit_generation.temperature == 0.4


def test_dynamic_self_teacher_flags_roundtrip_through_restore(tmp_path):
    ckpt = str(tmp_path)
    writer_rl = RLConfig(
        rl_type='grpo', teacher_model=None, _teacher_dynamic_self=True, _teacher_use_disable_adapter=True)
    write_ckpt_args_json(ckpt, None, ModelConfig(model=ckpt), TemplateConfig(), rl_config=writer_rl)
    with open(os.path.join(ckpt, 'args.json'), encoding='utf-8') as f:
        args = json.load(f)
    assert args['_teacher_dynamic_self'] is True
    assert args['_teacher_use_disable_adapter'] is True

    reader_rl = RLConfig(rl_type='grpo')
    configs = [ModelConfig(model=ckpt), reader_rl, CheckpointConfig()]
    _restore_checkpoint_args(configs, default_load_args=True)
    assert reader_rl.teacher_model is None
    assert reader_rl._teacher_dynamic_self is True
    assert reader_rl._teacher_use_disable_adapter is True


def test_default_full_roundtrip_still_folds_to_none(tmp_path):
    # A default full run keeps no TunerConfig (writer gets None); the reader's default full config
    # must still fold to None after restore -- only knob-carrying configs survive.
    ckpt = str(tmp_path)
    write_ckpt_args_json(ckpt, None, ModelConfig(model=ckpt), TemplateConfig(), None)
    with open(os.path.join(ckpt, 'args.json'), encoding='utf-8') as f:
        args = json.load(f)
    assert args['tuner_type'] == 'full'
    reader_tuner = TunerConfig(tuner='full')
    configs = [ModelConfig(model=ckpt), reader_tuner, CheckpointConfig()]
    _restore_checkpoint_args(configs, default_load_args=True)
    assert select_tuner(reader_tuner) is None
