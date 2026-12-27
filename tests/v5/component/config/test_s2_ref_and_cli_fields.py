# Copyright (c) ModelScope Contributors. All rights reserved.
"""Which rl_types load a reference model, and that live TemplateConfig fields parse on every
command. Both go through the real parsers and ``process_and_validate_configs``
(``resolve_model=False``, no hub).
"""
import dataclasses
import pytest

from swift.dev.cli.infer import parse_infer_configs
from swift.dev.cli.rl import parse_rl_configs
from swift.dev.cli.sft import parse_sft_configs
from swift.dev.config import POLICY_RL_TYPES, TemplateConfig, process_and_validate_configs


def _rl(*extra):
    # the policy algorithms need a reward source to validate
    rl_type = extra[extra.index('--rlhf_type') + 1]
    orm = ['--orm', 'accuracy'] if rl_type in POLICY_RL_TYPES else []
    # REAL keeps every generation group inside one fixed micro-batch (_check_real_groups), so
    # give the REAL rows a batch size that holds the default num_generations=8 group.
    geometry = ['--per_device_train_batch_size', '8'] if rl_type == 'real' else []
    configs = parse_rl_configs(['--model', 'm', '--load_args', 'false', '--dataset', 'd', *orm, *geometry, *extra])
    process_and_validate_configs(configs, resolve_model=False, create_output_dir=False)
    return configs['rl_config']


# --- one declaration for "needs a reference" (process defaults it, validate refuses an unused one) ---


@pytest.mark.parametrize(
    ('argv', 'ref_model'),
    [
        (['--rlhf_type', 'dpo', '--tuner', 'full'], 'm'),
        (['--rlhf_type', 'kto', '--tuner', 'full'], 'm'),
        (['--rlhf_type', 'ppo', '--tuner', 'full'], 'm'),
        (['--rlhf_type', 'grpo', '--tuner', 'full'], 'm'),
        (['--rlhf_type', 'real', '--tuner', 'full'], 'm'),
        # an explicit reference is honoured by every algorithm that loads one, ``real`` included
        (['--rlhf_type', 'real', '--tuner', 'full', '--ref_model', 'other'], 'other'),
        # reference-free preference algorithms, LoRA (adapter-disabled base), and beta=0 (no KL term)
        (['--rlhf_type', 'cpo', '--tuner', 'full'], None),
        (['--rlhf_type', 'orpo', '--tuner', 'full'], None),
        (['--rlhf_type', 'simpo', '--tuner', 'full'], None),
        (['--rlhf_type', 'rm', '--tuner', 'full'], None),
        (['--rlhf_type', 'dpo', '--tuner', 'lora'], None),
        (['--rlhf_type', 'cpo', '--tuner', 'lora'], None),
        (['--rlhf_type', 'grpo', '--tuner', 'lora'], None),
        (['--rlhf_type', 'grpo', '--tuner', 'full', '--beta', '0'], None),
        (['--rlhf_type', 'real', '--tuner', 'full', '--beta', '0'], None),
    ],
)
def test_reference_model_is_derived_per_algorithm(argv, ref_model):
    """``RL_TYPES_USING_REF_MODEL`` / ``RL_TYPES_DROPPING_REF_AT_BETA_ZERO`` are the single
    declaration process (defaulting) and validate (refusing) both read."""
    assert _rl(*argv).ref_model == ref_model


@pytest.mark.parametrize(
    ('argv', 'match'),
    [
        (['--rlhf_type', 'cpo', '--tuner', 'lora', '--ref_model', 'm'], 'not used by rl_type'),
        (['--rlhf_type', 'orpo', '--tuner', 'full', '--ref_model', 'm'], 'not used by rl_type'),
        (['--rlhf_type', 'dpo', '--tuner', 'lora', '--ref_model', 'm'], 'not used by rl_type'),
        (['--rlhf_type', 'cpo', '--tuner', 'lora', '--ref_adapters', 'a'], 'requires a reference model'),
    ],
)
def test_unused_reference_model_is_refused(argv, match):
    """A ``--ref_model`` the algorithm would ignore is an error, and the message names the
    algorithms that DO load one from the declaration, not a hand-written list."""
    with pytest.raises(ValueError, match=match):
        _rl(*argv)


def test_unused_reference_message_lists_the_declaration():
    """The guidance text is derived from ``RL_TYPES_USING_REF_MODEL``, so it cannot drift from it."""
    from swift.dev.config.rl_config import RL_TYPES_USING_REF_MODEL

    with pytest.raises(ValueError) as excinfo:
        _rl('--rlhf_type', 'cpo', '--tuner', 'lora', '--ref_model', 'm')
    for rl_type in sorted(RL_TYPES_USING_REF_MODEL):
        assert f"'{rl_type}'" in str(excinfo.value)


# --- live TemplateConfig fields must not sit on the "removed option" list ---


@pytest.mark.parametrize(
    ('flag', 'value', 'field', 'expected'),
    [
        ('--is_binary_loss_scale', 'true', 'is_binary_loss_scale', True),
        ('--template_backend', 'jinja', 'template_backend', 'jinja'),
        ('--preserve_thinking', 'false', 'preserve_thinking', False),
        ('--disable_ignore_empty_think', 'true', 'disable_ignore_empty_think', True),
        # the parser may spell the "off" value as the string or as None; either way the flag is accepted
        ('--norm_bbox', 'none', 'norm_bbox', ('none', None)),
    ],
)
@pytest.mark.parametrize('parser', [parse_sft_configs, parse_rl_configs, parse_infer_configs])
def test_live_template_fields_parse_on_every_command(parser, flag, value, field, expected):
    """Live TemplateConfig fields must parse on sft/rl/infer and land with the given value --
    never refused as removed options nor silently dropped."""
    assert field in TemplateConfig.__dataclass_fields__
    argv = ['--model', 'm', '--load_args', 'false', flag, value]
    if parser is not parse_infer_configs:
        argv += ['--dataset', 'd']
    got = getattr(parser(argv)['template_config'], field)
    assert got in expected if isinstance(expected, tuple) else got == expected


def test_role_fsdp_cli_flags_parse():
    from swift.dev.cli.rl import parse_rl_configs

    configs = parse_rl_configs([
        '--model', 'm', '--load_args', 'false', '--dataset', 'd', '--rlhf_type', 'grpo', '--ref_fsdp', 'fsdp2',
        '--teacher_fsdp', 'none', '--critic_fsdp', 'off'
    ])
    rl = configs['rl_config']
    assert (rl.ref_fsdp, rl.teacher_fsdp, rl.critic_fsdp) == ('fsdp2', 'none', 'off')


def test_removed_option_list_names_no_live_config_field():
    """A removed-option entry must not name a live field of a Config the SAME command builds:
    ``REMOVED_OPTION_FIELDS`` rides every command (no live field of any atomic Config), while
    ``TRAIN_REMOVED_OPTION_FIELDS`` rides only training commands, which never build
    Convert/Deploy/Eval/Infer -- ``merge_lora`` is live on Convert/Deploy and stays accepted there.
    """
    from swift.dev.cli.legacy_coverage import CLI_LEGACY_ONLY, REMOVED_OPTION_FIELDS, TRAIN_REMOVED_OPTION_FIELDS
    from swift.dev.config import (CheckpointConfig, ConvertConfig, DatasetConfig, DeployConfig, DistributedConfig,
                                  EvalConfig, GenerationConfig, InferConfig, ModelConfig, QuantizeConfig, RewardConfig,
                                  RolloutConfig, RuntimeConfig, TemplateConfig, TrainConfig, TunerConfig)
    all_classes = (CheckpointConfig, ConvertConfig, DatasetConfig, DeployConfig, DistributedConfig, EvalConfig,
                   GenerationConfig, InferConfig, ModelConfig, QuantizeConfig, RewardConfig, RolloutConfig,
                   RuntimeConfig, TemplateConfig, TrainConfig, TunerConfig)
    live = {f.name for cls in all_classes for f in dataclasses.fields(cls)}
    # applied to EVERY command: no live field anywhere may be listed as removed.
    assert not live.intersection(REMOVED_OPTION_FIELDS)
    # applied only to TRAINING commands: scope to the Configs those commands build (the training
    # parsers -- parse_sft_configs/parse_rl_configs, also behind pt/megatron_* -- never construct
    # Convert/Deploy/Eval/Infer).
    non_training = (ConvertConfig, DeployConfig, EvalConfig, InferConfig)
    train_live = {f.name for cls in all_classes if cls not in non_training for f in dataclasses.fields(cls)}
    assert not train_live.intersection(TRAIN_REMOVED_OPTION_FIELDS)
    # the scoping itself is the contract: TRAIN_REMOVED_OPTION_FIELDS appears in the removed_option
    # list of exactly the training commands, nowhere else.
    training_commands = {'pt', 'sft', 'rl', 'megatron_pt', 'megatron_sft', 'megatron_rl'}
    for command, groups in CLI_LEGACY_ONLY.items():
        listed = set(groups.get('removed_option', ())).intersection(TRAIN_REMOVED_OPTION_FIELDS)
        if command in training_commands:
            assert listed == set(TRAIN_REMOVED_OPTION_FIELDS), command
        else:
            assert not listed, command
    # positive split: merge_lora IS live on Deploy/Convert and accepted there, and IS refused on a
    # training command with the migration note -- the narrowing above cannot hide a real regression.
    assert 'merge_lora' in TRAIN_REMOVED_OPTION_FIELDS
    assert 'merge_lora' in {f.name for f in dataclasses.fields(DeployConfig)}
    assert 'merge_lora' in {f.name for f in dataclasses.fields(ConvertConfig)}
    from swift.dev.cli.deploy import parse_deploy_configs
    deploy = parse_deploy_configs(['--model', 'm', '--load_args', 'false', '--merge_lora', 'true'])
    assert deploy['deploy_config'].merge_lora is True
    with pytest.raises(ValueError, match='merge_lora'):
        parse_sft_configs(['--model', 'm', '--load_args', 'false', '--dataset', 'd', '--merge_lora', 'true'])


# --- the remote auxiliary-layout gate must be reachable from the REAL CLI path ---


def test_remote_aux_parallel_spec_gate_is_reachable_from_the_cli():
    """validate_configs must forward reward_config to _check_remote_mode so the real CLI refuses
    --orm_parallel_spec / --prm_parallel_spec under --mode remote; the ref/teacher half and the
    accepted negative controls ride the same call site.
    """
    base = [
        '--model', 'm', '--load_args', 'false', '--dataset', 'd', '--rlhf_type', 'grpo', '--orm', 'accuracy', '--mode',
        'remote', '--server_base_url', 'http://127.0.0.1:8000'
    ]
    for extra, knob in ((['--orm_parallel_spec',
                          'dp2'], 'orm_parallel_spec'), (['--prm', 'prm-model', '--prm_parallel_spec',
                                                          'dp2'], 'prm_parallel_spec'), (['--ref_parallel_spec',
                                                                                          'dp2'], 'ref_parallel_spec')):
        with pytest.raises(ValueError, match=knob):
            configs = parse_rl_configs(base + extra)
            process_and_validate_configs(configs, resolve_model=False, create_output_dir=False)
    # negative controls: no auxiliary layout spelled -> remote RL stays accepted.
    for extra in ([], ['--prm', 'prm-model']):
        configs = parse_rl_configs(base + extra)
        process_and_validate_configs(configs, resolve_model=False, create_output_dir=False)
