# Copyright (c) ModelScope Contributors. All rights reserved.
"""S09-1 / S10-1: which rl_types load a reference model, and the five TemplateConfig fields the CLI used to refuse.

Both go through the real parsers and ``process_and_validate_configs`` (``resolve_model=False``, no hub): the
configuration layer's observable is the parsed Config set, nothing downstream.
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
    # REAL keeps every generation group inside one fixed micro-batch (_check_real_groups): the
    # default per_device_train_batch_size=1 cannot hold the default num_generations=8 group, so
    # give the REAL rows a valid group geometry. The ref_model derivation under test is unchanged.
    geometry = ['--per_device_train_batch_size', '8'] if rl_type == 'real' else []
    configs = parse_rl_configs(['--model', 'm', '--load_args', 'false', '--dataset', 'd', *orm, *geometry, *extra])
    process_and_validate_configs(configs, resolve_model=False, create_output_dir=False)
    return configs['rl_config']


# --- S09-1: one declaration for "needs a reference" (process defaults it, validate refuses an unused one) ---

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
    """S09-1: ``RL_TYPES_USING_REF_MODEL`` / ``RL_TYPES_DROPPING_REF_AT_BETA_ZERO`` are the single declaration
    process (defaulting) and validate (refusing) read.

    Kills: ``real`` + full + explicit ``--ref_model`` refused although the recipe loads it (validate kept its own
    set without ``real``); a reference defaulted for an algorithm that never loads one.
    Reverse: drop ``real`` from ``RL_TYPES_USING_REF_MODEL`` -> the explicit-reference row raises "not used by
    rl_type"; add ``cpo`` -> the ``cpo full`` row gets ``ref_model == 'm'``.
    """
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
    """S09-1 (refusal half): a ``--ref_model`` the algorithm would ignore is an error, and the message names the
    algorithms that DO load one instead of a hand-written "CPO/ORPO" list.

    Kills: the refusal keyed on a validator-local set; the message going stale against the declaration.
    Reverse: delete the ``if not uses_ref: raise`` -> every row passes validation.
    """
    with pytest.raises(ValueError, match=match):
        _rl(*argv)


def test_unused_reference_message_lists_the_declaration():
    """S09-1: the guidance text is derived from ``RL_TYPES_USING_REF_MODEL``, so it cannot drift from it."""
    from swift.dev.config.rl_config import RL_TYPES_USING_REF_MODEL

    with pytest.raises(ValueError) as excinfo:
        _rl('--rlhf_type', 'cpo', '--tuner', 'lora', '--ref_model', 'm')
    for rl_type in sorted(RL_TYPES_USING_REF_MODEL):
        assert f"'{rl_type}'" in str(excinfo.value)


# --- S10-1: live TemplateConfig fields must not sit on the "removed option" list ---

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
    """S10-1: ``REMOVED_OPTION_FIELDS`` listed five fields TemplateConfig still carries, so ``swift sft/rl/infer
    --norm_bbox ...`` was refused as a removed option.

    Kills: a live field re-listed as removed (parse raises "unsupported"); the flag accepted but dropped
    (field keeps its default instead of the given value).
    Reverse: add ``template_backend`` back to ``REMOVED_OPTION_FIELDS`` -> its row raises.
    """
    assert field in TemplateConfig.__dataclass_fields__
    argv = ['--model', 'm', '--load_args', 'false', flag, value]
    if parser is not parse_infer_configs:
        argv += ['--dataset', 'd']
    got = getattr(parser(argv)['template_config'], field)
    assert got in expected if isinstance(expected, tuple) else got == expected


def test_removed_option_list_names_no_live_config_field():
    """S10-1 (exhaustive half): a removed-option entry must not name a live field of a Config the
    SAME command builds. ``REMOVED_OPTION_FIELDS`` rides every command, so it must name no live
    field of any atomic Config; ``TRAIN_REMOVED_OPTION_FIELDS`` rides only the training commands
    (pt/sft/rl/megatron_*), which never build Convert/Deploy/Eval/Infer -- ``merge_lora`` is live
    on ConvertConfig/DeployConfig and stays accepted there (legacy_coverage.py's rationale), so a
    global intersection over all 16 Configs is over-broad. The five rows above are the known
    regressions; this catches the next one wherever it lands, scoped per command.

    Kills: a removed entry whose replacement is a real field of a Config its command builds; the
    train-only list leaking onto a non-training command (or vice versa). Reverse: append
    ``'template_backend'`` to ``REMOVED_OPTION_FIELDS`` -> red; append ``'merge_lora'`` to
    ``REMOVED_OPTION_FIELDS`` -> red (it is live on Deploy/Convert).
    """
    from swift.dev.cli.legacy_coverage import CLI_LEGACY_ONLY, REMOVED_OPTION_FIELDS, TRAIN_REMOVED_OPTION_FIELDS
    from swift.dev.config import (
        CheckpointConfig,
        ConvertConfig,
        DatasetConfig,
        DeployConfig,
        DistributedConfig,
        EvalConfig,
        GenerationConfig,
        InferConfig,
        ModelConfig,
        QuantizeConfig,
        RewardConfig,
        RolloutConfig,
        RuntimeConfig,
        TemplateConfig,
        TrainConfig,
        TunerConfig,
    )
    all_classes = (CheckpointConfig, ConvertConfig, DatasetConfig, DeployConfig, DistributedConfig,
                   EvalConfig, GenerationConfig, InferConfig, ModelConfig, QuantizeConfig, RewardConfig,
                   RolloutConfig, RuntimeConfig, TemplateConfig, TrainConfig, TunerConfig)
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


# --- H01b/P2: the remote auxiliary-layout gate must be reachable from the REAL CLI path ---

def test_remote_aux_parallel_spec_gate_is_reachable_from_the_cli():
    """The orm/prm half of the remote auxiliary-layout refusal was unreachable: validate_configs
    never forwarded reward_config to _check_remote_mode, so the real CLI ACCEPTED --mode remote
    --orm_parallel_spec / --prm_parallel_spec while the direct-gate UT
    (test_parallel_layout_guards.py) passed by calling the gate itself. This rides the real
    parsers + process_and_validate_configs; the ref/teacher half and the accepted negative
    controls (plain remote RL, a frozen PRM without a spec) ride the same call site.

    Kills: the reward_config forwarding dropped from the call site again (the two reward rows
    stop raising). Reverse: remove ``reward_config=reward_config`` from validate_configs'
    _check_remote_mode call -> the orm/prm rows go red while the direct-gate UT stays green.
    """
    base = ['--model', 'm', '--load_args', 'false', '--dataset', 'd', '--rlhf_type', 'grpo',
            '--orm', 'accuracy', '--mode', 'remote', '--server_base_url', 'http://127.0.0.1:8000']
    for extra, knob in ((['--orm_parallel_spec', 'dp2'], 'orm_parallel_spec'),
                        (['--prm', 'prm-model', '--prm_parallel_spec', 'dp2'], 'prm_parallel_spec'),
                        (['--reference_parallel_spec', 'dp2'], 'reference_parallel_spec')):
        with pytest.raises(ValueError, match=knob):
            configs = parse_rl_configs(base + extra)
            process_and_validate_configs(configs, resolve_model=False, create_output_dir=False)
    # negative controls: no auxiliary layout spelled -> remote RL stays accepted.
    for extra in ([], ['--prm', 'prm-model']):
        configs = parse_rl_configs(base + extra)
        process_and_validate_configs(configs, resolve_model=False, create_output_dir=False)
