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
    orm = ['--orm', 'accuracy'] if extra[extra.index('--rlhf_type') + 1] in POLICY_RL_TYPES else []
    configs = parse_rl_configs(['--model', 'm', '--load_args', 'false', '--dataset', 'd', *orm, *extra])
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
    """S10-1 (exhaustive half): no field of any atomic Config may appear on the removed-option list. The five
    rows above are the known regressions; this catches the next one wherever it lands.

    Kills: a removed entry whose replacement is a real field. Reverse: append ``'template_backend'`` to
    ``REMOVED_OPTION_FIELDS`` -> red.
    """
    from swift.dev.cli.legacy_coverage import REMOVED_OPTION_FIELDS, TRAIN_REMOVED_OPTION_FIELDS

    from swift.dev.config import (CheckpointConfig, ConvertConfig, DatasetConfig, DeployConfig, DistributedConfig,
                                  EvalConfig, GenerationConfig, InferConfig, ModelConfig, QuantizeConfig,
                                  RewardConfig, RolloutConfig, RuntimeConfig, TemplateConfig, TrainConfig,
                                  TunerConfig)
    live = {f.name for cls in (CheckpointConfig, ConvertConfig, DatasetConfig, DeployConfig, DistributedConfig,
                               EvalConfig, GenerationConfig, InferConfig, ModelConfig, QuantizeConfig, RewardConfig,
                               RolloutConfig, RuntimeConfig, TemplateConfig, TrainConfig, TunerConfig)
            for f in dataclasses.fields(cls)}
    assert not live.intersection(REMOVED_OPTION_FIELDS + TRAIN_REMOVED_OPTION_FIELDS)
