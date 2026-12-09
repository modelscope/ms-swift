# Copyright (c) ModelScope Contributors. All rights reserved.
"""Mechanical legacy-field coverage for every non-SFT v5 CLI: each entry pairs a legacy v4
``*Arguments`` class with the exact Config classes the matching ``parse_*_configs`` builds, so
``build_legacy_contract`` sees the same owners the real parser does.
"""
import dataclasses
import pytest

from swift.arguments import (DeployArguments, EvalArguments, ExportArguments, InferArguments, PretrainArguments,
                             RLHFArguments, SftArguments)
from swift.dev.cli.deploy import parse_deploy_configs
from swift.dev.cli.eval import parse_eval_configs
from swift.dev.cli.export import parse_export_configs
from swift.dev.cli.infer import InferCliConfig, parse_infer_configs
from swift.dev.cli.legacy_coverage import (LEGACY_ALIASES, build_legacy_contract, classified_fields,
                                           unsupported_contracts)
from swift.dev.cli.merge import MergeCliConfig, parse_merge_configs
from swift.dev.cli.rl import RlCliCompatConfig, parse_rl_configs
from swift.dev.config import (CheckpointConfig, ConvertConfig, DatasetConfig, DeployConfig, DistributedConfig,
                              EvalConfig, GenerationConfig, InferConfig, LoggingConfig, MegatronConfig, ModelConfig,
                              MoEConfig, PluginConfig, QuantizeConfig, RewardConfig, RLConfig, RolloutConfig,
                              RuntimeConfig, TemplateConfig, TrainConfig, TunerConfig)

# The Transformers training surface shared by pt/sft; rlhf extends it with the generation/rollout knobs.
_TRAIN = [
    ModelConfig, PluginConfig, TemplateConfig, DatasetConfig, TrainConfig, DistributedConfig, CheckpointConfig,
    LoggingConfig, TunerConfig, QuantizeConfig, MegatronConfig, MoEConfig
]
CLI_SURFACES = {
    'pt': (PretrainArguments, _TRAIN),
    'sft': (SftArguments, _TRAIN),
    'rl': (RLHFArguments, _TRAIN + [GenerationConfig, RolloutConfig, RLConfig, RewardConfig, RlCliCompatConfig]),
    'infer': (InferArguments, [
        ModelConfig, PluginConfig, TemplateConfig, DatasetConfig, DistributedConfig, CheckpointConfig, TunerConfig,
        GenerationConfig, RolloutConfig, InferConfig, RLConfig, QuantizeConfig, InferCliConfig, RuntimeConfig
    ]),
    'deploy': (DeployArguments, [
        ModelConfig, PluginConfig, TemplateConfig, DatasetConfig, DistributedConfig, CheckpointConfig, TunerConfig,
        GenerationConfig, RolloutConfig, InferConfig, DeployConfig, QuantizeConfig, RuntimeConfig
    ]),
    'eval': (EvalArguments, [
        ModelConfig, PluginConfig, TemplateConfig, DatasetConfig, CheckpointConfig, TunerConfig, RolloutConfig,
        InferConfig, EvalConfig, QuantizeConfig, RuntimeConfig
    ]),
    'export': (ExportArguments, [
        ModelConfig, PluginConfig, TemplateConfig, DatasetConfig, DistributedConfig, CheckpointConfig, QuantizeConfig,
        ConvertConfig, TunerConfig, RuntimeConfig, MegatronConfig, MoEConfig
    ]),
    # legacy `swift merge-lora` parsed ExportArguments too, so merge's legacy surface is the same class;
    # merge keeps only the LoRA-folding subset and rejects the quant/convert/generation operations.
    'merge': (ExportArguments, [
        ModelConfig, PluginConfig, TemplateConfig, DatasetConfig, CheckpointConfig, TunerConfig, MergeCliConfig,
        RuntimeConfig
    ]),
}

# transformers v5 renamed gradient_checkpointing to activation_checkpointing; v4 inherited both names
# from HF TrainingArguments and never exposed the new one in its CLI docs, so these fields are outside
# the v4 CLI contract rather than legacy options v5 has to classify and reject with a reason.
HF_RENAMED_FIELDS = {'activation_checkpointing', 'activation_checkpointing_kwargs'}


@pytest.mark.parametrize('command', CLI_SURFACES)
def test_legacy_only_fields_are_exhaustively_classified(command):
    legacy_class, config_classes = CLI_SURFACES[command]
    legacy_fields = {field.name for field in dataclasses.fields(legacy_class)} - HF_RENAMED_FIELDS
    config_fields = {field.name for cls in config_classes for field in dataclasses.fields(cls)}
    # A legacy field is accounted for if a parsed Config owns it, LEGACY_ALIASES remaps it before parse,
    # or CLI_LEGACY_ONLY explicitly rejects it -- the same three categories build_legacy_contract uses.
    classified = classified_fields(command).intersection(legacy_fields)
    assert legacy_fields - config_fields - set(LEGACY_ALIASES) <= classified


@pytest.mark.parametrize('command', CLI_SURFACES)
def test_legacy_contract_partitions_every_field_once(command):
    legacy_class, config_classes = CLI_SURFACES[command]
    legacy_fields = {field.name for field in dataclasses.fields(legacy_class)} - HF_RENAMED_FIELDS
    contract, unaccounted = build_legacy_contract(command, legacy_fields, config_classes)
    assert not unaccounted
    assert set(contract) == legacy_fields
    assert all(item.kind in {'direct', 'alias', 'unsupported'} for item in contract.values())


@pytest.mark.parametrize('command', CLI_SURFACES)
def test_unsupported_contracts_explain_reason_and_alternative(command):
    for item in unsupported_contracts(command).values():
        assert item.reason
        assert item.replacement


@pytest.mark.parametrize(
    ('parser', 'argv', 'error'),
    [
        (parse_infer_configs, ['--model', 'm', '--load_args', 'false', '--lmdeploy_tp', '2'], ValueError),
        (parse_deploy_configs, ['--model', 'm', '--load_args', 'false', '--use_ray', 'true'], ValueError),
        (parse_eval_configs, ['--model', 'm', '--load_args', 'false', '--use_swift_lora', 'true'], ValueError),
        (parse_export_configs, ['--model', 'm', '--load_args', 'false', '--use_swift_lora', 'true'], ValueError),
        (parse_merge_configs, ['--model', 'm', '--load_args', 'false', '--quant_method', 'bnb'], ValueError),
        (parse_merge_configs, ['--model', 'm', '--load_args', 'false', '--exist_ok', 'true'], ValueError),
    ],
)
def test_classified_legacy_fields_fail_with_explicit_reason(parser, argv, error):
    with pytest.raises(error):
        parser(argv)


def test_rlhf_response_length_alias_and_removed_seq_kd():
    configs = parse_rl_configs(['--model', 'm', '--load_args', 'false', '--dataset', 'd', '--response_length', '128'])
    assert configs['rl_config'].max_completion_length == 128
    # seq_kd is a removed option, refused by reject_legacy_only_flags before parsing starts.
    with pytest.raises(ValueError, match='unsupported'):
        parse_rl_configs(['--model', 'm', '--load_args', 'false', '--dataset', 'd', '--seq_kd', 'true'])


def test_runtime_seed_lands_on_runtime_config():
    # --load_args false keeps the parse off the checkpoint-args restore path, which would otherwise try
    # to fetch the fake model id 'm' from the hub.
    infer = parse_infer_configs(['--model', 'm', '--load_args', 'false', '--seed', '7', '--load_args', 'false'])
    assert infer['runtime_config'].seed == 7
