# Copyright (c) ModelScope Contributors. All rights reserved.
"""Fast tests for dev CLI self-parsing (argv -> atomic Configs)."""
from __future__ import annotations

import dataclasses
import inspect
import pytest

from swift.cli.main import ROUTE_MAPPING, cli_main, resolve_route
from swift.dev.cli.export import parse_export_configs
from swift.dev.cli.sft import parse_sft_configs
from swift.dev.config import (CheckpointConfig, DatasetConfig, DistributedConfig, LoggingConfig, ModelConfig,
                              QuantizeConfig, RLConfig, TemplateConfig, TrainConfig, TunerConfig, bootstrap_run,
                              process_configs)
from swift.dev.recipe.utils import _resolve_step_interval


def test_defaults_come_from_configs():
    configs = parse_sft_configs(['--model', 'm', '--load_args', 'false', '--dataset', 'd', '--tuner_type', 'lora'])
    template, train, checkpoint = configs['template_config'], configs['train_config'], configs['checkpoint_config']
    logging, tuner, quantize = configs['logging_config'], configs['tuner_config'], configs['quantize_config']
    assert template.padding_side == TemplateConfig().padding_side == 'right'
    assert train.warmup_ratio == TrainConfig().warmup_ratio == 0.0
    assert train.optim == TrainConfig().optim == 'adamw_torch_fused'
    assert checkpoint.output_dir == CheckpointConfig().output_dir == 'output'
    assert logging.logging_steps == LoggingConfig().logging_steps == 5
    assert tuner.lora_rank == TunerConfig().lora_rank
    assert quantize == QuantizeConfig()


def test_explicit_values_land_in_owning_configs():
    configs = parse_sft_configs([
        '--model',
        'm',
        '--load_args',
        'false',
        '--dataset',
        'd1',
        'd2',
        '--val_dataset',
        'v',
        '--torch_dtype',
        'bfloat16',
        '--padding_side',
        'left',
        '--max_length',
        '256',
        '--learning_rate',
        '0.0001',
        '--save_steps',
        '500',
        '--eval_steps',
        '100',
        '--logging_steps',
        '2',
        '--cp_comm_type',
        'p2p',
        '--tuner_type',
        'lora',
        '--lora_rank',
        '16',
        '--lora_alpha',
        '64',
        '--target_modules',
        'q_proj',
    ])
    model, template, dataset = configs['model_config'], configs['template_config'], configs['dataset_config']
    train, dist, checkpoint = configs['train_config'], configs['distributed_config'], configs['checkpoint_config']
    logging, tuner, quantize = configs['logging_config'], configs['tuner_config'], configs['quantize_config']
    assert isinstance(model, ModelConfig)
    assert isinstance(template, TemplateConfig)
    assert isinstance(dataset, DatasetConfig)
    assert isinstance(train, TrainConfig)
    assert isinstance(dist, DistributedConfig)
    assert isinstance(checkpoint, CheckpointConfig)
    assert isinstance(tuner, TunerConfig)
    assert model.torch_dtype == 'bfloat16'
    assert template.padding_side == 'left' and template.max_length == 256
    assert dataset.dataset == ['d1', 'd2'] and dataset.val_dataset == ['v']
    assert train.learning_rate == 1e-4 and train.eval_steps == 100.0
    assert checkpoint.save_steps == 500.0
    assert logging.logging_steps == 2
    assert dist.cp_comm_type == 'p2p'
    assert tuner.lora_rank == 16 and tuner.lora_alpha == 64
    assert quantize.quant_method is None


def test_mapping_annotations_parse_stably_after_other_typing_imports():
    import swift.rollout.gym_env  # noqa: F401 -- reproduces typing Union cache reordering

    configs = parse_sft_configs([
        '--model',
        'm',
        '--load_args',
        'false',
        '--dataset',
        'd',
        '--model_kwargs',
        '{"x": 1}',
        '--liger_kernel_config',
        '{"fused_linear_cross_entropy": true}',
        '--fsdp_config',
        '{"limit_all_gathers": true}',
    ])
    model, train, dist = configs['model_config'], configs['train_config'], configs['distributed_config']
    process_configs(model, TemplateConfig(), DatasetConfig(), train, dist)
    assert model.model_kwargs == {'x': 1}
    assert train.liger_kernel_config == {'fused_linear_cross_entropy': True}
    assert dist.fsdp_config == {'limit_all_gathers': True}


def test_mapping_fields_share_yaml_and_duplicate_checks(tmp_path):
    from swift.dev.cli.parser import parse_configs

    path = tmp_path / 'options.yaml'
    path.write_text('lr: 0.125')
    (model, ), _ = parse_configs([ModelConfig], ['--model_kwargs', str(path), '--rope_scaling', 'linear'])
    assert model.model_kwargs == {'lr': 0.125}
    assert model.rope_scaling == 'linear'
    path.write_text('nested: {lr: 1, lr: 2}')
    for arg in (str(path), '{"nested": {"lr": 1, "lr": 2}}'):
        with pytest.raises(TypeError, match='--model_kwargs.*Duplicate.*lr'):
            parse_configs([ModelConfig], ['--model_kwargs', arg])


def test_mapping_or_names_uses_field_type():
    from swift.dev.cli.parser import parse_configs

    @dataclasses.dataclass
    class Options:
        plugins: list[str] | dict[str, bool] = None

    for args, expected in [(['a', 'b'], ['a', 'b']), (['a'], ['a']), (['{"a":true}'], {'a': True})]:
        (config, ), remaining = parse_configs([Options], ['--plugins', *args])
        assert config.plugins == expected and not remaining


def test_legacy_precision_aliases_map_to_torch_dtype():
    model = parse_sft_configs(['--model', 'm', '--load_args', 'false', '--dataset', 'd', '--bf16',
                               'true'])['model_config']
    assert model.torch_dtype == 'bfloat16'
    with pytest.raises(ValueError, match='Conflicting values for --torch_dtype'):
        parse_sft_configs(
            ['--model', 'm', '--load_args', 'false', '--dataset', 'd', '--bf16', 'true', '--fp16', 'true'])


def test_full_training_yields_no_tuner_config():
    configs = parse_sft_configs(['--model', 'm', '--load_args', 'false', '--dataset', 'd', '--tuner_type', 'full'])
    assert configs['tuner_config'] is None
    assert configs['quantize_config'].quant_method is None


def test_fractional_intervals_survive_parse_for_step_planning():
    configs = parse_sft_configs(
        ['--model', 'm', '--load_args', 'false', '--dataset', 'd', '--save_steps', '0.25', '--eval_steps', '0.1'])
    assert configs['checkpoint_config'].save_steps == 0.25
    assert configs['train_config'].eval_steps == 0.1


def test_unknown_and_unwired_flags_fail_loudly():
    with pytest.raises(ValueError, match='Unrecognized'):
        parse_sft_configs(['--model', 'm', '--load_args', 'false', '--dataset', 'd', '--definitely_unknown', 'x'])
    # ``--optimizer`` is the Megatron-side optimizer (Literal adam/sgd/muon/dist_muon) while ``--optim``
    # names the transformers one; an out-of-Literal value dies at argparse rather than folding silently.
    with pytest.raises(SystemExit):
        parse_sft_configs(['--model', 'm', '--load_args', 'false', '--dataset', 'd', '--optimizer', 'not_an_optimizer'])
    configs = parse_sft_configs(['--model', 'm', '--load_args', 'false', '--dataset', 'd', '--optimizer', 'muon'])
    assert configs['train_config'].optimizer == 'muon'
    assert configs['train_config'].optim == 'adamw_torch_fused'  # the transformers knob is untouched
    # ``--tuner`` is a Literal (full/lora/trainable_tokens): an unsupported tuner dies at argparse.
    with pytest.raises(SystemExit):
        parse_sft_configs(['--model', 'm', '--load_args', 'false', '--dataset', 'd', '--tuner_type', 'vera'])


def test_megatron_aliases_work_on_transformers_backend():
    train = parse_sft_configs(['--model', 'm', '--load_args', 'false', '--dataset', 'd', '--lr',
                               '0.001'])['train_config']
    assert train.learning_rate == 0.001


@pytest.mark.parametrize('argv', [
    ['--lr', '0.001', '--learning_rate=0.001'],
    ['--lr=1', '--learning-rate', '1.0'],
])
def test_aliases_accept_space_equals_hyphens_and_equal_double_writes(argv):
    train = parse_sft_configs(['--model=m', '--dataset', 'd', *argv])['train_config']
    assert train.learning_rate == pytest.approx(float(argv[1] if argv[0] == '--lr' else argv[0].split('=', 1)[1]))
    assert 'learning_rate' in train._explicit_fields


def test_aliases_reject_conflicting_double_writes():
    with pytest.raises(ValueError, match='Conflicting values for --learning_rate'):
        parse_sft_configs(
            ['--model', 'm', '--load_args', 'false', '--dataset', 'd', '--lr=0.001', '--learning-rate', '0.002'])
    with pytest.raises(ValueError, match='Conflicting values for --torch_dtype'):
        parse_sft_configs(
            ['--model', 'm', '--load_args', 'false', '--dataset', 'd', '--bf16=1', '--torch-dtype', 'float16'])


def test_false_precision_alias_does_not_override_canonical_dtype():
    model = parse_sft_configs(
        ['--model', 'm', '--load_args', 'false', '--dataset', 'd', '--bf16=0', '--torch_dtype',
         'float16'])['model_config']
    assert model.torch_dtype == 'float16'


def test_unconsumed_existing_configs_fail_loudly():
    logging = parse_sft_configs(['--model', 'm', '--load_args', 'false', '--dataset', 'd', '--report_to',
                                 'wandb'])['logging_config']
    assert logging.report_to == ['wandb']
    quantize = parse_sft_configs([
        '--model', 'm', '--load_args', 'false', '--dataset', 'd', '--tuner_type', 'lora', '--quant_method', 'bnb',
        '--quant_bits', '4'
    ])['quantize_config']
    assert quantize.quant_method == 'bnb' and quantize.quant_bits == 4
    with pytest.raises(ValueError, match='unsupported by `sft`'):
        parse_sft_configs(['--model', 'm', '--load_args', 'false', '--dataset', 'd', '--top_p', '0.9'])


def test_sft_config_field_names_do_not_collide():
    from swift.dev.cli.parser import SHARED_GLOBAL_FIELD_OWNERS

    classes = [
        ModelConfig, TemplateConfig, DatasetConfig, TrainConfig, DistributedConfig, CheckpointConfig, LoggingConfig,
        TunerConfig, QuantizeConfig
    ]
    owners = {}
    for cls in classes:
        for field in dataclasses.fields(cls):
            # A shared global flag is deliberately declared by several Configs: the parser pins it to
            # one owner (SHARED_GLOBAL_FIELD_OWNERS) and propagates an explicit CLI value to every
            # declarer, so the name reuse is routed, not ambiguous. Only unregistered collisions fail.
            if field.name in SHARED_GLOBAL_FIELD_OWNERS:
                continue
            assert field.name not in owners, f'{field.name} belongs to both {owners[field.name]} and {cls.__name__}'
            owners[field.name] = cls.__name__


def test_fractional_intervals_resolve_after_total_steps_are_known():
    assert _resolve_step_interval(0.25, 10, 'save_steps') == 3
    assert _resolve_step_interval(500.0, 1000, 'save_steps') == 500
    assert _resolve_step_interval(None, 10, 'eval_steps') is None
    with pytest.raises(ValueError, match='integer step interval'):
        _resolve_step_interval(1.5, 10, 'save_steps')


def test_multi_turn_bounds_are_validated():
    """max_turns lives on RolloutConfig now: the shared bounds check rejects 0 turns and a
    non-positive trajectory cap, and passes a sane combination."""
    from swift.dev.config import RolloutConfig
    from swift.dev.config.validate import validate_multi_turn_config

    with pytest.raises(ValueError, match='max_turns must be >= 1'):
        validate_multi_turn_config(RolloutConfig(max_turns=0))
    with pytest.raises(ValueError, match='max_trajectory_tokens must be >= 1'):
        validate_multi_turn_config(RolloutConfig(max_turns=4, max_trajectory_tokens=0))
    validate_multi_turn_config(RolloutConfig(max_turns=4, max_trajectory_tokens=8192))
    validate_multi_turn_config(RolloutConfig())  # max_turns=None -> single-turn, no constraint


def test_bootstrap_versions_output_and_abspaths_resume(tmp_path):
    resume = tmp_path / 'checkpoint-1'
    resume.mkdir()
    checkpoint = CheckpointConfig(output_dir=str(tmp_path / 'run'), resume_from_checkpoint=str(resume))
    model = ModelConfig(model_kwargs={'cli_runtime_test': 'yes'})
    bootstrap_run(model, checkpoint)
    assert checkpoint.output_dir.startswith(str((tmp_path / 'run').resolve()))
    assert checkpoint.resume_from_checkpoint == str(resume.resolve())
    assert model.model_kwargs == {'cli_runtime_test': 'yes'}


def test_dev_route_switch_defaults_to_v4_with_v5_opt_in(monkeypatch):
    # v4 is the DEFAULT CLI: an unset USE_SWIFT_V5 routes to v4, and '1' opts into v5.
    monkeypatch.delenv('USE_SWIFT_V5', raising=False)
    assert resolve_route('sft', ROUTE_MAPPING) == 'swift.cli.sft'
    assert resolve_route('export', ROUTE_MAPPING) == 'swift.cli.export'

    monkeypatch.setenv('USE_SWIFT_V5', '0')
    assert resolve_route('sft', ROUTE_MAPPING) == 'swift.cli.sft'
    assert resolve_route('export', ROUTE_MAPPING) == 'swift.cli.export'

    monkeypatch.setenv('USE_SWIFT_V5', '1')
    assert resolve_route('sft', ROUTE_MAPPING) == 'swift.dev.cli.sft'
    assert resolve_route('export', ROUTE_MAPPING) == 'swift.dev.cli.export'
    # twinkle unifies the Megatron/Transformers stacks, so v5 has no separate `megatron` command: the
    # backend is a single flag, and routing the legacy `megatron` command redirects instead of resolving.
    with pytest.raises(RuntimeError, match='--backend megatron'):
        resolve_route('sft', {'sft': 'swift.cli._megatron.sft'}, is_megatron=True)


def test_dev_torchrun_route_executes_as_module(monkeypatch):
    captured = {}
    monkeypatch.setenv('USE_SWIFT_V5', '1')
    monkeypatch.setattr('sys.argv', ['swift', 'export', '--model', 'm', '--backend', 'megatron'])
    monkeypatch.setattr('swift.cli.main.get_torchrun_args', lambda: ['--nproc_per_node', '2'])

    class FakeProcess:
        returncode = 0

        def wait(self):
            return 0

    def fake_popen(args):
        captured['args'] = args
        return FakeProcess()

    monkeypatch.setattr('swift.cli.main.subprocess.Popen', fake_popen)
    cli_main()
    # `swift export --backend megatron` is the single distributed Megatron export entry, so the dev
    # export route relaunches under torchrun as a module when NPROC_PER_NODE/NNODES is set.
    assert captured['args'][-6:] == ['--module', 'swift.dev.cli.export', '--model', 'm', '--backend', 'megatron']


def test_export_parses_actions_into_existing_configs():
    configs = parse_export_configs([
        '--model',
        'm',
        '--load_args',
        'false',
        '--adapters',
        'a',
        '--merge_lora',
        'true',
        '--quant_method',
        'gptq',
        '--quant_bits',
        '4',
        '--quant_n_samples',
        '12',
        '--quant_batch_size',
        '2',
        '--group_size',
        '64',
        '--dataset',
        'd',
        '--output_dir',
        'out',
        '--exist_ok',
        'true',
        '--test_convert_dtype',
        'bfloat16',
    ])
    assert configs['convert_config'].merge_lora is True
    assert configs['convert_config'].exist_ok is True
    assert configs['quantize_config'].quant_method == 'gptq'
    assert configs['quantize_config'].quant_bits == 4
    assert configs['quantize_config'].quant_n_samples == 12
    assert configs['tuner_config'].adapters == ['a']
    assert configs['checkpoint_config'].output_dir == 'out'


@pytest.mark.parametrize('value', [None, '', '0', 'false', 'no', 'off'])
def test_v4_route_is_the_default(monkeypatch, value):
    if value is None:
        monkeypatch.delenv('USE_SWIFT_V5', raising=False)
    else:
        monkeypatch.setenv('USE_SWIFT_V5', value)
    assert resolve_route('sft', ROUTE_MAPPING) == ROUTE_MAPPING['sft']


@pytest.mark.parametrize('value', ['1', 'true', 'yes', 'on'])
def test_v5_route_requires_an_explicit_opt_in(monkeypatch, value):
    from swift.cli.main import DEV_ROUTE_MAPPING

    monkeypatch.setenv('USE_SWIFT_V5', value)
    assert resolve_route('sft', ROUTE_MAPPING) == DEV_ROUTE_MAPPING['sft']


def test_invalid_v5_switch_is_rejected(monkeypatch):
    monkeypatch.setenv('USE_SWIFT_V5', 'maybe')
    with pytest.raises(ValueError, match='USE_SWIFT_V5'):
        resolve_route('sft', ROUTE_MAPPING)


def test_all_v5_routes_are_complete(monkeypatch):
    from swift.cli.main import DEV_ROUTE_MAPPING

    monkeypatch.setenv('USE_SWIFT_V5', '1')
    # Every dev route resolves to its dev module; the legacy `merge-lora` command is `merge` in v5.
    for command, module in DEV_ROUTE_MAPPING.items():
        assert resolve_route(command, ROUTE_MAPPING) == module
    assert resolve_route('web-ui', ROUTE_MAPPING) == ROUTE_MAPPING['web-ui']
    # v5 has no separate `megatron` command for any of the unified commands: routing one redirects.
    for command in ('pt', 'sft', 'rlhf', 'export'):
        with pytest.raises(RuntimeError, match='--backend megatron'):
            resolve_route(command, ROUTE_MAPPING, is_megatron=True)


def test_all_cli_parsers_accept_minimal_argv(tmp_path):
    from swift.dev.cli.deploy import parse_deploy_configs
    from swift.dev.cli.eval import parse_eval_configs
    from swift.dev.cli.infer import parse_infer_configs
    from swift.dev.cli.merge import parse_merge_configs
    from swift.dev.cli.rl import parse_rl_configs

    assert parse_infer_configs(['--model', 'm', '--load_args', 'false'])['model_config'].model == 'm'
    assert parse_deploy_configs(['--model', 'm', '--load_args', 'false'])['model_config'].model == 'm'
    assert parse_eval_configs(['--model', 'm', '--load_args', 'false', '--eval_dataset',
                               'bench'])['eval_config'].eval_dataset == ['bench']
    assert parse_merge_configs(['--model', 'm', '--load_args', 'false', '--adapters',
                                'a'])['tuner_config'].adapters == ['a']
    for rl_type in ('dpo', 'kto', 'cpo', 'orpo', 'simpo', 'rm', 'grpo', 'ppo', 'gkd'):
        configs = parse_rl_configs(['--model', 'm', '--load_args', 'false', '--dataset', 'd', '--rlhf_type', rl_type])
        assert configs['rl_config'].rl_type == rl_type


def test_megatron_rlhf_parser_applies_megatron_surface(monkeypatch):
    from swift.dev.cli.rl import parse_rl_configs

    monkeypatch.setenv('WORLD_SIZE', '4')
    configs = parse_rl_configs([
        '--model',
        'm',
        '--load_args',
        'false',
        '--dataset',
        'd',
        '--rlhf_type',
        'dpo',
        '--lr',
        '0.0002',
        '--micro_batch_size',
        '2',
        '--global_batch_size',
        '8',
        '--bf16',
        'true',
        '--attention_backend',
        'fused',
        '--backend',
        'megatron',
    ])
    assert configs['distributed_config'].backend == 'megatron'
    # The trainer is sized by the launcher: 4 torchrun ranks, no layout of its own.
    assert configs['distributed_config'].parallel_spec is None
    assert configs['distributed_config'].world_size == 4
    assert configs['train_config'].gradient_accumulation_steps == 1
    assert configs['model_config'].torch_dtype == 'bfloat16'
    assert configs['model_config'].attn_impl == 'fused'


def test_rl_mode_remote_survives_parse_for_every_family():
    """--mode remote stays remote for every rl_type: the mode='ray' overrides must not turn a
    remote request into a local Ray run, and no sampler_mode default is stamped (the served
    sampler owns its own placement)."""
    from swift.dev.cli.rl import parse_rl_configs

    for rl_type in ('grpo', 'ppo', 'rft', 'gkd', 'dpo', 'kto', 'cpo', 'orpo', 'simpo', 'rm'):
        configs = parse_rl_configs(
            ['--model', 'm', '--load_args', 'false', '--dataset', 'd', '--rl_type', rl_type, '--mode', 'remote'])
        assert configs['distributed_config'].mode == 'remote', rl_type
        assert configs['rollout_config'].sampler_mode is None, rl_type


def test_rl_mode_defaults_to_ray_with_a_standalone_sampler():
    """Without --mode remote the online family forces mode='ray' + the standalone sampler
    default; the offline preference family forces the mode only (it rolls out nothing)."""
    from swift.dev.cli.rl import parse_rl_configs

    online = parse_rl_configs(['--model', 'm', '--load_args', 'false', '--dataset', 'd', '--rl_type', 'grpo'])
    assert online['distributed_config'].mode == 'ray'
    assert online['rollout_config'].sampler_mode == 'standalone'
    offline = parse_rl_configs(['--model', 'm', '--load_args', 'false', '--dataset', 'd', '--rl_type', 'dpo'])
    assert offline['distributed_config'].mode == 'ray'
    assert offline['rollout_config'].sampler_mode is None


# --- the CLI <-> recipe call contract: the online recipes must share the leading positional
# names AND order, or run_rl_configs' single dispatch call binds configs to wrong parameters.

_ONLINE_POSITIONALS = (
    'model_config',
    'template_config',
    'dataset_config',
    'train_config',
    'distributed_config',
    'checkpoint_config',
    'rollout_config',
    'rl_config',
    'reward_config',
    'tuner_config',
    'generation_config',
    'logging_config',
    'quantize_config',
    'megatron_config',
    'moe_config',
)
# The offline RLHF family takes no rollout and no generation config (see run_rl_configs' branch).
_OFFLINE_POSITIONALS = tuple(
    name for name in _ONLINE_POSITIONALS if name not in ('rollout_config', 'generation_config'))
# What run_rl_configs actually passes to the online recipes: eight positionals, then these.
_DISPATCH_POSITIONAL_COUNT = 8
_DISPATCH_KEYWORDS = ('reward_config', 'tuner_config', 'generation_config', 'logging_config', 'quantize_config',
                      'megatron_config', 'moe_config', 'output_dir')


def _online_recipes():
    from swift.dev.recipe.distill import run_distill
    from swift.dev.recipe.rft import run_rft
    return {'rft': run_rft, 'distill(gkd)': run_distill}


def _positionals(recipe):
    return tuple(
        p.name for p in inspect.signature(recipe).parameters.values()
        if p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD)


@pytest.mark.parametrize('rl_type', sorted(_online_recipes()))
def test_every_online_recipe_shares_one_positional_shape(rl_type):
    """The eight-positional online recipes are interchangeable at one call site, so their leading
    parameters must be identical name-for-name and in the same order."""
    assert _positionals(_online_recipes()[rl_type]) == _ONLINE_POSITIONALS


def test_the_cli_dispatch_binds_against_every_online_recipe():
    """Replay run_rl_configs' actual call -- eight positionals plus its keyword set -- against
    each recipe signature."""
    positional = [object()] * _DISPATCH_POSITIONAL_COUNT
    keywords = {name: object() for name in _DISPATCH_KEYWORDS}
    for rl_type, recipe in _online_recipes().items():
        try:
            inspect.signature(recipe).bind(*positional, **keywords)
        except TypeError as exc:
            raise AssertionError(f'{rl_type}: the CLI dispatch does not bind -- {exc}') from exc


@pytest.mark.parametrize('rl_type', sorted(_online_recipes()))
def test_the_dispatch_tail_is_keyword_only(rl_type):
    """Everything past the shared shape must stay keyword-only: the CLI passes ``output_dir`` by
    name, so a recipe that made it positional would take it from the wrong place."""
    parameters = list(inspect.signature(_online_recipes()[rl_type]).parameters.values())
    tail = parameters[len(_ONLINE_POSITIONALS):]
    assert [p.name for p in tail] == ['output_dir', '_save_final']
    assert all(p.kind is inspect.Parameter.KEYWORD_ONLY for p in tail)


def test_the_offline_family_drops_rollout_and_generation():
    """The offline branch is a separate contract: same order, minus the two configs it never reads."""
    from swift.dev.recipe.rlhf import run_dpo
    assert _positionals(run_dpo) == _OFFLINE_POSITIONALS


# --- the policy family's own contract: run_rl_configs' POLICY_RL_TYPES branch builds ONE
# RecipeConfigs dataclass and calls run_policy(configs, output_dir=...).


def _policy_recipe():
    from swift.dev.recipe.policy import run_policy
    return run_policy


def test_policy_recipe_takes_one_configs_dataclass():
    """The policy entry's leading contract is a single ``configs: RecipeConfigs`` positional --
    not the online family's eight-config prefix -- followed by the same keyword-only tail."""
    parameters = list(inspect.signature(_policy_recipe(), eval_str=True).parameters.values())
    positional = [p for p in parameters if p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD]
    assert [p.name for p in positional] == ['configs']
    from swift.dev.recipe.configs import RecipeConfigs
    assert positional[0].annotation is RecipeConfigs
    tail = parameters[len(positional):]
    assert [p.name for p in tail] == ['output_dir', '_save_final']
    assert all(p.kind is inspect.Parameter.KEYWORD_ONLY for p in tail)


def test_the_cli_dispatch_binds_against_the_policy_recipe():
    """Replay run_rl_configs' policy branch -- one RecipeConfigs positional plus output_dir;
    the old eight-positional dispatch must no longer bind."""
    from swift.dev.recipe.configs import RecipeConfigs
    recipe = _policy_recipe()
    configs = RecipeConfigs(
        model=ModelConfig(),
        template=TemplateConfig(),
        dataset=DatasetConfig(),
        train=TrainConfig(),
        distributed=DistributedConfig())
    inspect.signature(recipe).bind(configs, output_dir=object())
    with pytest.raises(TypeError):
        inspect.signature(recipe).bind(*[object()] * _DISPATCH_POSITIONAL_COUNT,
                                       **{name: object()
                                          for name in _DISPATCH_KEYWORDS})


def _rl_cli_source_path():
    """The CLI module whose policy branch constructs RecipeConfigs (repo root/swift/dev/cli/rl.py)."""
    from pathlib import Path

    # parents: [0]=config [1]=component [2]=v5 [3]=tests [4]=repo root.
    return Path(__file__).resolve().parents[4] / 'swift' / 'dev' / 'cli' / 'rl.py'


def _recipe_configs_cli_keywords(source_path):
    """The keyword set the CLI actually passes to ``RecipeConfigs(...)``, read from the source
    with ``ast`` -- not a hardcoded copy of the dataclass, which would never see cli/rl.py."""
    import ast
    tree = ast.parse(source_path.read_text(encoding='utf-8'))
    calls = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'RecipeConfigs'
    ]
    assert len(calls) == 1, f'expected exactly one RecipeConfigs(...) construction in {source_path}, found {len(calls)}'
    call = calls[0]
    assert not call.args, 'RecipeConfigs(...) must be built by keyword; positional args escape the field pin'
    assert all(kw.arg is not None for kw in call.keywords), 'a **splat hides the threaded names from the pin'
    return {kw.arg for kw in call.keywords}


def test_recipe_configs_carries_every_config_the_policy_branch_threads():
    """RecipeConfigs fields must equal the keywords cli/rl.py actually threads, parsed from the
    CLI's construction site so adding/removing a keyword on either side turns this test red."""
    import dataclasses

    from swift.dev.recipe.configs import RecipeConfigs
    threaded = _recipe_configs_cli_keywords(_rl_cli_source_path())
    fields = {f.name for f in dataclasses.fields(RecipeConfigs)}
    assert threaded == fields, (
        f'cli/rl.py threads {sorted(threaded)} into RecipeConfigs but the dataclass declares '
        f'{sorted(fields)}; missing={sorted(fields - threaded)} unexpected={sorted(threaded - fields)}')


def test_no_signature_line_carries_a_parameter_after_a_comment():
    """Repo-wide guard: a comment inside an open ``def`` signature swallows any parameter-looking
    text after it on that line while the file stays valid Python, so the AST cannot report it.
    Scan the parameter list's source lines for text after '#' that looks like an annotated
    parameter or a default; directive comments (noqa / type: ignore) carry neither.
    """
    import ast
    import re
    from pathlib import Path

    looks_like_parameter = re.compile(r"""\b\w+\s*:\s*['\["]|(?<![=!<>])\b\w+\s*=\s*[^=]""")
    offenders = []
    # parents: [0]=config [1]=component [2]=v5 [3]=tests [4]=repo root; dev's tree is root/swift/dev.
    root = Path(__file__).resolve().parents[4] / 'swift' / 'dev'
    scanned = 0
    for path in sorted(root.rglob('*.py')):
        source = path.read_text(encoding='utf-8')
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        scanned += 1
        lines = source.splitlines()
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            depth = 0
            # Only a comment while the parameter list's parentheses are open can swallow a
            # parameter; body prose and a trailing comment after ')' both sit at depth 0.
            for number in range(node.lineno, node.body[0].lineno):
                line = lines[number - 1]
                comment_at = line.find('#')
                open_part = line if comment_at < 0 else line[:comment_at]
                # Quoted annotation text can legitimately hold parentheses; drop it before counting.
                depth += len(re.findall(r'[([{]', re.sub(r"'[^']*'|\"[^\"]*\"", '', open_part)))
                depth -= len(re.findall(r'[)\]}]', re.sub(r"'[^']*'|\"[^\"]*\"", '', open_part)))
                if comment_at >= 0 and depth > 0 and looks_like_parameter.search(line[comment_at + 1:]):
                    offenders.append(f'{path.relative_to(root)}:{number}')
    # Control: a scan that visits nothing passes vacuously, so the visited count is asserted too.
    assert scanned > 100, f'the signature scan only saw {scanned} files under {root}'
    assert not offenders, ('a comment inside these parameter lists is followed by parameter-looking text, which Python '
                           f'swallows along with the comment: {offenders}')
