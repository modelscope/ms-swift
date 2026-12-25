# Copyright (c) ModelScope Contributors. All rights reserved.
"""``swift rsi``: the self-improvement research loop (audit -> review -> plan -> train -> select -> adopt)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional


def parse_rsi_configs(argv: Optional[List[str]] = None) -> Dict[str, Any]:
    """Parse argv into the Configs run_rsi consumes, with the tuner normalized for the loop.

    The ``rsi_`` prefixes keep every loop flag unique across the shared Configs, so no
    ``field_owners`` disambiguation is needed. DatasetConfig is deliberately absent: the loop
    reshapes a frozen training pool taken through --rsi_train_pool and scores frozen held-out
    sets taken through --rsi_dev_dataset/--rsi_test_dataset, so --dataset and its DatasetConfig
    siblings stay unknown arguments the strict parser refuses. The returned tuner_config is the
    loop's value -- None when --tuner is absent (full checkpoints), select_tuner()'s output
    otherwise -- so the downstream learning-rate derivation sees full-run semantics, not the
    Config-wide lora default.
    """
    from swift.dev.cli.legacy_coverage import reject_legacy_only_flags
    from swift.dev.cli.parser import parse_configs_strict, resolve_argv, select_tuner
    from swift.dev.config import (CheckpointConfig, DistributedConfig, LoggingConfig, ModelConfig, PluginConfig,
                                  QuantizeConfig, RsiConfig, TemplateConfig, TrainConfig, TunerConfig)

    effective_argv = resolve_argv(argv)
    reject_legacy_only_flags('rsi', effective_argv)
    classes = [
        ModelConfig, PluginConfig, TemplateConfig, TrainConfig, DistributedConfig, CheckpointConfig, LoggingConfig,
        TunerConfig, QuantizeConfig, RsiConfig
    ]
    parsed = parse_configs_strict(classes, effective_argv, command='swift rsi')
    configs = dict(
        zip(('model_config', 'plugin_config', 'template_config', 'train_config', 'distributed_config',
             'checkpoint_config', 'logging_config', 'tuner_config', 'quantize_config', 'rsi_config'), parsed))
    # The loop trains full checkpoints only, so an absent --tuner means full rather than the
    # Config-wide lora default; an explicitly chosen adapter tuner is refused by run_rsi itself.
    # Normalized HERE (parse time) so process_and_validate_configs' learning-rate derivation in
    # rsi_main sees full (1e-5), not the lora default that would otherwise stand in as 1e-4.
    tuner_config = configs['tuner_config']
    explicit = tuner_config._explicit_fields
    if 'tuner' not in explicit and explicit & _ADAPTER_ONLY_FIELDS:
        raise ValueError(f'{sorted(explicit & _ADAPTER_ONLY_FIELDS)} need an explicit --tuner: '
                         'swift rsi trains full checkpoints only.')
    configs['tuner_config'] = select_tuner(tuner_config) if 'tuner' in explicit else None
    return configs


# TunerConfig fields that only make sense for an adapter tuner; the loop trains full checkpoints,
# so any of these set explicitly while --tuner is absent would silently flip the run to full.
_ADAPTER_ONLY_FIELDS = frozenset(('adapters', 'target_modules', 'target_regex', 'target_parameters', 'modules_to_save',
                                  'lora_rank', 'lora_alpha', 'lora_dropout', 'lora_bias', 'use_rslora', 'use_dora',
                                  'init_weights', 'lorap_lr_ratio', 'lorap_emb_lr', 'trainable_token_indices'))


def rsi_main(argv: Optional[List[str]] = None) -> List[dict]:
    from swift.dev.config import DatasetConfig, process_and_validate_configs
    from swift.dev.recipe.rsi.run_rsi import run_rsi

    configs = parse_rsi_configs(argv)
    if configs['distributed_config'].backend == 'megatron':
        # Refused BEFORE any heavy processing (process_and_validate_configs resolves the model and
        # creates the output dir); run_rsi repeats the check for direct callers (the example
        # train.py path).
        raise ValueError('swift rsi proposes and scores through run_infer, whose vLLM backend loads '
                         'Transformers weights; --backend megatron is not supported by the loop.')
    # The tuner arrived normalized from parse_rsi_configs: None without --tuner (full), the
    # select_tuner() output otherwise. process_and_validate_configs derives the learning rate
    # from configs['tuner_config'], which must see the loop's full-run semantics.
    # process_and_validate_configs hard-requires a dataset entry; the loop consumes only the
    # per-stage DatasetConfigs it builds itself, so an empty one just rides the shared
    # processing untouched.
    configs['dataset_config'] = DatasetConfig()
    process_and_validate_configs(configs)
    return run_rsi(
        configs['model_config'],
        configs['template_config'],
        configs['train_config'],
        configs['distributed_config'],
        configs['checkpoint_config'],
        configs['rsi_config'],
        tuner_config=configs['tuner_config'],
        logging_config=configs['logging_config'],
        quantize_config=configs['quantize_config'],
        output_dir=configs['checkpoint_config'].output_dir,
    )


if __name__ == '__main__':
    rsi_main()
