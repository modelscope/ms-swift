# Copyright (c) ModelScope Contributors. All rights reserved.
"""``swift rsi``: the self-improvement loop CLI (propose / verify / train / evaluate / adopt)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional


def parse_rsi_configs(argv: Optional[List[str]] = None) -> Dict[str, Any]:
    """Parse argv into the Configs run_rsi consumes, plus RsiConfig for the loop knobs.

    The ``rsi_`` prefixes keep every loop flag unique across the shared Configs, so no
    ``field_owners`` disambiguation is needed. DatasetConfig is deliberately absent: the loop
    authors its own training data each round and scores a frozen set taken through
    --rsi_dev_dataset, so --dataset and its DatasetConfig siblings stay unknown arguments the
    strict parser refuses.
    """
    from swift.dev.cli.legacy_coverage import reject_legacy_only_flags
    from swift.dev.cli.parser import parse_configs_strict, resolve_argv
    from swift.dev.config import (CheckpointConfig, DistributedConfig, LoggingConfig, ModelConfig, PluginConfig,
                                  QuantizeConfig, RsiConfig, TemplateConfig, TrainConfig, TunerConfig)

    effective_argv = resolve_argv(argv)
    reject_legacy_only_flags('rsi', effective_argv)
    classes = [
        ModelConfig, PluginConfig, TemplateConfig, TrainConfig, DistributedConfig, CheckpointConfig, LoggingConfig,
        TunerConfig, QuantizeConfig, RsiConfig
    ]
    configs = parse_configs_strict(classes, effective_argv, command='swift rsi')
    names = ('model_config', 'plugin_config', 'template_config', 'train_config', 'distributed_config',
             'checkpoint_config', 'logging_config', 'tuner_config', 'quantize_config', 'rsi_config')
    return dict(zip(names, configs))


# TunerConfig fields that only make sense for an adapter tuner; the loop trains full checkpoints,
# so any of these set explicitly while --tuner is absent would silently flip the run to full.
_ADAPTER_ONLY_FIELDS = frozenset(('adapters', 'target_modules', 'target_regex', 'target_parameters', 'modules_to_save',
                                  'lora_rank', 'lora_alpha', 'lora_dropout', 'lora_bias', 'use_rslora', 'use_dora',
                                  'init_weights', 'lorap_lr_ratio', 'lorap_emb_lr', 'trainable_token_indices'))


def rsi_main(argv: Optional[List[str]] = None) -> List[dict]:
    from swift.dev.cli.parser import select_tuner
    from swift.dev.config import DatasetConfig, process_and_validate_configs
    from swift.dev.recipe.rsi import run_rsi

    configs = parse_rsi_configs(argv)
    if configs['distributed_config'].backend == 'megatron':
        # Refused BEFORE any heavy processing (model resolution, output dirs): run_infer loads
        # Transformers weights, so megatron training products could never feed the next round.
        raise ValueError('swift rsi proposes and scores through run_infer, whose vLLM backend loads '
                         'Transformers weights; --backend megatron is not supported by the loop.')
    tuner_config = configs['tuner_config']
    # The loop trains full checkpoints only, so an absent --tuner means full rather than the
    # Config-wide lora default; an explicitly chosen adapter tuner is refused by run_rsi itself.
    # Normalized BEFORE process_and_validate_configs so its learning-rate derivation sees full
    # (1e-5), not the lora default that would otherwise stand in as 1e-4.
    explicit = set(getattr(tuner_config, '_explicit_fields', set()) or ())
    if tuner_config is not None and 'tuner' not in explicit and explicit & _ADAPTER_ONLY_FIELDS:
        raise ValueError(f'{sorted(explicit & _ADAPTER_ONLY_FIELDS)} need an explicit --tuner: '
                         'swift rsi trains full checkpoints only.')
    if tuner_config is None or 'tuner' not in explicit:
        tuner_config = None
    else:
        tuner_config = select_tuner(tuner_config)
    # The dict carries the normalized value: process_and_validate_configs derives the
    # learning rate from configs['tuner_config'], which must see the loop's full-run
    # semantics rather than the parser default.
    configs['tuner_config'] = tuner_config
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
        tuner_config=tuner_config,
        logging_config=configs['logging_config'],
        quantize_config=configs['quantize_config'],
        output_dir=configs['checkpoint_config'].output_dir,
    )


if __name__ == '__main__':
    rsi_main()
