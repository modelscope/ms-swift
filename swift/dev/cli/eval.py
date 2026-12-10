# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional


def parse_eval_configs(argv: Optional[List[str]] = None) -> Dict[str, Any]:
    from swift.dev.cli.legacy_coverage import reject_legacy_only_flags
    from swift.dev.cli.parser import normalize_sampler, parse_configs_strict, resolve_argv, select_tuner
    from swift.dev.config import (CheckpointConfig, DatasetConfig, DistributedConfig, EvalConfig, InferConfig,
                                  ModelConfig, PluginConfig, QuantizeConfig, RolloutConfig, RuntimeConfig, TemplateConfig,
                                  TunerConfig)

    effective_argv = resolve_argv(argv)
    reject_legacy_only_flags('eval', effective_argv)
    classes = [
        ModelConfig, PluginConfig, TemplateConfig, DatasetConfig, DistributedConfig, CheckpointConfig, TunerConfig,
        RolloutConfig, InferConfig, EvalConfig, QuantizeConfig, RuntimeConfig
    ]
    # ``strict`` is unique to DatasetConfig (the column-mapping gate), so no owner pinning is needed.
    configs = parse_configs_strict(classes, effective_argv, command='swift eval', load_args_default=True)
    names = ('model_config', 'plugin_config', 'template_config', 'dataset_config', 'distributed_config',
             'checkpoint_config', 'tuner_config', 'rollout_config', 'infer_config', 'eval_config', 'quantize_config',
             'runtime_config')
    result = dict(zip(names, configs))
    result['tuner_config'] = select_tuner(result['tuner_config'])
    eval_config = result['eval_config']
    from swift.dev.utils.storage import is_remote_url

    for flag in ('eval_output_dir', 'result_jsonl'):
        if is_remote_url(getattr(eval_config, flag)):
            # EvalScope writes its reports in place through local file APIs.
            raise ValueError(f'--{flag} does not support oss:// / s3://: write to a local path and '
                             'upload the result afterwards.')
    eval_config.eval_output_dir = os.path.abspath(os.path.expanduser(eval_config.eval_output_dir))
    if eval_config.result_jsonl:
        eval_config.result_jsonl = os.path.abspath(os.path.expanduser(eval_config.result_jsonl))
    normalize_sampler(result['infer_config'])
    return result


def eval_main(argv: Optional[List[str]] = None):
    from swift.dev.builder import build_engine_args
    from swift.dev.config import process_and_validate_configs, sampler_engine_parallel
    from swift.dev.recipe.infer import run_eval

    configs = parse_eval_configs(argv)
    if configs['eval_config'].eval_url:
        # api mode: the model lives behind the endpoint, so resolving the id (a hub download)
        # and building local engine args are both wrong -- ``--model`` is a served model name.
        process_and_validate_configs(configs, add_version=False, create_output_dir=False, resolve_model=False)
        return run_eval(configs['model_config'], configs['template_config'], configs['eval_config'])
    backend = configs['infer_config'].sampler
    # eval scores with ONE local engine: the layout's tp/pp widen it, but its dp names replicas, which
    # would be silently dropped here.
    if sampler_engine_parallel(configs['distributed_config'], configs['rollout_config'], backend)[2] is not None:
        raise ValueError('swift eval scores with one local engine and cannot spread sampler replicas: drop the dp '
                         'axis of --parallel_spec (and the engine\'s data-parallel size), keeping tp/pp only, or '
                         'score a served deployment through --eval_url.')
    process_and_validate_configs(configs, add_version=False, create_output_dir=False, resolve_model=True)
    adapters = configs['tuner_config'].adapters if configs['tuner_config'] is not None else None
    engine_args = build_engine_args(backend, configs['infer_config'], configs['rollout_config'],
                                    configs['distributed_config'])
    # engine_kwargs is the generic escape hatch into the engine args, merged exactly like the infer
    # command: without it the field is silently dead under eval.
    if configs['infer_config'].engine_kwargs:
        engine_args.update(configs['infer_config'].engine_kwargs)
    return run_eval(
        configs['model_config'],
        configs['template_config'],
        configs['eval_config'],
        backend=backend,
        engine_args=engine_args,
        adapters=adapters,
        quantize_config=configs['quantize_config'],
    )


if __name__ == '__main__':
    eval_main()
