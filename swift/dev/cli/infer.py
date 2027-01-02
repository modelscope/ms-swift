# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import datetime as dt
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from swift.dev.utils.logger import get_logger

logger = get_logger()


@dataclass
class InferCliConfig:
    eval_human: bool = False
    merge_lora: bool = False
    num_samples: int = 1
    multi_round: bool = True


def parse_infer_configs(argv: Optional[List[str]] = None) -> Dict[str, Any]:
    from swift.dev.cli.legacy_coverage import reject_legacy_only_flags
    from swift.dev.cli.parser import flag_names, normalize_sampler, parse_configs_strict, resolve_argv, select_tuner
    from swift.dev.config import (CheckpointConfig, DatasetConfig, DistributedConfig, GenerationConfig, InferConfig,
                                  ModelConfig, PluginConfig, QuantizeConfig, RewardConfig, RolloutConfig, RuntimeConfig,
                                  TemplateConfig, TunerConfig)

    effective_argv = resolve_argv(argv)
    reject_legacy_only_flags('infer', effective_argv)
    # infer absorbs the whole synthesis surface: InferConfig carries the best-of-n / reward / token-dump
    # knobs, RewardConfig the reward channels, RolloutConfig the multi-turn knobs. All names unique here.
    classes = [
        ModelConfig, PluginConfig, TemplateConfig, DatasetConfig, DistributedConfig, CheckpointConfig, TunerConfig,
        GenerationConfig, RolloutConfig, InferConfig, RewardConfig, QuantizeConfig, InferCliConfig, RuntimeConfig
    ]
    configs = parse_configs_strict(classes, effective_argv, command='swift infer', load_args_default=True)
    names = ('model_config', 'plugin_config', 'template_config', 'dataset_config', 'distributed_config',
             'checkpoint_config', 'tuner_config', 'generation_config', 'rollout_config', 'infer_config',
             'reward_config', 'quantize_config', 'cli_config', 'runtime_config')
    result = dict(zip(names, configs))
    result['tuner_config'] = select_tuner(result['tuner_config'])
    infer_config = result['infer_config']
    normalize_sampler(infer_config)
    passed = flag_names(effective_argv)
    # Legacy sampling spellings folded into their canonical InferConfig fields, mirroring the old sample CLI.
    if infer_config.num_sampling_batch_size is not None:
        infer_config.batch_size = infer_config.num_sampling_batch_size
    if infer_config.num_sampling_batches is not None:
        infer_config.max_batches = infer_config.num_sampling_batches
    if 'padding_side' not in passed:
        result['template_config'].padding_side = 'left'
    # num_samples (the CLI spelling) and num_return_sequences (the InferConfig field) are one knob under
    # two names; an explicit value for either drives the other so both entry points agree.
    if 'num_samples' in passed:
        infer_config.num_return_sequences = result['cli_config'].num_samples
    if 'num_return_sequences' in passed:
        result['cli_config'].num_samples = infer_config.num_return_sequences
    if infer_config.output_format != 'dpo':
        # The best-of-n ranking knobs only shape 'dpo' output; say so instead of dropping them silently.
        ignored = [
            name for name, value in (('reward_threshold', infer_config.reward_threshold),
                                     ('easy_query_threshold', infer_config.easy_query_threshold)) if value is not None
        ]
        if 'n_best_to_keep' in passed:
            ignored.append('n_best_to_keep')
        if ignored:
            logger.warning(f"output_format={infer_config.output_format!r} ignores {', '.join(ignored)}; they only "
                           "shape the best-of-n ranking under output_format='dpo'. Switch to 'dpo' to apply them.")
    has_dataset = bool(result['dataset_config'].dataset or result['dataset_config'].val_dataset)
    if result['generation_config'].stream is None:
        # An API sampler answers a whole turn per request: nothing to stream, so the interactive default
        # is single-shot there and an explicit --stream true is refused rather than ignored.
        result['generation_config'].stream = not has_dataset and infer_config.sampler != 'openai'
    if infer_config.sampler == 'openai' and result['generation_config'].stream:
        raise ValueError(
            '--sampler openai answers one request per turn and cannot --stream true; drop --stream (or pass '
            '--stream false).')
    if result['generation_config'].stream and result['generation_config'].num_beams != 1:
        result['generation_config'].stream = False
    return result


def _derive_result_path(configs: Dict[str, Any]) -> None:
    infer_config = configs['infer_config']
    dataset_config = configs['dataset_config']
    # result_path is the single output truth: an explicit --result_path wins, otherwise a dataset run
    # falls back to a timestamped path under result/<model>/infer_result.
    if infer_config.result_path:
        infer_config.result_path = os.path.abspath(os.path.expanduser(infer_config.result_path))
    elif dataset_config.dataset or dataset_config.val_dataset:
        model = (configs['model_config'].model or 'model').rstrip('/')
        model_suffix = os.path.basename(model)
        timestamp = dt.datetime.now().strftime('%Y%m%d-%H%M%S')
        infer_config.result_path = os.path.abspath(
            os.path.join('result', model_suffix, 'infer_result', f'{timestamp}.jsonl'))


def _interactive_dp_width(distributed_config: Any,
                          sampler_gpus_per_worker: int = 1,
                          *,
                          rollout_config: Any = None,
                          backend: str = 'vllm') -> int:
    """How many data-parallel drivers an interactive run would have.

    Ray mode runs one driver with DP inside the sampler mesh (data world size), one rank per sampler
    worker (a worker spans the engine's tp*pp cards, else ``sampler_gpus_per_worker``); local
    (torchrun) mode runs this recipe on every rank, so the width is the torchrun world size. The
    REPL sends one request at a time to one sampler, so a replica count nobody wrote is one worker,
    not one per visible card.
    """
    if distributed_config is not None and distributed_config.mode == 'ray':
        from swift.dev.builder import build_parallel_mesh
        from swift.dev.config import sampler_engine_parallel
        from swift.dev.recipe.infer.inferencer import _sampler_gpus_per_worker, _sampler_mesh_config

        layout = sampler_engine_parallel(distributed_config, rollout_config, backend)
        if layout[2] is None:
            return 1
        cards = _sampler_gpus_per_worker(layout, sampler_gpus_per_worker)
        workers = distributed_config.world_size // cards
        mesh = build_parallel_mesh(_sampler_mesh_config(distributed_config, workers), none_if_single_rank=True)
        return int(getattr(mesh, 'data_world_size', 1)) if mesh is not None else 1
    return max(1, int(os.getenv('WORLD_SIZE') or 1))


def _guard_interactive(distributed_config: Any,
                       task_type: Optional[str],
                       sampler_gpus_per_worker: int = 1,
                       *,
                       rollout_config: Any = None,
                       backend: str = 'vllm') -> None:
    """Reject interactive REPL runs it cannot drive: a non-generative task_type only scores a forward
    pass, and dp>1 would open competing REPLs (torchrun) or shard the batch (DP>1 sampler)."""
    from swift.dev.builder import is_pooling_task

    # The REPL builds its own sampler and never enters Inferencer.__call__, so the dataset path's
    # remote refusal does not cover it; guard here or --mode remote silently chats with a LOCAL engine.
    if distributed_config is not None and distributed_config.mode == 'remote':
        from swift.dev.recipe.infer.inferencer import REMOTE_MODE_REFUSAL
        raise ValueError(REMOTE_MODE_REFUSAL)
    task_type = task_type or 'causal_lm'
    if is_pooling_task(task_type) or task_type in ('generative_reranker', 'decision'):
        raise ValueError(f'task_type={task_type!r} scores a forward pass, which the interactive REPL cannot drive (it '
                         'only generates text). Run over a dataset (--dataset / --val_dataset) to score it.')
    dp = _interactive_dp_width(
        distributed_config, sampler_gpus_per_worker, rollout_config=rollout_config, backend=backend)
    if dp > 1:
        raise ValueError(f'The interactive REPL needs a single data-parallel driver, but this run has dp={dp}: under '
                         'torchrun every rank would open its own REPL, and a DP>1 sampler shards the batch across '
                         'ranks. Run with dp=1 (tensor parallelism is fine), or infer over a dataset.')


def infer_main(argv: Optional[List[str]] = None):
    """SIGTERM/SIGINT contract: clean up, then exit -- never leave the GPU behind.

    The handler turns the signal into SystemExit so the component's finally shuts the engine
    down; the wrapper then hard-exits once cleanup is done so no lingering non-daemon thread
    holds the process (and its GPU). A second signal restores the default action and kills
    immediately.
    """
    import os
    import signal
    import sys

    terminated: List[int] = []

    def _terminate(signum, frame):
        terminated.append(signum)
        signal.signal(signum, signal.SIG_DFL)
        raise SystemExit(128 + signum)

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, _terminate)
    try:
        return _infer_main(argv)
    finally:
        if terminated:
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(128 + terminated[0])


def _infer_main(argv: Optional[List[str]] = None):
    from swift.dev.builder import build_engine_args
    from swift.dev.config import process_and_validate_configs
    from swift.dev.recipe.infer import infer_cli, run_infer

    configs = parse_infer_configs(argv)
    infer_config = configs['infer_config']
    reward_config = configs['reward_config']
    cli_config = configs['cli_config']
    has_dataset = bool(configs['dataset_config'].dataset or configs['dataset_config'].val_dataset)
    interactive = cli_config.eval_human or not has_dataset
    if interactive:
        _guard_interactive(
            configs['distributed_config'],
            configs['model_config'].task_type,
            configs['infer_config'].sampler_gpus_per_worker,
            rollout_config=configs['rollout_config'],
            backend=configs['infer_config'].sampler)
    # 'no' and 'openai' load no local weights, so a dataset run skips model resolution (--model is
    # the served name); interactive 'no' still resolves -- the REPL builds its chat template from it.
    resolve_model = infer_config.sampler not in ('no', 'openai') or (interactive and infer_config.sampler == 'no')
    process_and_validate_configs(configs, add_version=False, create_output_dir=False, resolve_model=resolve_model)
    _derive_result_path(configs)
    adapters = configs['tuner_config'].adapters if configs['tuner_config'] is not None else None
    # backend is unified on sampler, whose value names the message-only 'no' too.
    backend = infer_config.sampler
    engine_args = build_engine_args(backend, infer_config, configs['rollout_config'], configs['distributed_config'])
    # engine_kwargs is a generic escape hatch into the engine args, not a synthesis-only knob: a plain
    # inference run tunes its engine the same way, so it is merged regardless of intent.
    if infer_config.engine_kwargs:
        engine_args.update(infer_config.engine_kwargs)

    if interactive:
        return infer_cli(
            configs['model_config'],
            configs['template_config'],
            configs['generation_config'],
            backend=backend,
            engine_args=engine_args,
            adapters=adapters,
            quantize_config=configs['quantize_config'],
            multi_round=cli_config.multi_round,
            rollout_config=configs['rollout_config'],
            base_url=infer_config.infer_url,
            api_key=infer_config.infer_api_key,
        )

    # result_path is the single output truth: run_infer splits a 'dpo'/resumed run's path into
    # output_dir/output_file, so its checkpoint sidecar lands beside the jsonl.
    return run_infer(
        configs['model_config'],
        configs['template_config'],
        configs['dataset_config'],
        infer_config,
        configs['generation_config'],
        reward_config=reward_config,
        rollout_config=configs['rollout_config'],
        backend=backend,
        engine_args=engine_args,
        distributed_config=configs['distributed_config'],
        tuner_config=configs['tuner_config'],
        adapters=adapters,
        quantize_config=configs['quantize_config'],
        plugin_config=configs['plugin_config'],
        merge_lora=cli_config.merge_lora,
        max_rows=infer_config.val_dataset_sample,
        split_dataset_ratio=configs['dataset_config'].split_dataset_ratio,
        output_path=infer_config.result_path,
    )


if __name__ == '__main__':
    infer_main()
