# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import dataclasses
import os
from typing import TYPE_CHECKING, Any, Callable, Optional, Tuple

from swift.dev.config.adapter_config import has_adapter
from swift.dev.utils.logger import get_logger
from .rl_config import POLICY_RL_TYPES, RL_TYPES_DROPPING_REF_AT_BETA_ZERO, RL_TYPES_USING_REF_MODEL

if TYPE_CHECKING:
    from swift.dev.config import (CheckpointConfig, DatasetConfig, DistributedConfig, GenerationConfig, MegatronConfig,
                                  ModelConfig, PluginConfig, QuantizeConfig, RLConfig, RolloutConfig, TemplateConfig,
                                  TrainConfig, TunerConfig)

logger = get_logger()


def effective_temperature(generation_config: Optional['GenerationConfig']) -> float:
    """Resolve the one generation temperature, defaulting to 1.0."""
    temperature = generation_config.temperature if generation_config is not None else None
    if temperature is None:
        return 1.0
    temperature = float(temperature)
    if not (temperature > 0):
        raise ValueError(f'temperature must be > 0, got {temperature}')
    return temperature


def normalize_rl_type(rl_config: Optional['RLConfig']) -> None:
    """Fill the estimator default; REAL is its own rl_type, not a legacy GRPO spelling."""
    if rl_config is None:
        return
    normalize_advantage_estimator(rl_config)


def normalize_advantage_estimator(rl_config: Optional['RLConfig']) -> None:
    if rl_config is not None and rl_config.advantage_estimator is None:
        rl_config.advantage_estimator = 'gae' if rl_config.rl_type == 'ppo' else 'grpo'


def _policy_alias(rl_config: 'RLConfig', field: str, legacy: str):
    value = getattr(rl_config, field)
    if rl_config.rl_type != 'ppo':
        return value
    from .validate import _changed_fields

    changed = set(_changed_fields(rl_config))
    legacy_value = getattr(rl_config, legacy)
    if field in changed:
        if legacy in changed and value != legacy_value:
            raise ValueError(f'{field} and {legacy} specify different policy values.')
        return value
    return legacy_value


def policy_replay_count(rl_config: 'RLConfig') -> int:
    return _policy_alias(rl_config, 'num_iterations', 'num_ppo_epochs')


def policy_clip_range(rl_config: 'RLConfig') -> float:
    return _policy_alias(rl_config, 'epsilon', 'cliprange')


def _apply_npu_patches() -> None:
    from twinkle.utils import torch_util

    if not torch_util.is_npu_available():
        return
    # swift.model runs apply_all_patches() on first import. Environment and Accelerate
    # patches still apply when Twinkle handles the model kernels.
    import swift.model  # noqa: F401


def _apply_npu_patches_in_worker() -> None:
    cluster = os.environ.get('CLUSTER_NAME', '')
    if cluster not in ('model', 'ref', 'critic'):
        role, _, index = cluster.partition('_')
        if role not in ('teacher', 'reward', 'prm') or not index.isdecimal():
            return
        # Scalar rewards and generative judges share reward_<i>. Twinkle names each
        # worker <group>-<class>-<instance>-<rank>, so only patch model actors.
        if role == 'reward' and not os.environ.get('WORKER_NAME', '').startswith(f'{cluster}-TransformersModel-'):
            return
    _apply_npu_patches()


def process_configs(
    model_config: 'ModelConfig',
    template_config: 'TemplateConfig',
    dataset_config: 'DatasetConfig',
    train_config: 'TrainConfig',
    distributed_config: 'DistributedConfig',
    checkpoint_config: Optional['CheckpointConfig'] = None,
    tuner_config: Optional['TunerConfig'] = None,
    rl_config: Optional['RLConfig'] = None,
    rollout_config: Optional['RolloutConfig'] = None,
    quantize_config: Optional['QuantizeConfig'] = None,
    plugin_config: Optional['PluginConfig'] = None,
    reward_config: Optional['RewardConfig'] = None,
    training: bool = True,
) -> None:
    """Load configured plugins and resolve every cross-Config derived value in place.

    Idempotent: running it twice leaves the same result, so callers may repeat the lifecycle.
    ``training`` is False for the commands that only run a model (infer, eval, deploy, export, merge):
    their TrainConfig is a placeholder and its learning rate is left alone.
    """
    # The model switch is read once, on first import, including imports from external plugins.
    from twinkle.utils import Platform

    from swift.dev.utils.plugin import PluginRegistry, publish_worker_setup_hook

    is_npu = Platform.get_platform().__name__ == 'NPU'
    npu_training = (
        is_npu and training and distributed_config.mode != 'remote' and distributed_config.backend in (None, 'hf'))
    enable_model_patch = is_npu
    if npu_training:
        model_kwargs = model_config.model_kwargs or {}
        # Swift's model patches are process-wide. Leave the model untouched for any
        # explicit Twinkle kernel selection, including a subset of ops.
        enable_model_patch = not (model_config.enable_kernel or train_config.use_liger_kernel
                                  or model_kwargs.get('use_liger_kernel') or model_kwargs.get('kernels'))
    _npu_patch = str(enable_model_patch)
    _external = os.environ.get('SWIFT_ENABLE_NPU_MODEL_PATCH')
    if _external is not None and _external != _npu_patch:
        logger.warning(f'Overriding SWIFT_ENABLE_NPU_MODEL_PATCH={_external} with {_npu_patch} '
                       'based on the platform and selected model kernels.')
    os.environ['SWIFT_ENABLE_NPU_MODEL_PATCH'] = _npu_patch
    if npu_training:
        _apply_npu_patches()
        if distributed_config.mode == 'ray':
            publish_worker_setup_hook(f'{__name__}:_apply_npu_patches_in_worker')

    # Plugins must be registered before validation resolves their configured names.
    PluginRegistry.load_configured(plugin_config)
    if distributed_config.mode == 'ray':
        # Before Ray starts, so every worker inherits the hooks: families register their Auto* classes while
        # building the config on the driver, and a worker receiving the pickled config resolves them itself.
        from swift.dev.model.loader import MODEL_MAPPING
        for loader_cls in set(MODEL_MAPPING.values()):
            for target in loader_cls.worker_setup_hooks:
                publish_worker_setup_hook(target)
    if distributed_config.mode == 'remote':
        from swift.dev.builder.remote import detect_remote_backend
        detect_remote_backend(model_config, distributed_config)
    is_megatron = distributed_config.is_megatron
    _normalize_parallel_specs(train_config, distributed_config, tuner_config, rl_config, rollout_config, reward_config)
    # Resolve the trainer's card count here, on the driver: without a parallel_spec it falls back
    # to the visible devices, and a worker actor only ever sees its own card(s).
    distributed_config.world_size

    normalize_rl_type(rl_config)
    _derive_gradient_accumulation_steps(train_config, distributed_config, is_megatron)
    if training:
        _derive_learning_rate(train_config, tuner_config, rl_config)
    # Order matters: the eval schedule reads split_dataset_ratio after the val-dataset rule zeroed
    # it, and task_type must settle (rm -> seq_cls) before the per-token-loss default reads it.
    _derive_vit_gradient_checkpointing(train_config, tuner_config)
    _derive_packing(dataset_config, template_config)
    _derive_split_dataset_ratio(dataset_config)
    _derive_eval_schedule(train_config, dataset_config, checkpoint_config)
    _derive_save_schedule(train_config, checkpoint_config)
    _derive_streaming_dataloader_workers(dataset_config)
    _derive_bnb_compute_dtype(model_config, quantize_config)
    _derive_rl_task_type(model_config, rl_config)
    _derive_rl_beta(rl_config)
    _derive_rl_loss_scale(template_config, rl_config, rollout_config)
    _derive_rl_ref_model(model_config, tuner_config, rl_config)
    _derive_rl_teacher(model_config, tuner_config, rl_config)
    _derive_grpo_reward_defaults(rl_config)
    _derive_reward_rule_defaults(reward_config, rl_config)
    _derive_best_model_metric(train_config, rl_config)
    _normalize_recompute_granularity(distributed_config)
    _derive_lr_decay_style(train_config, is_megatron)
    _derive_virtual_pipeline(distributed_config, is_megatron)
    _derive_grad_accum_dtype(model_config, train_config, is_megatron)
    _derive_per_token_loss(model_config, train_config, rl_config, is_megatron)
    _derive_mtp(model_config, is_megatron, distributed_config)
    if rollout_config is not None:
        # Both entry points run this function (CLI and initialize_rl_devices); a derivation kept
        # only in the CLI path would be a no-op for recipes built in Python.
        _derive_async_mode(rollout_config)
        _derive_colocate_sleep_level(rollout_config)
        _derive_colocate_sampler_spec(distributed_config, rollout_config)
        _derive_sampler_parallel_spec(rollout_config)
        _derive_vllm_lora(rollout_config, tuner_config, model_config)
        _derive_sandbox_rewards(rollout_config, reward_config)


def process_and_validate_configs(
    configs: dict,
    *,
    add_version: Optional[bool] = None,
    create_output_dir: bool = True,
    resolve_model: bool = True,
    before_validate: Optional[Callable[[], None]] = None,
) -> None:
    """Process, validate, and initialize a parsed Config mapping."""
    from .distributed_config import DistributedConfig
    from .train_config import TrainConfig
    from .validate import validate_configs

    train_config = configs.get('train_config') or TrainConfig()
    distributed_config = configs.get('distributed_config') or DistributedConfig()
    process_configs(
        configs['model_config'],
        configs['template_config'],
        configs['dataset_config'],
        train_config,
        distributed_config,
        configs.get('checkpoint_config'),
        configs.get('tuner_config'),
        rl_config=configs.get('rl_config'),
        rollout_config=configs.get('rollout_config'),
        quantize_config=configs.get('quantize_config'),
        plugin_config=configs.get('plugin_config'),
        reward_config=configs.get('reward_config'),
        training='train_config' in configs,
    )
    if before_validate is not None:
        before_validate()
    validate_configs(
        configs['model_config'],
        configs['template_config'],
        configs['dataset_config'],
        train_config,
        distributed_config,
        configs.get('checkpoint_config'),
        configs.get('tuner_config'),
        configs.get('rl_config'),
        reward_config=configs.get('reward_config'),
        rollout_config=configs.get('rollout_config'),
        logging_config=configs.get('logging_config'),
        quantize_config=configs.get('quantize_config'),
        megatron_config=configs.get('megatron_config'),
        moe_config=configs.get('moe_config'),
        training='train_config' in configs,
    )
    rollout_config = configs.get('rollout_config')
    if rollout_config is not None:
        from .validate import validate_rollout_configs

        # ``async_mode`` and ``sleep_level`` were derived by process_configs above; validation only
        # reads them. The recipe path runs the same checks from initialize_rl_devices.
        validate_rollout_configs(rollout_config, configs.get('rl_config'))
    infer_config = configs.get('infer_config')
    if infer_config is not None:
        from .validate import validate_infer_config

        validate_infer_config(infer_config)
    convert_config = configs.get('convert_config')
    if convert_config is not None:
        from .validate import validate_convert_config

        validate_convert_config(convert_config)
    seed_config = configs.get('train_config') or configs.get('runtime_config')
    bootstrap_run(
        configs['model_config'],
        configs['checkpoint_config'],
        configs.get('dataset_config'),
        configs.get('tuner_config'),
        seed=getattr(seed_config, 'seed', None),
        add_version=add_version,
        create_output_dir=create_output_dir,
        resolve_model=resolve_model,
        remote_mode=configs.get('distributed_config', DistributedConfig()).mode == 'remote',
    )


def bootstrap_run(
    model_config: 'ModelConfig',
    checkpoint_config: 'CheckpointConfig',
    dataset_config: Optional['DatasetConfig'] = None,
    tuner_config: Optional['TunerConfig'] = None,
    *,
    seed: Optional[int] = None,
    add_version: Optional[bool] = None,
    create_output_dir: bool = True,
    resolve_model: bool = True,
    remote_mode: bool = False,
) -> None:
    """Apply CLI runtime side effects after processing and validation."""
    if seed is not None:
        from swift.dev.utils import seed_everything

        rank = max(int(os.environ.get('RANK', '-1')), 0)
        seed_everything(seed + rank)
    if dataset_config is not None and dataset_config.use_hf:
        os.environ['USE_HF'] = '1'
    _prepare_output_dir(
        checkpoint_config,
        add_version=add_version,
        create_output_dir=create_output_dir,
        remote_mode=remote_mode,
        dataset_config=dataset_config)
    _export_model_kwargs(model_config)
    _login_hub(dataset_config)
    if resolve_model and not remote_mode:
        # remote: ModelConfig.model names the SERVER-side served model and must survive verbatim;
        # the local tokenizer for dataset encode is resolved separately by load_model_processor.
        _resolve_model(model_config, dataset_config)
    _resolve_adapters(tuner_config, dataset_config)


def _prepare_output_dir(checkpoint_config: 'CheckpointConfig',
                        *,
                        add_version: Optional[bool],
                        create_output_dir: bool,
                        remote_mode: bool = False,
                        dataset_config: Optional['DatasetConfig'] = None) -> None:
    from swift.dev.utils import add_version_to_work_dir
    from swift.dev.utils.storage import is_remote_url

    # An oss:// / s3:// path is a URL, not a local path: never abspath'd (that would glue the
    # cwd onto it) nor makedirs'd (the store's prefixes appear on upload).
    if not is_remote_url(checkpoint_config.output_dir):
        checkpoint_config.output_dir = os.path.abspath(os.path.expanduser(checkpoint_config.output_dir))
    use_version = checkpoint_config.add_version if add_version is None else add_version
    if use_version:
        checkpoint_config.output_dir = add_version_to_work_dir(checkpoint_config.output_dir)
    if create_output_dir and not is_remote_url(checkpoint_config.output_dir):
        os.makedirs(checkpoint_config.output_dir, exist_ok=True)

    if checkpoint_config.resume_from_checkpoint:
        resume = checkpoint_config.resume_from_checkpoint
        # remote: the handle names a checkpoint in the SERVER's store, unreachable from this
        # filesystem; abspath/existence probes would corrupt or reject it -- the server resolves it.
        if not remote_mode:
            resume = _resolve_resume(resume, dataset_config)
        checkpoint_config.resume_from_checkpoint = resume


def _resolve_resume(resume: str, dataset_config: Optional['DatasetConfig']) -> str:
    """Resolve a local-run resume point: a filesystem path, an object-store URL, or a hub repo id.

    A checkpoint repo also carries optimizer/scheduler/rng state, so the download keeps EVERY file
    (the default auxiliary-file filter drops ``*.pt`` / ``*.pth``).
    """
    from swift.dev.utils.hub import safe_snapshot_download, split_hub_scheme
    from swift.dev.utils.storage import Storage, is_remote_url

    if is_remote_url(resume):
        if not Storage.from_url(resume).exists(resume):
            raise ValueError(f'resume_from_checkpoint does not exist: {resume}')
        return resume
    scheme_hf, bare = split_hub_scheme(resume)
    # A path shape is never a hub id: keep the caller's filesystem semantics (and its error) for
    # absolute paths, ./ ../ ~ prefixes and anything already on disk.
    if os.path.isabs(bare) or bare.startswith(('./', '../', '~')) or os.path.exists(bare):
        local = os.path.abspath(os.path.expanduser(bare))
        if not os.path.exists(local):
            raise ValueError(f'resume_from_checkpoint does not exist: {local}')
        return local
    use_hf = scheme_hf if scheme_hf is not None else (dataset_config.use_hf if dataset_config is not None else None)
    hub_token = dataset_config.hub_token if dataset_config is not None else None
    return safe_snapshot_download(bare, use_hf=use_hf, hub_token=hub_token, ignore_patterns=[])


def _export_model_kwargs(model_config: 'ModelConfig') -> None:
    for key, value in (model_config.model_kwargs or {}).items():
        os.environ[key.upper()] = str(value)


def _resolve_model(model_config: 'ModelConfig', dataset_config: Optional['DatasetConfig']) -> None:
    if not model_config.model:
        return
    from swift.dev.utils.hub import safe_snapshot_download, split_hub_scheme

    # `hf://` / `ms://` on --model picks the hub explicitly (like --dataset); the bare id is kept.
    scheme_hf, model_id = split_hub_scheme(model_config.model)
    use_hf = scheme_hf if scheme_hf is not None else (dataset_config.use_hf if dataset_config is not None else None)
    hub_token = dataset_config.hub_token if dataset_config is not None else None
    model_config.model = model_id
    # Preserve the user-passed id before overwriting with the local dir (args.json records the
    # portable id); the FIRST id wins -- it is the one actually typed by the user.
    model_config._model_id_or_path = getattr(model_config, '_model_id_or_path', None) or model_config.model
    model_config.model = safe_snapshot_download(
        model_config.model, revision=model_config.model_revision, use_hf=use_hf, hub_token=hub_token)


def split_served_name(adapter: str) -> tuple:
    """``name=path`` -> ``(name, path)``; a bare path/hub id -> ``(None, adapter)``.

    Splits only when the segment before ``=`` is a bare name, so a path containing ``=`` survives.
    """
    head, sep, tail = adapter.partition('=')
    if sep and head and '/' not in head and '\\' not in head:
        return head, tail
    return None, adapter


def _resolve_adapters(tuner_config: Optional['TunerConfig'], dataset_config: Optional['DatasetConfig']) -> None:
    if not has_adapter(tuner_config) or not tuner_config.adapters:
        return
    from swift.dev.utils.hub import safe_snapshot_download, split_hub_scheme

    default_hf = dataset_config.use_hf if dataset_config is not None else None
    hub_token = dataset_config.hub_token if dataset_config is not None else None
    resolved = []
    for adapter in tuner_config.adapters:
        # Resolve the path portion, then re-attach the served name so deploy's routing label survives.
        name, path = split_served_name(adapter)
        # `hf://` / `ms://` on an adapter path picks the hub explicitly; the default follows --use_hf.
        scheme_hf, path = split_hub_scheme(path)
        if path.startswith('twinkle://'):
            # A server-side checkpoint reference (e.g. a served LoRA the gateway applies via
            # adapter_uri): the serving endpoint resolves it, not a local/hub download.
            resolved.append(f'{name}={path}' if name else path)
            continue
        local = safe_snapshot_download(
            path, use_hf=scheme_hf if scheme_hf is not None else default_hf, hub_token=hub_token)
        resolved.append(f'{name}={local}' if name else local)
    tuner_config.adapters = resolved


def _login_hub(dataset_config: Optional['DatasetConfig']) -> None:
    if dataset_config is None or not dataset_config.hub_token:
        return
    from swift.dev.utils.hub import get_hub

    get_hub(dataset_config.use_hf).try_login(dataset_config.hub_token)


def _normalize_parallel_specs(*configs) -> None:
    """Spell every ``*parallel_spec`` in the DeviceMesh grammar: a bare card count becomes ``'dpN'``.

    ``4`` and ``'4'`` both name the pure data-parallel layout on 4 cards. A bool, a non-positive or a
    fractional count is refused rather than guessed at; a named layout is left to the DeviceMesh
    parser. Idempotent.
    """
    from .distributed_config import normalize_parallel_spec

    for config in configs:
        if config is None:
            continue
        for config_field in dataclasses.fields(config):
            if not config_field.name.endswith('parallel_spec'):
                continue
            setattr(config, config_field.name, normalize_parallel_spec(getattr(config, config_field.name)))


def _derive_gradient_accumulation_steps(train_config: 'TrainConfig', distributed_config: 'DistributedConfig',
                                        is_megatron: bool) -> None:
    """Derive gradient accumulation from Megatron's global batch size."""
    if train_config.global_batch_size is None:
        return
    if not is_megatron:
        raise ValueError('global_batch_size is a Megatron-only derived setting. Use '
                         'gradient_accumulation_steps with the transformers backend.')

    world_size = distributed_config.world_size or 1
    # A parallel_spec is the whole layout (the bare size knobs are ignored); read the widths the
    # same way the mesh is built with.
    axes = distributed_config.parallel_axes
    tp, pp, cp = (int(axes.get(axis, 1)) for axis in ('tp_size', 'pp_size', 'cp_size'))
    model_parallel_size = tp * pp * cp
    if model_parallel_size < 1 or world_size % model_parallel_size:
        raise ValueError(
            f'world_size={world_size} must be divisible by tp*pp*cp={model_parallel_size} (tp={tp}, pp={pp}, cp={cp}).')
    data_parallel_size = world_size // model_parallel_size
    micro_batch_size = train_config.per_device_train_batch_size
    denominator = micro_batch_size * data_parallel_size
    if train_config.global_batch_size % denominator:
        raise ValueError(f'global_batch_size={train_config.global_batch_size} must be divisible by '
                         f'micro_batch_size*data_parallel_size={denominator}.')
    derived = train_config.global_batch_size // denominator
    explicit = 'gradient_accumulation_steps' in getattr(train_config, '_explicit_fields', set())
    default = next(f.default for f in dataclasses.fields(train_config) if f.name == 'gradient_accumulation_steps')
    if (explicit or train_config.gradient_accumulation_steps
            != default) and train_config.gradient_accumulation_steps != derived:
        raise ValueError(f'gradient_accumulation_steps={train_config.gradient_accumulation_steps} conflicts with '
                         f'global_batch_size={train_config.global_batch_size}, which derives {derived}.')
    train_config.gradient_accumulation_steps = derived


def _derive_lr_decay_style(train_config: 'TrainConfig', is_megatron: bool) -> None:
    """Make `lr_decay_style` the single value the Megatron scheduler reads.

    An explicit style stands, else it is derived from `lr_scheduler` ('WSD' has no equivalent).
    """
    if not is_megatron:
        return
    explicit = getattr(train_config, '_explicit_fields', set())
    defaults = {f.name: f.default for f in dataclasses.fields(train_config)}
    style_explicit = 'lr_decay_style' in explicit or train_config.lr_decay_style != defaults['lr_decay_style']
    scheduler_explicit = 'lr_scheduler' in explicit or train_config.lr_scheduler != defaults['lr_scheduler']
    derived = _try_megatron_decay_style(train_config.lr_scheduler)

    if style_explicit:
        if scheduler_explicit and derived is not None and derived != train_config.lr_decay_style:
            raise ValueError(f'lr_decay_style={train_config.lr_decay_style!r} conflicts with '
                             f'lr_scheduler={train_config.lr_scheduler!r}, which maps to {derived!r}. '
                             'Use one spelling or select equivalent schedules.')
        return
    if derived is not None:
        train_config.lr_decay_style = derived


def _try_megatron_decay_style(lr_scheduler: str) -> Optional[str]:
    """The Megatron style for an `lr_scheduler`, or None when there is no mapping.

    Errors are swallowed only here: the fast-fail report belongs to the scheduler build site.
    """
    from swift.dev.utils.naming import resolve_megatron_decay_style

    try:
        return resolve_megatron_decay_style(lr_scheduler)
    except Exception:
        return None


def _derive_virtual_pipeline(distributed_config: 'DistributedConfig', is_megatron: bool) -> None:
    """Resolve the virtual-pipeline width, and the two overlaps that only exist when it is set.

    A layout implies the stage count; 1 normalises to None.
    """
    if not is_megatron:
        return
    if distributed_config.pipeline_model_parallel_layout is not None:
        num_stages = _layout_num_stages(distributed_config.pipeline_model_parallel_layout)
        if num_stages is not None:
            pp = int(distributed_config.parallel_axes.get('pp_size', 1))
            if num_stages % pp:
                raise ValueError(
                    f'pipeline_model_parallel_layout describes {num_stages} stages, which is not divisible by '
                    f'pipeline_model_parallel_size={pp}. Each pipeline rank has to hold a whole number of '
                    'virtual stages.')
            distributed_config.virtual_pipeline_model_parallel_size = num_stages // pp
    if distributed_config.virtual_pipeline_model_parallel_size == 1:
        distributed_config.virtual_pipeline_model_parallel_size = None
    if distributed_config.virtual_pipeline_model_parallel_size is None:
        distributed_config.overlap_p2p_comm = False
        distributed_config.align_param_gather = False
    if distributed_config.batch_p2p_comm is None:
        # Batching the pair and overlapping them are alternatives.
        distributed_config.batch_p2p_comm = not distributed_config.overlap_p2p_comm


def _layout_num_stages(layout: str) -> Optional[int]:
    """Stage count encoded in a pipeline layout string, or None when megatron cannot be asked.

    None on ImportError keeps a config-only test / dry run going; Megatron validates at build time.
    """
    try:
        from megatron.core.transformer.pipeline_parallel_layer_layout import PipelineParallelLayerLayout
    except ImportError:
        return None
    return PipelineParallelLayerLayout.get_num_stages_from_str(layout)


def _derive_grad_accum_dtype(model_config: 'ModelConfig', train_config: 'TrainConfig', is_megatron: bool) -> None:
    """Accumulate gradients in fp32 when training in bf16 and keeping fp32 master gradients.

    A bf16 reduction would round every accumulation. Only ever turns it on.
    """
    explicit = getattr(train_config, '_explicit_fields', set())
    if (not is_megatron or train_config.accumulate_allreduce_grads_in_fp32
            or 'accumulate_allreduce_grads_in_fp32' in explicit):
        return
    dtype = model_config.torch_dtype or 'bfloat16'
    if dtype == 'bfloat16' and train_config.main_grads_dtype == 'fp32':
        train_config.accumulate_allreduce_grads_in_fp32 = True


def _derive_per_token_loss(model_config: 'ModelConfig', train_config: 'TrainConfig', rl_config: Optional['RLConfig'],
                           is_megatron: bool) -> None:
    """Average the loss per token for plain causal-LM training, per batch otherwise; only fills None."""
    if not is_megatron or train_config.calculate_per_token_loss is not None:
        return
    is_causal_lm = model_config.task_type in (None, 'causal_lm')
    is_rl = rl_config is not None and getattr(rl_config, 'rl_type', None) is not None
    train_config.calculate_per_token_loss = is_causal_lm and not is_rl


def _derive_mtp(model_config: 'ModelConfig',
                is_megatron: bool,
                distributed_config: 'DistributedConfig') -> None:
    """Settle MTP depth once here so the bridge config only ever sees a concrete int or None.

    v4 spells "disabled" as 0 and "detect from the checkpoint" as 'auto'; mcore-bridge's ModelConfig
    rejects both, so they are normalized at this boundary rather than at every call site.
    """
    num_layers = model_config.mtp_num_layers
    if isinstance(num_layers, str) and num_layers != 'auto':
        # The CLI collects this int|str option as a string (see parser._patch_type_hints).
        try:
            num_layers = int(num_layers)
        except ValueError:
            raise ValueError("`mtp_num_layers` must be an integer or 'auto'.") from None
    if num_layers == 0:
        num_layers = None
    if num_layers == 'auto':
        num_layers = None
        if is_megatron and distributed_config.bridge_backend == 'megatron-bridge':
            logger.warning("mtp_num_layers='auto' is not supported with bridge_backend='megatron-bridge'; "
                           'MTP is disabled.')
        elif is_megatron:
            # Keep the sentinel: detecting the depth reads the checkpoint, which belongs after the model
            # directory is resolved, not in config processing (v4 resolves it in get_mcore_model_config).
            num_layers = 'auto'
    model_config.mtp_num_layers = num_layers
    if num_layers is None:
        # No MTP block means the factor scales nothing; validate_configs refuses the pair.
        model_config.mtp_loss_scaling_factor = None


def resolve_mtp_auto(model_config: 'ModelConfig') -> None:
    """Settle ``mtp_num_layers='auto'`` from the checkpoint once its directory is local.

    Config processing must not reach the hub, and a served id is only probeable on the backend, so an
    unresolvable model degrades loudly here instead of downloading or silently dropping MTP.
    """
    if model_config.mtp_num_layers != 'auto':
        return
    model_dir = model_config.model
    num_layers = None
    if not model_dir or not os.path.isdir(model_dir):
        logger.warning(f"mtp_num_layers='auto' needs a resolved local checkpoint directory, but --model is "
                       f'{model_dir!r} (a served id, or an id the client never resolves). MTP is disabled; '
                       'pass --mtp_num_layers to set the depth explicitly.')
    else:
        from mcore_bridge.model import get_mcore_model_type, get_model_meta, resolve_mtp_config
        from transformers import AutoConfig
        try:
            # None means "keep the family declaration"; passing it through reaches transformers'
            # interactive confirmation and EOFs in a batch run.
            hf_config = AutoConfig.from_pretrained(
                model_dir,
                trust_remote_code=True if model_config.trust_remote_code is None else model_config.trust_remote_code)
            mcore_type = get_mcore_model_type(hf_config.model_type)
            model_meta = get_model_meta(mcore_type) if mcore_type else None
            if model_meta is None:
                logger.warning(f'mtp_num_layers=auto: no mcore model meta for {hf_config.model_type!r}, '
                               'so MTP depth cannot be detected and no MTP block is built.')
            else:
                num_layers, _ = resolve_mtp_config(model_meta, hf_config, model_dir, 'auto',
                                                   model_config.mtp_shared_weights)
        except Exception as exc:  # noqa: BLE001 - checkpoint read is a boundary; degrade loudly, never silently
            logger.warning(f"mtp_num_layers='auto' could not read the checkpoint at {model_dir!r} ({exc}). "
                           'MTP is disabled; pass --mtp_num_layers to set the depth explicitly.')
    model_config.mtp_num_layers = num_layers
    if num_layers is None:
        model_config.mtp_loss_scaling_factor = None


def _derive_vit_gradient_checkpointing(train_config: 'TrainConfig', tuner_config: Optional['TunerConfig']) -> None:
    """Follow the LLM tower's gradient checkpointing."""
    if train_config.vit_gradient_checkpointing is not None:
        return
    if train_config.gradient_checkpointing is None:
        return
    train_config.vit_gradient_checkpointing = train_config.gradient_checkpointing


def _derive_learning_rate(train_config: 'TrainConfig', tuner_config: Optional['TunerConfig'],
                          rl_config: Optional['RLConfig']) -> None:
    """Fill the learning rate the user left alone with the one its tuner and family train well at.

    Full-parameter training takes 1e-5, an RL run (any ``swift rl`` type) 1e-6; an adapter (LoRA,
    trainable tokens) takes ten times the full-parameter rate of its family. Only a rate nobody wrote
    is filled: an explicit one, even one equal to a default, stands. Idempotent.
    """
    from .validate import _changed_fields

    if 'learning_rate' in _changed_fields(train_config):
        return
    family = 'RL' if rl_config is not None else 'SFT'
    rate = 1e-6 if rl_config is not None else 1e-5
    if has_adapter(tuner_config):
        # An adapter trains a decade up. Name that rate instead of multiplying: 1e-6 * 10 is
        # 9.999999999999999e-06 in binary floating point, which is neither the 1e-5 the rule promises
        # nor a value any caller can compare against.
        rate = 1e-5 if rl_config is not None else 1e-4
        family = f'{family} with an adapter'
    train_config.learning_rate = rate
    logger.info(f'Setting learning_rate={rate:g}, the default for {family} training. Pass --learning_rate to '
                'override it.')


def _derive_packing(dataset_config: 'DatasetConfig', template_config: 'TemplateConfig') -> None:
    """Enable the padding-free representation required by packing and derive its default length."""
    if not dataset_config.packing:
        return
    if not template_config.padding_free:
        logger.info('Setting padding_free=True because packing is enabled.')
        template_config.padding_free = True
    if dataset_config.packing_length is None and template_config.max_length is not None:
        dataset_config.packing_length = template_config.max_length


def _derive_split_dataset_ratio(dataset_config: 'DatasetConfig') -> None:
    """Stop carving a validation split off the train set once a real one is available.

    Only lowers the ratio to 0, never raises it.
    """
    if dataset_config.split_dataset_ratio <= 0:
        return
    has_val = bool(dataset_config.val_dataset) or bool(dataset_config.cached_val_dataset)
    if has_val or dataset_config.streaming:
        reason = 'a val_dataset is set' if has_val else 'streaming is enabled'
        logger.info('Setting split_dataset_ratio=0.0 because %s.', reason)
        dataset_config.split_dataset_ratio = 0.0


def _derive_eval_schedule(train_config: 'TrainConfig', dataset_config: 'DatasetConfig',
                          checkpoint_config: Optional['CheckpointConfig']) -> None:
    """Make the evaluation cadence follow the save cadence; no eval data forces 'no'.

    eval_steps inherits save_steps; the free-string strategy is lowercased here once so every
    consumer compares it as settled.
    """
    if train_config.eval_strategy is not None:
        train_config.eval_strategy = train_config.eval_strategy.lower()
        # 'best' is a SAVE trigger, not an eval cadence: evaluate on the step interval instead.
        if train_config.eval_strategy == 'best':
            train_config.eval_strategy = 'steps'
    if train_config.predict_with_generate:
        has_eval_data = bool(train_config.eval_dataset)
    else:
        has_eval_data = (
            bool(dataset_config.val_dataset) or bool(dataset_config.cached_val_dataset)
            or (bool(dataset_config.dataset) and dataset_config.split_dataset_ratio > 0))
    if not has_eval_data:
        train_config.eval_strategy = 'no'
    elif checkpoint_config is not None and train_config.eval_strategy is None:
        # 'best' saves on eval improvement, so its eval cadence follows the steps rule below
        # (eval_steps inherits save_steps); the other strategies mirror themselves.
        train_config.eval_strategy = ('steps'
                                      if checkpoint_config.save_strategy == 'best' else checkpoint_config.save_strategy)
        if train_config.eval_strategy == 'no':
            logger.info("Setting eval_strategy='no' because save_strategy='no' (the eval cadence inherits the save "
                        'cadence). Pass --eval_strategy steps with --eval_steps to evaluate without saving.')
    if train_config.eval_strategy == 'no':
        train_config.eval_steps = None
        if dataset_config.split_dataset_ratio > 0:
            logger.info('Setting split_dataset_ratio=0.0 because eval_strategy is "no".')
            dataset_config.split_dataset_ratio = 0.0
        return
    if checkpoint_config is None:
        return
    if train_config.eval_strategy == 'steps' and train_config.eval_steps is None:
        train_config.eval_steps = checkpoint_config.save_steps


def _derive_save_schedule(train_config: 'TrainConfig', checkpoint_config: Optional['CheckpointConfig']) -> None:
    """Non-steps strategies replace the interval cadence, so no step interval remains.

    Runs AFTER _derive_eval_schedule: under 'best' the interval was already inherited into
    eval_steps (the eval cadence), and epoch/no/best saves fire from the epoch boundary, never,
    or an eval improvement respectively -- none reads save_steps. The online loops read the
    field raw, so the nulling must happen here in the shared layer, not in the offline-only
    resolve_step_intervals.
    """
    if checkpoint_config is None or checkpoint_config.save_strategy == 'steps':
        return
    # metric_for_best_model stays None here on purpose: _derive_best_model_metric fills the key the eval
    # actually publishes (eval_loss / rouge-l / reward); a bare 'loss' would shadow it and never match.
    from .validate import _changed_fields

    # An explicit --save_steps is dead under epoch/no, and under best when the eval cadence was
    # set explicitly (eval_steps then wins over the inheritance). Say so before dropping it.
    dead = checkpoint_config.save_strategy in ('epoch', 'no') or (checkpoint_config.save_strategy == 'best'
                                                                  and 'eval_steps' in _changed_fields(train_config))
    if dead and checkpoint_config.save_steps is not None and 'save_steps' in _changed_fields(checkpoint_config):
        logger.warning(f'save_strategy={checkpoint_config.save_strategy} does not save on a step interval; '
                       f'the explicit --save_steps {checkpoint_config.save_steps} is ignored.')
    checkpoint_config.save_steps = None


def _derive_streaming_dataloader_workers(dataset_config: 'DatasetConfig') -> None:
    """Read a streaming dataset from a single worker; only lowers.

    An IterableDataset has no random access; several workers duplicate or race.
    """
    if not dataset_config.streaming:
        return
    if dataset_config.dataloader_num_workers is not None and dataset_config.dataloader_num_workers > 1:
        logger.info('Setting dataloader_num_workers=1 because the dataset is streaming.')
        dataset_config.dataloader_num_workers = 1


# torch_dtype -> the fp compute dtype bitsandbytes should dequantize its 4-bit weights into. fp16 and
# fp32 both compute in fp32 (a 4-bit path gains nothing from an fp16 accumulate and loses range).
_BNB_COMPUTE_DTYPE = {'float16': 'float32', 'float32': 'float32', 'bfloat16': 'bfloat16'}


def _derive_bnb_compute_dtype(model_config: 'ModelConfig', quantize_config: Optional['QuantizeConfig']) -> None:
    """Default the bnb 4-bit compute dtype from the model's torch_dtype.

    When unset it tracks the model's dtype, so a bf16 run does not compute in fp32.
    """
    if quantize_config is None or quantize_config.bnb_4bit_compute_dtype is not None:
        return
    derived = _BNB_COMPUTE_DTYPE.get(model_config.torch_dtype)
    if derived is not None:
        quantize_config.bnb_4bit_compute_dtype = derived


def _derive_async_mode(rollout_config: 'RolloutConfig') -> None:
    """Fold the legacy ``async_generate`` bool into ``async_mode`` (the one source of truth).

    True meant a one-batch lookahead (successor 'one_step_off'); an explicit async_mode wins. Idempotent.
    """
    if rollout_config.async_generate and rollout_config.async_mode == 'none':
        rollout_config.async_mode = 'one_step_off'


def _derive_sandbox_rewards(rollout_config: 'RolloutConfig', reward_config: Optional['RewardConfig']) -> None:
    """Map the legacy ``sandbox_rewards`` bool spellings onto the served slot service-name list.

    ``['true']`` (the old ``--sandbox_rewards true``) serves every --orm model slot (named by adapter
    directory basename, or model id for a bare RM); ``['false']`` serves nothing. A real name list is
    left to validate's subset check. Idempotent.
    """
    names = rollout_config.sandbox_rewards
    if isinstance(names, bool):
        names = ['true'] if names else None
    if not names:
        rollout_config.sandbox_rewards = None
        return
    lowered = [str(name).lower() for name in names]
    if lowered == ['false']:
        rollout_config.sandbox_rewards = None
        return
    if lowered == ['true']:
        from swift.dev.reward.scorer import channel_service_names

        orm = list(reward_config.orm) if reward_config is not None else []
        adapters = reward_config.orm_adapters if reward_config is not None else None
        service_names = channel_service_names(orm, adapters, channel='orm')
        if not service_names:
            raise ValueError('sandbox_rewards=true serves the reward models of --orm to the sandbox, but --orm '
                             'names none: add a reward model id (with --orm_adapters for its adapter), or leave '
                             'sandbox_rewards off.')
        rollout_config.sandbox_rewards = service_names


def _derive_colocate_sleep_level(rollout_config: 'RolloutConfig') -> None:
    """Colocate shares one device, so the engine must sleep unless the caller explicitly said not to.

    ``sleep_level`` defaults to 0 (engine resident), only viable when the sampler owns its GPUs;
    under ``sampler_mode='colocate'`` default it to 1 so the engine sleeps while the trainer holds
    the shared GPUs. An EXPLICIT sleep_level -- including 0 -- is left alone. Idempotent.
    """
    if rollout_config.sampler_mode != 'colocate':
        return
    from .validate import _changed_fields

    if 'sleep_level' in _changed_fields(rollout_config):
        return
    rollout_config.sleep_level = 1


# The sampler is the one GPU role laid out through its engine's own knobs rather than a DeviceMesh
# spec; these tables let --sampler_parallel_spec name the layout in the same grammar as every
# other role, and land on whichever engine rollout_sampler selected.
_SAMPLER_SPEC_AXES = (('tp', 'tp_size'), ('pp', 'pp_size'), ('dp', 'dp_size'))
_SAMPLER_ENGINE_FIELDS = {
    'vllm': {
        'tp': 'vllm_tensor_parallel_size',
        'pp': 'vllm_pipeline_parallel_size',
        'dp': 'vllm_data_parallel_size'
    },
    'sglang': {
        'tp': 'sglang_tp_size',
        'pp': 'sglang_pp_size',
        'dp': 'sglang_dp_size'
    },
}


def _derive_colocate_sampler_spec(distributed_config: 'DistributedConfig', rollout_config: 'RolloutConfig') -> None:
    """Under colocate the sampler shares the trainer's cards: with no layout of its own it takes all
    of them, one replica per card.

    A layout of its own -- ``sampler_parallel_spec`` or an explicitly set engine width knob -- is
    left alone, and so is every non-manual ``resource_mode``, whose estimator owns the layout.
    Idempotent. Only the axes the sampler engine has (tp/pp/dp) are inherited: the trainer's
    cp/ep/etp/vpp/sp describe sharding inside the model, which the sampler engine has no such
    dimension for.
    """
    if (rollout_config.sampler_mode != 'colocate' or rollout_config.resource_mode != 'manual'
            or rollout_config.sampler_parallel_spec is not None):
        return
    from .validate import _changed_fields

    engine_fields = _SAMPLER_ENGINE_FIELDS.get(rollout_config.rollout_sampler)
    if engine_fields is None:
        # An engine that cannot back a rollout is refused by validation, which names the reason.
        return
    if set(engine_fields.values()) & set(_changed_fields(rollout_config)):
        return
    if distributed_config.world_size is None:
        return
    from twinkle import DeviceMesh

    axes = DeviceMesh.parse_spec(distributed_config.replica_spec)
    spec = ''.join(f'{axis}{axes[kwarg]}' for axis, kwarg in _SAMPLER_SPEC_AXES if kwarg in axes)
    rollout_config.sampler_parallel_spec = spec or f'dp{distributed_config.world_size}'


def _derive_vllm_lora(rollout_config: 'RolloutConfig', tuner_config: Optional[Any],
                      model_config: 'ModelConfig') -> None:
    """Size vLLM's LoRA slots when the engine owns the adapter.

    Two paths reach that state: ``enable_lora: true`` in ``--vllm_engine_kwargs`` (the standalone
    ``--vllm_enable_lora`` flag is retired), and an online-RL policy that publishes its in-process
    adapter over the weight-sync channel. Both need the slot count and max rank before the first
    request, so they are normalized here once; an explicit engine arg always wins.
    """
    kwargs = rollout_config.vllm_engine_kwargs
    from swift.dev.builder.sampler import fused_expert_lora_rank, supports_synced_lora
    synced = supports_synced_lora(rollout_config.rollout_sampler, tuner_config)
    if not kwargs.get('enable_lora') and not synced:
        return
    if tuner_config is None or getattr(tuner_config, 'tuner', None) != 'lora':
        raise ValueError('vllm_engine_kwargs.enable_lora needs a LoRA tuner (--tuner lora): the engine hosts '
                         'the trained adapter and a full-parameter run has none to load.')
    if kwargs.get('max_loras') is None:
        kwargs['max_loras'] = 1
    if kwargs.get('max_lora_rank') is None:
        base = int(tuner_config.lora_rank)
        required = fused_expert_lora_rank(model_config, tuner_config.target_modules, base)
        if required > base:
            logger.warning(f'vllm max_lora_rank {base} -> {required}: peft mounts the fused expert projection '
                           'at r * fused branches, and the engine reserves the largest rank the adapter carries. '
                           'Name max_lora_rank in --vllm_engine_kwargs to override.')
        kwargs['max_lora_rank'] = required


def _derive_sampler_parallel_spec(rollout_config: 'RolloutConfig') -> None:
    """Split ``sampler_parallel_spec`` into the selected engine's own tp/pp/dp knobs.

    A training-only axis (cp/ep/...) or the ``sp`` flag is refused: the sampler engine has no such
    dimension, and silently dropping it would hide a typo. An engine knob the user set to a
    DIFFERENT value is a conflict; one left at its default is overwritten. Idempotent: the
    explicit-field set does not grow on a second run, so the overwritten knobs never trip the
    conflict check.
    """
    spec = rollout_config.sampler_parallel_spec
    if spec is None:
        return
    from twinkle import DeviceMesh

    from .validate import _changed_fields

    axes = DeviceMesh.parse_spec(spec)
    supported = {kwarg for _, kwarg in _SAMPLER_SPEC_AXES}
    rejected = sorted(key for key in axes if key not in supported)
    if rejected:
        raise ValueError(
            f'sampler_parallel_spec={spec!r}: the sampler engine has no {rejected} axis; only tp/pp/dp apply.')
    fields = _SAMPLER_ENGINE_FIELDS.get(rollout_config.rollout_sampler)
    if fields is None:
        # An engine that cannot back a rollout is refused by validation, which names the reason.
        return
    changed = set(_changed_fields(rollout_config))
    for axis, kwarg in _SAMPLER_SPEC_AXES:
        if kwarg not in axes:
            continue
        name = fields[axis]
        current = getattr(rollout_config, name)
        if name in changed and current != axes[kwarg]:
            raise ValueError(f'sampler_parallel_spec={spec!r} and --{name}={current} specify different sampler '
                             f'{axis.upper()} values. Keep one spelling.')
        setattr(rollout_config, name, axes[kwarg])


def sampler_engine_parallel(distributed_config: 'DistributedConfig', rollout_config: Optional['RolloutConfig'],
                            backend: str) -> Tuple[int, int, Optional[int]]:
    """The sampler's ``(tensor, pipeline, replicas)`` widths where the sampler IS the run (infer / eval / deploy).

    ``parallel_spec`` is the sampler's layout there: its tp and pp axes are the engine's width, its dp axis
    the replica count. The engine's own width knobs (``vllm_tensor_parallel_size``, ...) spell the same
    widths one size at a time; a knob set to a DIFFERENT value than the layout is a conflict, one left
    alone is filled from the layout. The replica count is ``None`` when nothing names it: every card
    then holds one replica. A written replica count has to span the run's cards exactly. The
    transformers sampler has no tensor parallelism, so only ``dp`` applies.
    """
    from twinkle import DeviceMesh

    from .validate import _changed_fields

    if backend == 'pt':
        backend = 'transformers'
    if backend in ('no', 'openai'):
        # No engine is built, so no layout of its own to resolve or refuse.
        return 1, 1, None
    spec = distributed_config.parallel_spec
    axes = DeviceMesh.parse_spec(spec) if spec else {}
    fields = _SAMPLER_ENGINE_FIELDS.get(backend)
    supported = {'tp_size', 'pp_size', 'dp_size'} if fields is not None else {'dp_size'}
    rejected = sorted(set(axes) - supported)
    if rejected:
        raise ValueError(f'--parallel_spec {spec!r}: the {backend} sampler has no {rejected} axis; only '
                         f'{sorted(supported)} apply.')
    if fields is None:
        return 1, 1, int(axes['dp_size']) if 'dp_size' in axes else None
    from .rollout_config import RolloutConfig

    rollout_config = rollout_config or RolloutConfig()
    changed = set(_changed_fields(rollout_config))
    widths = []
    for axis, name in zip(('tp_size', 'pp_size', 'dp_size'), fields.values()):
        value = int(getattr(rollout_config, name) or 1)
        if axis in axes:
            if name in changed and value != axes[axis]:
                raise ValueError(f'--parallel_spec {spec!r} and --{name}={value} describe different sampler '
                                 'layouts. Keep one spelling, or pass the same width.')
            value = int(axes[axis])
        widths.append(value)
    tp, pp, dp = widths
    # A replica count is only "written" by the dp axis or by an explicitly set size knob: the dp
    # knob's default of 1 is no statement and every card gets a replica.
    dp_named = 'dp_size' in axes or fields['dp'] in changed
    if not dp_named:
        return tp, pp, None
    cards = distributed_config.world_size
    if cards is not None and cards != dp * tp * pp:
        layout = f'--parallel_spec {spec!r}' if spec else f'--{fields["dp"]}={dp}'
        raise ValueError(f'{layout} names {dp} sampler replicas of tp*pp={tp * pp} cards ({dp * tp * pp} cards), '
                         f'but the run has {cards} cards. A layout spans every card: match the sizes to the '
                         'card count, or write the layout as one --parallel_spec.')
    return tp, pp, dp


def _derive_rl_task_type(model_config: 'ModelConfig', rl_config: Optional['RLConfig']) -> None:
    """A reward model is a single-logit sequence classifier.

    `rl_type=rm` trains a seq_cls head with num_labels=1; only fills in defaults.
    """
    if rl_config is None or getattr(rl_config, 'rl_type', None) != 'rm':
        return
    if model_config.task_type is None:
        model_config.task_type = 'seq_cls'
    if model_config.num_labels is None:
        model_config.num_labels = 1


# rl_type -> its default `beta` (KL / deviation-from-reference weight). rft is plain
# rejection-sampling SFT, so it takes 0.
_RL_BETA_DEFAULTS = {'grpo': 0.04, 'gkd': 0.5, 'simpo': 2.0, 'rft': 0.0}


def _derive_rl_beta(rl_config: Optional['RLConfig']) -> None:
    """Fill the reference-deviation weight with the chosen algorithm's default.

    Only fills None (`--beta 0` preserved).
    """
    if rl_config is None or rl_config.beta is not None:
        return
    family = 'grpo' if rl_config.rl_type == 'real' else rl_config.rl_type
    rl_config.beta = _RL_BETA_DEFAULTS.get(family, 0.1)


def _derive_rl_loss_scale(template_config: 'TemplateConfig',
                          rl_config: Optional['RLConfig'],
                          rollout_config: Optional['RolloutConfig'] = None) -> None:
    """Default the loss-mask strategy: 'last_round' everywhere except GRPO/PPO multi-turn
    (-> 'default'); the two coincide on single-turn data."""
    if rl_config is None or getattr(rl_config, 'rl_type', None) is None:
        return
    if 'loss_scale' in getattr(template_config, '_explicit_fields', set()):
        return
    # GRPO and PPO multi-turn both train every assistant turn ('default'); single-turn (and the other
    # scalar algorithms) train the last round only. The two coincide on single-turn data.
    if rl_config.rl_type in POLICY_RL_TYPES and rollout_config is not None and rollout_config.max_turns is not None:
        template_config.loss_scale = 'default'
    else:
        template_config.loss_scale = 'last_round'


def _derive_rl_ref_model(model_config: 'ModelConfig', tuner_config: Optional['TunerConfig'],
                         rl_config: Optional['RLConfig']) -> None:
    """Point the reference model at the policy model when the algorithm needs one and none was given.

    RL_TYPES_USING_REF_MODEL default ref_model to `model`; the beta=0 algorithms need none then.
    """
    if rl_config is None:
        return
    if isinstance(rl_config.ref_adapters, str):
        rl_config.ref_adapters = [rl_config.ref_adapters]
    rl_type = getattr(rl_config, 'rl_type', None)
    tuner = getattr(tuner_config, 'tuner', 'full') if tuner_config is not None else 'full'
    if rl_type in RL_TYPES_DROPPING_REF_AT_BETA_ZERO and rl_config.beta == 0.0:
        rl_config.ref_model = None
    elif rl_type in RL_TYPES_USING_REF_MODEL and (tuner == 'full' or rl_config.ref_adapters):
        rl_config.ref_model = rl_config.ref_model or model_config.model
        rl_config.ref_model_type = rl_config.ref_model_type or model_config.model_type
        rl_config.ref_model_revision = rl_config.ref_model_revision or model_config.model_revision
    if (getattr(rl_config, 'sync_ref_model', False) and rl_type in POLICY_RL_TYPES and tuner != 'full'
            and not rl_config.ref_adapters and not rl_config.ref_model):
        # A LoRA run's default reference is the policy actor (disable_adapter), but sync_ref_model
        # suppresses that lane -- neither EMA nor KL anchor would exist. Fail loudly instead.
        raise ValueError('sync_ref_model on a LoRA run needs an explicit --ref_model (or --ref_adapters) for a '
                         'separate frozen reference: without one, the in-actor disable_adapter reference is '
                         'suppressed and neither the EMA sync nor the KL anchor would happen. Pass one, or drop '
                         '--sync_ref_model.')


def _derive_rl_teacher(model_config: 'ModelConfig', tuner_config: Optional['TunerConfig'],
                       rl_config: Optional['RLConfig']) -> None:
    """Resolve self-distillation defaults without loading a teacher."""
    if rl_config is None:
        return
    if isinstance(rl_config.teacher_adapters, str):
        rl_config.teacher_adapters = [rl_config.teacher_adapters]
    for field in ('teacher_model', ):
        value = getattr(rl_config, field)
        if isinstance(value, str):
            setattr(rl_config, field, [value])
    # Only LoRA can score a fixed base view through the live policy; full tuning needs a frozen copy.
    if (len(rl_config.teacher_model or []) == 1 and rl_config.teacher_model[0] == model_config.model
            and not rl_config.teacher_adapters and has_adapter(tuner_config)):
        rl_config._teacher_dynamic_self = True
        rl_config._teacher_use_disable_adapter = True
        rl_config.teacher_model = None


def _derive_grpo_reward_defaults(rl_config: Optional['RLConfig']) -> None:
    """Choose the reward-normalisation defaults that match the GRPO advantage estimator; only fills None."""
    if rl_config is None or rl_config.rl_type not in POLICY_RL_TYPES:
        return
    normalize_rl_type(rl_config)
    estimator = rl_config.advantage_estimator
    if rl_config.kl_in_reward is None:
        rl_config.kl_in_reward = estimator in ('rloo', 'reinforce_plus_plus', 'reinforce_plus_plus_baseline')
    if rl_config.scale_rewards is None:
        rl_config.scale_rewards = {
            'grpo': 'group',
            'rloo': 'none',
            'reinforce_plus_plus': 'batch',
            'reinforce_plus_plus_baseline': 'batch',
            'remax': 'none',
            'opo': 'none',
            'gpg': 'none',
            'grpo_passk': 'group',
        }.get(estimator)


def _derive_reward_rule_defaults(reward_config: Optional['RewardConfig'], rl_config: Optional['RLConfig']) -> None:
    """Backfill rule-reward defaults: ``cosine_max_len`` and ``soft_max_length`` default to
    ``max_completion_length``; the soft overlong reward still requires an explicit
    ``soft_cache_length``."""
    if reward_config is None or rl_config is None:
        return
    if 'cosine' in reward_config.orm and reward_config.cosine_max_len is None:
        reward_config.cosine_max_len = rl_config.max_completion_length
    if 'soft_overlong' in reward_config.orm:
        if reward_config.soft_cache_length is None:
            raise ValueError('The soft_cache_length must be set when using the soft_overlong reward.')
        if reward_config.soft_max_length is None:
            reward_config.soft_max_length = rl_config.max_completion_length


def _derive_best_model_metric(train_config: 'TrainConfig', rl_config: Optional['RLConfig']) -> None:
    """Pick the metric that selects the best checkpoint, and which direction counts as better.

    GRPO -> reward, generation -> ROUGE, else eval_loss; PPO stays unset. The supervised eval loop
    publishes ``eval_``-prefixed keys, so the val-loss default is ``eval_loss`` (bare ``loss``
    never matches and would silently disable best-model tracking).
    """
    rl_type = getattr(rl_config, 'rl_type', None) if rl_config is not None else None
    if train_config.metric_for_best_model is None:
        if rl_type in POLICY_RL_TYPES - {'ppo'}:
            train_config.metric_for_best_model = 'reward'
        elif rl_type != 'ppo':
            train_config.metric_for_best_model = 'rouge-l' if train_config.predict_with_generate else 'eval_loss'
    if train_config.greater_is_better is None and train_config.metric_for_best_model is not None:
        train_config.greater_is_better = 'loss' not in train_config.metric_for_best_model


def _normalize_recompute_granularity(distributed_config: 'DistributedConfig') -> None:
    """Treat the string 'none' as no recomputation.

    Every downstream check tests the field for None, so "off" gets a single representation.
    """
    if distributed_config.recompute_granularity == 'none':
        distributed_config.recompute_granularity = None
