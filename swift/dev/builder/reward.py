# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any, Dict, Optional

if TYPE_CHECKING:
    from swift.dev.config import DistributedConfig, ModelConfig, QuantizeConfig, TemplateConfig
    from swift.dev.reward.scorer import RewardSpec


def _generative_worker(judge_sampler: Any,
                       spec: 'RewardSpec',
                       judge_template: Optional[str],
                       worker_group: Optional[str],
                       instance_id: str,
                       parse_fn: Optional[Any] = None) -> Any:
    """A LLM-as-judge scorer over ``judge_sampler``: the built-in judge prompt (or ``judge_template``), the
    ``Reward: <score>`` parser (or the channel's ``parse_fn``), and the slot's LoRA as the routing key."""
    import functools
    from twinkle.reward import GenerativeWorker

    from swift.dev.builder import to_sampling_params
    from swift.dev.reward.scorer import (DEFAULT_JUDGE_TEMPLATE, JUDGE_MAX_NEW_TOKENS, judge_trajectory,
                                         parse_judge_score)

    return GenerativeWorker(
        judge_sampler,
        functools.partial(judge_trajectory, judge_template or DEFAULT_JUDGE_TEMPLATE),
        parse_fn or parse_judge_score,
        sampling_params=to_sampling_params(None, temperature=0.0, max_tokens=JUDGE_MAX_NEW_TOKENS),
        adapter_path=spec.adapter,
        remote_group=worker_group,
        instance_id=instance_id)


def build_reward_model(spec: 'RewardSpec',
                       *,
                       model_config: 'ModelConfig',
                       template_config: 'TemplateConfig',
                       distributed_config: 'DistributedConfig',
                       rollout_config: Any,
                       backend: str = 'vllm',
                       sampler: Any = None,
                       engine_args: Optional[dict] = None,
                       remote_group: Optional[str] = None,
                       worker_group: Optional[str] = None,
                       judge_template: Optional[str] = None,
                       judge_model: Optional[str] = None,
                       quantize_config: Optional['QuantizeConfig'] = None,
                       parse_fn: Optional[Any] = None,
                       instance_id: str = '') -> Any:
    """One resolved reward spec -> ONE scorer worker (``worker(trajectories) -> scores``).

    ``scalar`` builds the frozen seq-cls model wrapped in a ``FunctionWorker``; judge kinds become
    a ``GenerativeWorker`` over the sampler (``generative_reuse``) or their own judge engine
    (``generative_independent``); ``api`` wraps :class:`ApiJudgeReward` over ``judge_model`` (the name
    the endpoint serves). The worker sits on ``worker_group`` (a CPU group). Rule scorers are wrapped
    by ``resolve_reward_scorers``, not here. ``instance_id`` distinguishes workers built from the same
    call site in a loop.
    """
    from twinkle.reward import FunctionWorker

    if spec.kind == 'api':
        from swift.dev.reward.scorer import ApiJudgeReward

        return FunctionWorker(
            ApiJudgeReward(
                spec.model_id,
                model=judge_model or (engine_args or {}).get('model'),
                judge_template=judge_template,
                parse_fn=parse_fn),
            remote_group=worker_group,
            instance_id=instance_id)

    if spec.kind != 'scalar':
        judge_sampler = sampler
        if spec.kind != 'generative_reuse':
            judge_sampler = _build_judge_sampler(spec, model_config, template_config, backend,
                                                 _shaped_engine_args(backend, rollout_config, engine_args),
                                                 distributed_config, quantize_config, remote_group)
        return _generative_worker(judge_sampler, spec, judge_template, worker_group, instance_id, parse_fn)

    from swift.dev.reward.scorer import RewardModel

    frozen, template = _build_frozen_reward_model(
        spec, model_config, template_config, distributed_config=distributed_config, remote_group=remote_group)
    return FunctionWorker(
        RewardModel(frozen, template, display_name=spec.display_name, task=spec.task_type or 'seq_cls'),
        remote_group=worker_group,
        instance_id=instance_id)


def _frozen_reward_setup(spec: 'RewardSpec', model_config: 'ModelConfig', template_config: 'TemplateConfig'):
    """The base config + template for a frozen scalar RM (no model built, no adapter attached).

    The head is sized by the SPEC's ``task_type`` / ``num_labels`` (which ``resolve_reward_model`` forced
    for a plain checkpoint reused as a scalar RM); ``template_name`` overrides the policy's template and
    ``max_length`` is cleared so the frozen model is not truncated to the policy's budget.
    """
    from swift.dev.builder import build_template, load_model_processor
    from swift.dev.builder.model import derive_model_config
    from swift.dev.model.loader import resolve_model_info

    # Re-resolve with the spec's OWN task_type/num_labels: re-inferring from checkpoint metadata
    # would rebuild a plain checkpoint reused as a scalar RM as causal_lm -- no head, no score.
    model_info = resolve_model_info(
        spec.model_id,
        model_type=spec.model_type,
        revision=spec.revision,
        task_type=spec.task_type,
        num_labels=spec.num_labels)
    reward_model_config = derive_model_config(model_config, model=spec.model_id)
    reward_model_config.model_type = spec.model_type or model_info.model_type
    reward_model_config.model_revision = spec.revision
    reward_model_config.task_type = model_info.task_type
    reward_model_config.num_labels = model_info.num_labels
    # The policy's attn_impl is a TRAINING choice; a forward-only reward family may not support it
    # at all, so clear it and let transformers resolve this class's own safe default at load.
    reward_model_config.attn_impl = None
    _, processor = load_model_processor(reward_model_config)
    reward_template_config = copy.copy(template_config)
    reward_template_config.template = spec.template_name
    reward_template_config.max_length = None
    # padding_free/packing is a TRAINING choice too: it encodes a packed THD row that only a
    # FlashAttention backend can split, while the forward-only RM loads with its own safe default
    # (often SDPA). Scoring rows are inference-side encode, so drop the policy's packing.
    reward_template_config.padding_free = False
    reward_template = build_template(reward_template_config, processor, task_type=reward_model_config.task_type)
    reward_template.max_length = None
    reward_template.padding_free = False
    return reward_model_config, reward_template, model_info


def _remote_adapter_config(adapter: str):
    """The LoRA config a remote frozen RM attaches: a ``twinkle://`` store URI gets a fresh config (the
    server owns the weights), a readable checkpoint is read client-side to build the matching config."""
    if adapter.startswith('twinkle://'):
        from peft import LoraConfig

        from swift.dev.builder.adapter import _lora_common_kwargs
        from swift.dev.config import TunerConfig
        return LoraConfig(**_lora_common_kwargs(TunerConfig(), task_type=None))
    from peft import PeftConfig
    try:
        return PeftConfig.from_pretrained(adapter)
    except Exception as e:
        raise ValueError(f'reward adapter {adapter!r}: --mode remote cannot read the frozen adapter ({e}). '
                         'The client must read the checkpoint to build the matching LoRA config: use a hub id, '
                         'a client-visible path, or the server store\'s twinkle:// URI.') from e


def _build_frozen_reward_model(spec: 'RewardSpec',
                               model_config: 'ModelConfig',
                               template_config: 'TemplateConfig',
                               *,
                               distributed_config: Optional['DistributedConfig'] = None,
                               remote_group: Optional[str] = None):
    """One frozen forward model plus its own template -> ``(model, template)`` (the scalar-RM pair)."""
    from swift.dev.builder import build_model
    from swift.dev.builder.adapter import configure_frozen_adapter
    from swift.dev.builder.model import frozen_auxiliary_distributed_config
    from swift.dev.config import DistributedConfig

    reward_model_config, reward_template, model_info = _frozen_reward_setup(spec, model_config, template_config)
    from twinkle import DeviceMesh

    device_mesh = DeviceMesh.from_spec(spec.parallel_spec) if spec.parallel_spec else None
    dist = distributed_config or DistributedConfig(mode='local')
    if dist.mode == 'remote':
        from swift.dev.builder.remote import _remote_task_head_kwargs, build_remote_model
        reward_model = build_remote_model(reward_model_config, distributed_config)
        if spec.adapter:
            reward_model.add_adapter_to_model('reward', _remote_adapter_config(spec.adapter),
                                              **_remote_task_head_kwargs(model_info.task_type, reward_model_config))
            reward_model.load(spec.adapter, load_optimizer=False)
        return reward_model, reward_template
    if spec.parallel_spec:
        dist = frozen_auxiliary_distributed_config(dist, device_mesh.world_size, parallel_spec=spec.parallel_spec)
    # device_map loads directly onto the worker GPU(s): remote-code reward checkpoints precompute
    # a rotary cache at __init__ that a CPU-then-move load leaves inconsistent (NaN forwards).
    reward_model_config.model_kwargs = {**(reward_model_config.model_kwargs or {}), 'device_map': 'auto'}
    # One path for every mode: an attached-head checkpoint (remote-trained seq_cls/reranker RM)
    # gets its head through configure_frozen_adapter's adapter channel, whatever dist.mode is.
    reward_model = build_model(reward_model_config, dist, device_mesh=device_mesh, remote_group=remote_group)
    reward_model = configure_frozen_adapter(
        reward_model,
        reward_template,
        [spec.adapter] if spec.adapter else [],
        role='reward',
        task=reward_model_config.task_type,
        num_labels=reward_model_config.num_labels,
        model_config=reward_model_config,
    )
    if getattr(reward_template, 'use_model', False):
        reward_template.model = getattr(reward_model, 'model', reward_model)
    return reward_model, reward_template


def _build_judge_sampler(spec: 'RewardSpec',
                         model_config: 'ModelConfig',
                         template_config: 'TemplateConfig',
                         backend: str,
                         engine_args: Optional[Dict[str, Any]],
                         distributed_config: Optional['DistributedConfig'],
                         quantize_config: Optional['QuantizeConfig'],
                         remote_group: Optional[str] = None,
                         adapters: Optional[list] = None) -> Any:
    """Build a standalone generative judge engine for a judge that cannot reuse the sampler.

    A copy of the run's ModelConfig repointed at the judge's own model with a generation ``task_type``
    (never a pooling one). The judge's own ``parallel_spec`` drives BOTH its DP mesh and its engine
    tensor-parallel width so the mesh's tp dim is real; with no spec it inherits the run's engine args
    and a DP-only mesh. Under ray it lands in its channel's own reward DeviceGroup.
    """
    from swift.dev.builder import build_parallel_mesh, build_sampler, build_template, load_model_processor
    from swift.dev.builder.model import derive_model_config

    judge_backend = backend if backend in {'vllm', 'sglang', 'transformers'} else 'vllm'
    judge_model_config = derive_model_config(model_config, model=spec.model_id)
    judge_model_config.task_type = spec.task_type or 'causal_lm'
    _, processor = load_model_processor(judge_model_config)
    judge_template = build_template(template_config, processor)
    if spec.parallel_spec is not None:
        from twinkle import DeviceMesh

        judge_mesh = DeviceMesh.from_spec(spec.parallel_spec)
        # Both vLLM and SGLang read the engine's TP from engine_args['tensor_parallel_size']; setting
        # it from the same spec that sized the DeviceGroup's gpus_per_worker keeps the two in agreement.
        judge_engine_args = dict(engine_args or {})
        judge_engine_args['tensor_parallel_size'] = judge_mesh.tp_world_size or 1
    else:
        # Same ray contract as the infer samplers: a remote judge actor needs a real mesh even
        # at dp=1 (twinkle dispatch raises on device_mesh=None with remote_group set).
        judge_mesh = build_parallel_mesh(
            distributed_config, none_if_single_rank=(distributed_config is None or distributed_config.mode != 'ray'))
        judge_engine_args = engine_args
    return build_sampler(
        judge_model_config,
        backend=judge_backend,
        engine_args=judge_engine_args,
        device_mesh=judge_mesh,
        template=judge_template,
        adapters=adapters if adapters is not None else ([spec.adapter] if spec.adapter else None),
        remote_group=remote_group,
        quantize_config=quantize_config)


def _shaped_engine_args(backend: str, rollout_config: Any, engine_args: Optional[dict]) -> dict:
    """A judge engine's base args: the same SHAPED form the sampler got, then the caller's overrides."""
    from swift.dev.builder.sampler import build_engine_args

    shaped = dict(build_engine_args(backend, None, rollout_config))
    if backend in ('vllm', 'sglang'):
        # RL implements DP with independently dispatched judge actors, each holding its own card(s);
        # the sampler's own dp (one replica per trainer card under colocate) would launch that many
        # replicas again outside each actor's device range.
        shaped['data_parallel_size'] = 1
    shaped.update(engine_args or {})
    return shaped


def _build_scalar_tenants_remote(specs, model_config, template_config, distributed_config, worker_group,
                                 instance_prefix):
    """One frozen remote base model carrying N LoRA tenants (a head slot each); a scorer per slot routes
    its forward by ``adapter_name``. The base weights are built once from the first slot's config."""
    from twinkle.reward import FunctionWorker

    from swift.dev.builder.remote import _remote_task_head_kwargs, build_remote_model
    from swift.dev.reward.scorer import RewardModel

    base_config, _template, _info = _frozen_reward_setup(specs[0], model_config, template_config)
    reward_model = build_remote_model(base_config, distributed_config)
    scorers = []
    for index, spec in enumerate(specs):
        cfg, template, model_info = _frozen_reward_setup(spec, model_config, template_config)
        tenant_key = f'reward_slot_{index}'
        reward_model.add_adapter_to_model(tenant_key, _remote_adapter_config(spec.adapter),
                                          **_remote_task_head_kwargs(model_info.task_type, cfg))
        reward_model.load(spec.adapter, adapter_name=tenant_key, load_optimizer=False)
        # No remote set_template: the scorer encodes locally with `template` (as in the single-adapter
        # path); the remote base template is built from base_config, and a group shares one base/template.
        scorers.append(
            FunctionWorker(
                RewardModel(
                    reward_model,
                    template,
                    display_name=spec.display_name,
                    adapter_name=tenant_key,
                    task=spec.task_type or 'seq_cls'),
                remote_group=worker_group,
                instance_id=f'{instance_prefix}{index}'))
    return scorers


def _build_judge_tenants(specs, model_config, template_config, backend, engine_args, distributed_config,
                         quantize_config, remote_group, worker_group, judge_template, instance_prefix, parse_fn):
    """One judge engine loading every slot's LoRA (``_enable_lora`` sizes ``max_loras`` for the list); a
    ``GenerativeWorker`` per slot routes its generation by ``adapter_path``."""
    judge_sampler = _build_judge_sampler(
        specs[0],
        model_config,
        template_config,
        backend,
        engine_args,
        distributed_config,
        quantize_config,
        remote_group,
        adapters=[spec.adapter for spec in specs if spec.adapter])
    scorers = []
    for index, spec in enumerate(specs):
        scorers.append(
            _generative_worker(judge_sampler, spec, judge_template, worker_group, f'{instance_prefix}{index}',
                               parse_fn))
    return scorers


def build_reward_group(specs, *, remote_group, worker_group, instance_prefix, **build_kwargs):
    """One merge group (specs sharing a base id and kind) -> one scorer per spec, sharing ONE engine.

    A single spec keeps the per-spec :func:`build_reward_model`. Multiple scalar specs on ``remote`` build
    one frozen model with a head slot per adapter; multiple ``generative_independent`` specs build one judge
    engine carrying all LoRA adapters. Local scalar multi-adapter is refused -- the local frozen forward
    attaches one adapter today, and silently building N base copies would defeat the merge.

    Only GPU-resident kinds reach here (:func:`merge_groups` groups those alone); a sampler-reusing
    judge or an api endpoint is built per spec by the caller, over the engine it rides.
    """
    if len(specs) == 1:
        return [
            build_reward_model(
                specs[0],
                remote_group=remote_group,
                worker_group=worker_group,
                instance_id=f'{instance_prefix}0',
                **build_kwargs)
        ]
    kind = specs[0].kind
    distributed_config = build_kwargs.get('distributed_config')
    if kind == 'generative_reuse':
        # Reuse judges are not a merge-group kind: they ride the policy sampler and the caller builds
        # them per adapter over it. A group here bypasses that contract, so refuse it loudly.
        raise ValueError(f'{len(specs)} generative-reuse judges cannot share a merge group: they ride the policy '
                         'sampler and are built per adapter over it, not as one engine group.')
    if kind == 'scalar':
        if distributed_config is not None and distributed_config.mode == 'remote':
            return _build_scalar_tenants_remote(specs, build_kwargs['model_config'], build_kwargs['template_config'],
                                                distributed_config, worker_group, instance_prefix)
        raise ValueError(f'{len(specs)} LoRA reward adapters on base {specs[0].model_id!r} need --mode remote: '
                         'the local frozen forward attaches exactly one adapter per model; remote carries them '
                         'as head slots on one base.')
    if kind == 'generative_independent':
        # The SAME shaped base args the single-spec path gets in build_reward_model: a group's judge
        # engine must honour the run's rollout engine knobs and the dp=1 guard, not start from empty.
        return _build_judge_tenants(
            specs, build_kwargs['model_config'], build_kwargs['template_config'], build_kwargs['backend'],
            _shaped_engine_args(build_kwargs['backend'],
                                build_kwargs['rollout_config'], build_kwargs.get('engine_args')), distributed_config,
            build_kwargs.get('quantize_config'), remote_group, worker_group, build_kwargs.get('judge_template'),
            instance_prefix, build_kwargs.get('parse_fn'))
    return [
        build_reward_model(
            spec,
            remote_group=remote_group,
            worker_group=worker_group,
            instance_id=f'{instance_prefix}{index}',
            **build_kwargs) for index, spec in enumerate(specs)
    ]
