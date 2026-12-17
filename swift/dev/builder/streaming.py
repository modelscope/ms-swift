# Copyright (c) ModelScope Contributors. All rights reserved.
"""The streaming rollout over already-built resources: rollout, checkpoint manager, driver.
Scoring, the group verdicts (``on_group``) and the advantage stay with the callers."""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence

#: CPU groups of a remote run: rollout replicas, sandbox env replicas, and one control rank for
#: the driver / checkpoint manager / scoring workers (they only call the handles they hold).
ROLLOUT_GROUP = 'rollout'
ENV_GROUP = 'env'
CONTROL_GROUP = 'control'


def max_staleness_of(rollout_config: Any) -> int:
    """How many policy versions a trained group may lag: 0 / 1 / ``max_staleness`` by ``async_mode``."""
    if rollout_config.async_mode == 'none':
        return 0
    if rollout_config.async_mode == 'one_step_off':
        return 1
    return rollout_config.max_staleness


def inflight_rows(rollout_config: Any, batch_size: int, num_generations: int) -> int:
    """The episodes the driver may run at once: its admission bound plus one baseline per group.

    The driver admits ``(max_staleness + 1) * parameter_sync_step * batch_size`` rows ahead of the
    trainer, or ``min_inflight_rows`` when that is larger; a remax baseline adds one episode per group
    of ``num_generations``.
    """
    rows = max((max_staleness_of(rollout_config) + 1) * rollout_config.parameter_sync_step * batch_size,
               rollout_config.min_inflight_rows or 0)
    return rows + rows // max(1, num_generations)


def rollout_sampling_params(max_tokens: Optional[int],
                            generation_config: Any = None,
                            **overrides: Any) -> Dict[str, Any]:
    """The rollout's sampling knobs: the algorithm's completion budget (``max_tokens``) over the
    generation knobs, mapped exactly as every other sampling path maps them
    (:func:`swift.dev.builder.sampler.sampling_params_dict`). An unset budget leaves the key out;
    ``overrides`` (a role's own temperature, say) win over the generation knobs."""
    from .sampler import sampling_params_dict

    budget = {'max_tokens': max_tokens} if max_tokens is not None else {}
    return sampling_params_dict(generation_config, **{**budget, **overrides})


def offload_kwargs(rollout_config: Any) -> Dict[str, Any]:
    """What a colocated trainer moves off the device while the sampler generates (``offload_to_cpu``).

    Both switches false keeps parameters and optimizer state resident and still releases the
    trainer's caching allocator so the colocated engine can map its KV cache.
    """
    kwargs: Dict[str, Any] = {
        'offload_model': bool(rollout_config.offload_model),
        'offload_optimizer': bool(rollout_config.offload_optimizer),
    }
    reservation = getattr(rollout_config, 'vllm_gpu_memory_utilization', None)
    if reservation is not None and not rollout_config.offload_model and not rollout_config.offload_optimizer:
        kwargs['gc_min_free_fraction'] = min(1.0, float(reservation) + 0.05)
    return kwargs


def build_rollout(sampler: Any,
                  template: Any,
                  rollout_config: Any,
                  *,
                  sampling_params: Dict[str, Any],
                  remote: bool = False,
                  inflight: Optional[int] = None,
                  seed: Optional[int] = None,
                  **kwargs: Any) -> Any:
    """One ``MultiTurnRollout`` with the run's tools; ``kwargs`` go to its constructor.

    ``remote`` places it on :data:`ROLLOUT_GROUP` (the sandbox env on :data:`ENV_GROUP`);
    ``inflight`` sizes each replica's threads so every running episode can hold a call. ``seed``
    is the run's base seed, from which per-(group, sample) request seeds derive; ``None`` leaves
    generation unseeded.
    """
    from twinkle.data_format import SamplingParams
    from twinkle_agentic.rollout import MultiTurnRollout

    from .sandbox import build_tools

    harness = getattr(rollout_config, 'harness', None)
    if harness:
        # Fail loudly before anything is built: the agent program owns each episode's tools, so
        # any tool plugin beside the env would be built here and silently dropped below.
        tool_names = [name for name in (getattr(rollout_config, 'tools', None) or []) if name != 'sandbox']
        if tool_names:
            raise ValueError(f'--harness {harness!r} owns each episode\'s tools; --tools {tool_names} would be '
                             "silently ignored. Drop them ('sandbox' may stay: the env survives, the agent "
                             'program runs inside the episode\'s session).')
    env, tool_manager = build_tools(rollout_config, env_group=(ENV_GROUP if remote else None), inflight=inflight)
    agent = None
    if harness:
        # An external agent program owns each episode's tools and loop, so no tool manager rides
        # along; the env stays -- the program runs inside the episode's session.
        from swift.dev.utils.plugin import PluginRegistry

        agent = PluginRegistry.resolve('harness', harness, config=rollout_config).build()
        tool_manager = None
    placement: Dict[str, Any] = {}
    if remote:
        placement['remote_group'] = ROLLOUT_GROUP
        if inflight is not None:
            placement['max_concurrency'] = inflight
    episode_end = getattr(rollout_config, 'episode_end', None)
    if episode_end:
        from swift.dev.utils.plugin import PluginRegistry

        kwargs['on_episode_end'] = PluginRegistry.resolve('episode_end', episode_end, config=rollout_config)
    return MultiTurnRollout(
        sampler,
        template,
        sampling_params=SamplingParams(**sampling_params),
        max_turns=(getattr(rollout_config, 'max_turns', None) or 1),
        max_trajectory_tokens=getattr(rollout_config, 'max_trajectory_tokens', None),
        env=env,
        tool_manager=tool_manager,
        harness=agent,
        segment_policy=getattr(rollout_config, 'segment_policy', 'drop'),
        seed=seed,
        **kwargs,
        **placement)


def effective_colocate(rollout_config: Any, resource_plan: Any) -> bool:
    """Whether trainer and sampler ACTUALLY share devices -- the placement, not the request.

    ``sampler_mode='colocate'`` is a request an estimate/adaptive plan always overrides (the plan
    places the sampler on disjoint ranks); weight sync (IPC is colocate-only), the sleep/offload
    dance and the stream batch shape all follow the APPLIED placement.
    """
    return resource_plan is None and rollout_config.sampler_mode == 'colocate'


def build_checkpoint_manager(model: Any,
                             sampler: Any,
                             rollout_config: Any,
                             *,
                             remote: bool = False,
                             colocate: bool = False) -> Any:
    """The policy -> sampler weight sync: colocate wakes / offloads around it, standalone pauses generation.

    ``colocate`` is :func:`effective_colocate` for the run; every recipe resolves it once and hands it
    to each builder that follows the placement.
    """
    from twinkle.checkpoint_engine import CheckpointEngineManager

    return CheckpointEngineManager(
        model=model,
        sampler=sampler,
        mode=('colocate' if colocate else 'standalone'),
        sync_backend=rollout_config.weight_sync_backend,
        sleep_level=(rollout_config.sleep_level if colocate else 0),
        offload_kwargs=(offload_kwargs(rollout_config) if colocate else None),
        rpc_timeout=rollout_config.weight_sync_timeout,
        **({
            'remote_group': CONTROL_GROUP
        } if remote else {}))


def build_streaming_driver(*,
                           dataloader: Any,
                           rollout: Any,
                           rollout_config: Any,
                           batch_size: int,
                           num_generations: int = 1,
                           num_train_epochs: float = 1.0,
                           max_steps: Optional[int] = None,
                           checkpoint_manager: Any = None,
                           orms: Sequence[Any] = (),
                           orm_names: Optional[Sequence[str]] = None,
                           prms: Sequence[Any] = (),
                           prm_names: Optional[Sequence[str]] = None,
                           prm_segment: Optional[Callable[[Any, Any], bool]] = None,
                           on_sample: Optional[Callable[[Any], Optional[bool]]] = None,
                           on_group: Optional[Callable[[Any, List[Any], int], List[Any]]] = None,
                           max_group_regenerations: int = 0,
                           cluster_adapter: Any = None,
                           max_staleness: Optional[int] = None,
                           remote: bool = False) -> Any:
    """One ``StreamingDriver`` handing out trajectory batches of ``batch_size`` rows.

    Each batch arrives as ``(rows, facts)``: rows exactly as they travel (references under ray)
    plus light facts carrying the row-aligned score column. ``orm_names`` / ``prm_names`` name
    the scorers in that column; ``prm_segment`` is the PRM segmentation predicate (``None`` =
    every step closes a segment). Staleness follows ``async_mode`` unless ``max_staleness`` is
    given; the sync interval is ``parameter_sync_step``; ``min_inflight_rows`` floors the rows kept in
    flight; ``remote`` places the driver on :data:`CONTROL_GROUP`.
    """
    from twinkle_agentic.async_rl import StreamingDriver

    return StreamingDriver(
        dataloader,
        rollout,
        batch_size=batch_size,
        num_generations=num_generations,
        num_epochs=num_train_epochs,
        max_steps=(max_steps or None),
        max_staleness=(max_staleness_of(rollout_config) if max_staleness is None else max_staleness),
        sync_interval=rollout_config.parameter_sync_step,
        min_inflight_rows=rollout_config.min_inflight_rows,
        checkpoint_manager=checkpoint_manager,
        orms=orms,
        orm_names=orm_names,
        prms=prms,
        prm_names=prm_names,
        prm_segment=prm_segment,
        on_sample=on_sample,
        on_group=on_group,
        max_group_regenerations=max_group_regenerations,
        cluster_adapter=cluster_adapter,
        **({
            'remote_group': CONTROL_GROUP
        } if remote else {}))


def engine_memory_fraction(rollout_config: Any) -> Optional[float]:
    """The share of a card the rollout engine reserves: vLLM's ``gpu_memory_utilization``, or SGLang's
    ``mem_fraction_static``; ``None`` when the engine keeps its own default."""
    if rollout_config.rollout_sampler == 'vllm':
        return rollout_config.vllm_gpu_memory_utilization
    return getattr(rollout_config, 'sglang_mem_fraction_static', None)


def build_cluster_adapter(resource_plan: Any,
                          rollout_config: Any,
                          *,
                          model: Any,
                          sampler: Any,
                          checkpoint_manager: Any,
                          lend: bool = True) -> Any:
    """``resource_mode='adaptive'``: grow the sampler onto the flex ranks, and onto the trainer's while it waits.

    A new sampler replica takes the current weights through ``checkpoint_manager.warm`` before it
    serves; the hysteresis window and the hold are counted in weight syncs. ``lend=False`` keeps the
    trainer's ranks out (another trained model shares them and would not be offloaded).
    """
    from twinkle_agentic.async_rl import ClusterAdapter

    return ClusterAdapter({'sampler': sampler},
                          model=model,
                          lend_ranks=(list(resource_plan.trainer.ranks) if lend else None),
                          spare_ranks=list(resource_plan.flex_ranks),
                          warmups={'sampler': checkpoint_manager.warm},
                          before_lend={'sampler': checkpoint_manager.prepare_for_lending},
                          after_reclaim={'sampler': checkpoint_manager.restore_after_lending},
                          widths={'sampler': resource_plan.sampler.gpus_per_worker},
                          window=rollout_config.resource_window_steps,
                          cooldown=rollout_config.resource_min_hold_steps,
                          engine_memory_fraction=engine_memory_fraction(rollout_config))
