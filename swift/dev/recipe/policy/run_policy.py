# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import os
import sys
from twinkle.perf import span as perf_span
from typing import TYPE_CHECKING, Callable, Optional

from swift.dev.builder.sampler import supports_synced_lora
from swift.dev.config.adapter_config import has_adapter
from swift.dev.config.process import normalize_rl_type, policy_replay_count
from swift.dev.recipe.batching import balance_lanes, balance_update, micro_batch_config_from, optimizer_batch_slices
from swift.dev.recipe.chord import build_chord_loader, chord_forward_backward
from swift.dev.recipe.configs import RecipeConfigs
from swift.dev.recipe.offload import sleep_for_rollout
from swift.dev.recipe.online import fit_rollout
from swift.dev.recipe.policy.assembly import build_policy_driver, build_policy_objects, policy_group_requests
from swift.dev.recipe.resources import PolicyResources
from swift.dev.recipe.utils import (RolloutStepState, _log_line, build_save_knobs, collect, filter_perf_actors,
                                    finalize_rl_resources, initialize_rl_devices, load_prompt_rows,
                                    restore_rollout_state, resume_training, rollout_batch_geometry,
                                    rollout_component_states, save_training_checkpoint, save_training_step,
                                    snapshot_initial_adapter, write_ckpt_args_json)
from swift.dev.utils.logger import get_logger
from swift.dev.utils.storage import local_run_dir

if TYPE_CHECKING:
    from twinkle.processor import RoutingReplay
    from twinkle_agentic.async_rl import StreamingDriver

    from swift.dev.config import CheckpointConfig, RLConfig
    from swift.dev.recipe.online import TrainingRows
    from swift.dev.recipe.preparation import TrainingModel

logger = get_logger()


def finish_policy_metrics(state: RolloutStepState, *, remote: bool) -> None:
    """The terminal run record of a policy run, for ``finalize_rl_resources(finish=)``.

    Remote skips setup_rollout_metrics, so it states the record from the client's own step
    counters and the driver's stream totals.
    """
    status = 'failed' if sys.exc_info()[0] is not None else 'loop_completed'
    if remote:
        state.finish_metrics(stream_stats=state.stream_stats, status=status)
    else:
        state.finish_rollout_metrics(stream_stats=state.stream_stats, status=status)


def _check_policy_value_step_alignment(global_step: int, value_state: Optional[dict]) -> None:
    if value_state is not None and (int(value_state.get('consumed_train_samples', 0)) != global_step or
                                    ('cur_step' in value_state and int(value_state['cur_step']) != global_step)):
        raise ValueError('PPO policy and value checkpoints contain different completed-step counts.')


def save_value_checkpoint(
    model: TrainingModel,
    checkpoint_dir: str,
    checkpoint: CheckpointConfig,
    global_step: int,
    *,
    async_save: bool = False,
) -> None:
    save_training_checkpoint(
        model,
        'value_model',
        output_dir=checkpoint_dir,
        consumed_train_samples=global_step,
        component_states={},
        no_save_optim=checkpoint.no_save_optim or checkpoint.save_only_model,
        no_save_rng=checkpoint.no_save_rng or checkpoint.save_only_model,
        safe_serialization=checkpoint.safe_serialization,
        max_shard_size=checkpoint.max_shard_size,
        save_total_limit=checkpoint.save_total_limit,
        async_save=async_save,
    )


def _forward_kwargs(rl_config: RLConfig, update_trajs, temperature: float, *, micro_batch_size: int) -> dict:
    from swift.dev.utils.scoring import copy_inputs

    kwargs = dict(
        inputs=copy_inputs(update_trajs),
        gradient_accumulation_steps=1,
        micro_batch_size=micro_batch_size,
        temperature=temperature,
    )
    if rl_config.router_replay_mode != 'disabled':
        kwargs['router_replay_mode'] = rl_config.router_replay_mode
    return kwargs


def _prepare_routing_replay(
    model: TrainingModel,
    routing: Optional[RoutingReplay],
    rl_config: RLConfig,
    trajs: TrainingRows,
    train_batch_size: int,
    batching_kwargs: Optional[dict] = None,
) -> TrainingRows:
    from swift.dev.utils.scoring import copy_inputs

    mode = rl_config.router_replay_mode
    if mode == 'disabled':
        return trajs
    if routing is None:
        raise ValueError('Routing replay requires its RoutingReplay worker.')
    if mode == 'R3':
        routing.verify(trajs)
        return trajs
    if mode != 'R2':
        raise ValueError(f'Unknown router_replay_mode {mode!r}.')
    out = model.forward_only(
        inputs=copy_inputs(trajs),
        router_replay_mode='R2',
        **{
            'micro_batch_size': max(1, train_batch_size // model.device_mesh.data_world_size),
            **(batching_kwargs or {}),
        },
    )
    return list(collect(routing(trajs, out))[0])


def train_mini_batches(
    state: RolloutStepState,
    rl_config: RLConfig,
    trajs: list,
    lengths: list[int],
    *,
    train_batch_size: int,
    temperature: float,
    repeats: int,
    batching_kwargs: Optional[dict] = None,
    critic: Optional[TrainingModel] = None,
    chord_fn: Optional[Callable] = None,
    ema_manager=None,
    save=None,
    group_size: int = 1,
    trained_offset: int = 0,
) -> int:
    """Replay continuously; record an update only after every participating optimizer succeeds."""
    model, dp = state.model, state.model.device_mesh.data_world_size
    update_size = train_batch_size * state.ga
    if group_size > 1 and (len(trajs) % group_size or train_batch_size % (dp * group_size)):
        raise ValueError('REAL update and per-rank micro-batches must contain complete generation groups.')
    total = len(trajs) * max(1, repeats)
    if total % update_size:
        logger.warning('Dropping %d policy sample occurrences from the final replay tail.', total % update_size)
    # A mid-group resume replays whole groups but already-trained rows ride at the head; skip
    # their updates. The offset must be whole updates (the replay cut is group-aligned).
    skip_updates = trained_offset // update_size if trained_offset else 0
    if trained_offset % update_size:
        raise ValueError(f'resume replay_trained_offset={trained_offset} is not a whole number of optimizer updates '
                         f'(update_size={update_size}); the mid-group replay cannot skip partial updates.')
    steps = 0
    for slice_index, (lo, hi) in enumerate(optimizer_batch_slices(total, train_batch_size, state.ga)):
        if slice_index < skip_updates:
            continue
        if state.reached_max() or state.should_stop():
            break
        indices = [i % len(trajs) for i in range(lo, hi)]
        original = [trajs[i] for i in indices]
        update, metrics = balance_update(
            state,
            original,
            [lengths[i] for i in indices],
            group_size=group_size,
            micro_batch_kwargs={
                'micro_batch_size': train_batch_size // dp,
                **(batching_kwargs or {})
            },
        )
        kwargs = _forward_kwargs(rl_config, update, temperature, micro_batch_size=train_batch_size // dp)
        kwargs.update(batching_kwargs or {})
        micro_batches = (hi - lo) // train_batch_size
        state.publish_state()
        state.handler.on_step_begin()
        if chord_fn is not None:
            chord_forward_backward(
                model, rl_config, kwargs, chord_fn, step=state.global_step, num_micro_batches=micro_batches)
        else:
            model.forward_backward(**kwargs, return_outputs=False)
        state.handler.on_pre_optimizer_step()
        model_metrics = model.clip_grad_and_step(
            max_grad_norm=state.max_grad_norm, gradient_accumulation_steps=1, return_metrics=True)
        if critic is not None:
            critic.forward_backward(
                inputs=original,
                gradient_accumulation_steps=1,
                task='value',
                micro_batch_size=train_batch_size // dp,
                return_outputs=False)
            critic.clip_grad_and_step(max_grad_norm=state.max_grad_norm, gradient_accumulation_steps=1)
        state.handler.on_optimizer_step()
        state.micro_step += micro_batches
        state.record(metrics=model_metrics, extra_metrics=metrics)
        if critic is None:
            state.record_rollout_training(indices)
            state.rollout_memory_metrics()
        steps += 1
        if ema_manager is not None and state.global_step % rl_config.ref_model_sync_steps == 0:
            ema_manager.sync_ema(rl_config.ref_model_mixup_alpha)
        state.step_tail(save=save)
    return steps


def prepare_policy_batch(
    resources: PolicyResources,
    configs: RecipeConfigs,
    state: RolloutStepState,
    trajs: list,
    facts: dict,
    *,
    train_batch_size: int,
    batching: dict,
):
    """Resolve all selected signal lanes once, restoring input order before optimizer replay."""
    rl = configs.rl
    assert rl is not None
    scores = facts['scores']
    if resources.traj_filter is not None:
        trajs, kept = resources.traj_filter.select(trajs, where=lambda row: bool(row.get('response_token_ids')))
        if not trajs:
            raise RuntimeError('the pulled batch has no response tokens to train on.')
        state.record_rollout_training(kept['indices'])
        scores = [scores[i] for i in kept['indices']]
        facts = dict(facts, **kept)
    lengths = [p + r for p, r in zip(facts.get('prompt_lengths') or (), facts.get('response_lengths') or ())]
    temperature = float(resources.sampling_params.get('temperature', 1.0))
    lane, order, restore = balance_lanes(
        state,
        trajs,
        lengths,
        group_size=1 if resources.critic is not None else rl.num_generations,
        micro_batch_kwargs=batching,
        episode_ids=facts.get('episode_ids'),
    )
    scores = scores if order is None else [scores[i] for i in order]
    # Pad to a DP multiple: slice_dp needs >=1 row per worker. Dummies ride the critic/ref/
    # advantage forwards only and are stripped from targets before the update.
    pad = (-len(lane)) % resources.model.device_mesh.data_world_size
    if pad:
        dummies = resources.traj_update.pad_rows(lane[0], pad_count=pad)
        lane = list(lane) + dummies
        scores = list(scores) + [{} for _ in dummies]
    values = None
    if resources.critic is not None:
        values = resources.critic.forward_only(
            inputs=lane,
            output_frame='response',
            output_fields=('values', ),
            task='value',
            micro_batch_size=batching['micro_batch_size'],
            compute_loss=False,
        )
    ref = None
    # The scoring forwards read per-token logps only; compute_loss=False stops megatron from
    # evaluating the configured loss without its advantage inputs.
    scoring = {
        'output_frame': 'response',
        'output_fields': ('logps', ),
        'temperature': temperature,
        'compute_loss': False
    }
    if resources.reference is not None:
        ref = resources.reference.forward_only(
            inputs=lane,
            **scoring,
            **batching,
            **({
                'disable_lora': True
            } if resources.reference is resources.model else {}),
        )
    teacher = resources.teacher.score_logps(lane) if resources.teacher is not None else None
    old = None
    if rl.rollout_importance_sampling_mode or rl.log_rollout_offpolicy_metrics:
        old_scoring = scoring
        if rl.router_replay_mode == 'R3':
            old_scoring = {**scoring, 'router_replay_mode': 'R3'}
        old = resources.model.forward_only(inputs=lane, **old_scoring, **batching)
    targets, summary = resources.advantage(
        lane,
        ref_out=ref,
        value_out=values,
        teacher_out=teacher,
        old_out=old,
        scores=scores,
        global_step=state.global_step,
    )
    if teacher is not None:
        summary.update(teacher.metrics)
    if pad:
        if len(targets) != len(lane):
            raise ValueError('DP pad strip requires the estimator to preserve row count.')
        targets = targets[:-pad]
    if restore is not None:
        targets = [targets[i] for i in restore]
        for key in ('reward_totals', 'unscored_flags'):
            if summary.get(key):
                summary[key] = [summary[key][i] for i in restore]
    targets = _prepare_routing_replay(resources.model, resources.routing, rl, targets, train_batch_size, batching)
    return targets, lengths, summary, facts


def record_reward_metric(batch_facts, *, orm_weights, reward_metric):
    """Fold one batch's ORM score column into ``reward_metric`` (reset, then accumulate).

    ``orm_weights`` weighs the scorers (``None``: equal); an unparseable verdict (``None`` / nan)
    is dropped from its column and from the weighted ``total``.
    """
    import torch

    from swift.dev.utils.scoring import build_reward_weights

    rows = [((row.get('rewards') or {}).get('orm') or {}) for row in (batch_facts.get('scores') or ())]
    if not rows or not rows[0] or reward_metric is None:
        return
    shapes = {tuple(row) for row in rows}
    if len(shapes) != 1:
        raise ValueError(f'the batch carries different ORM scorer sets {sorted(shapes)}.')
    names = list(rows[0])
    weights = build_reward_weights(orm_weights, len(names))
    matrix = torch.tensor(
        [[float('nan') if value is None or value != value else float(value) for value in row.values()] for row in rows],
        dtype=torch.float32,
    ).T
    rewards = {name: [float(v) for v in column if v == v] for name, column in zip(names, matrix)}
    total = (matrix * weights.view(-1, 1)).nansum(dim=0)
    rewards['total'] = [float(v) for v in total if v == v]
    reward_metric.reset()
    reward_metric.accumulate(rewards=rewards, completion_lengths=list(batch_facts.get('response_lengths') or ()))


def _spec_decode_metrics(sampler, rollout_config) -> dict:
    """Rollout-side speculative-decoding acceptance for this step, or {} when spec is off.

    Per-replica engine counters are summed before the ratios are derived; averaging per-replica
    rates would weigh an idle replica as much as a busy one.
    """
    if rollout_config is None or not rollout_config.vllm_speculative_config:
        return {}
    read = getattr(sampler, 'get_spec_decode_metrics', None)
    if read is None:
        return {}
    replicas = [entry for entry in (read() or ()) if entry]
    if not replicas:
        return {}
    totals = {
        key: sum(float(entry.get(key, 0.0)) for entry in replicas)
        for key in ('spec_draft_tokens', 'spec_accept_tokens', 'spec_verify_steps')
    }
    drafts, accepts, verifies = (
        totals[key] for key in ('spec_draft_tokens', 'spec_accept_tokens', 'spec_verify_steps'))
    if drafts <= 0 and verifies <= 0:
        return {}
    return {
        'spec_accept_rate': accepts / drafts if drafts > 0 else 0.0,
        'spec_accept_length': 1.0 + accepts / verifies if verifies > 0 else 0.0,
        'spec_draft_tokens': drafts,
    }


#: The policy head signals with the console label and format spec of each.
_POLICY_HEAD_FIELDS = (
    ('advantage/absmean', 'adv', '.4g'),
    ('advantage/zero_rows', 'zero_adv', '.0%'),
    ('value_loss', 'value_loss', '.4f'),
    ('train/total_reward', 'reward', '.4f'),
    ('response/truncated_ratio', 'trunc', '.1%'),
    ('train/completion_length', 'comp_len', '.0f'),
    ('train/explained_variance', 'explained_variance', '.4f'),
    ('rollout/spec_accept_rate', 'spec_accept', '.1%'),
    ('rollout/spec_accept_length', 'spec_len', '.2f'),
)


def _head_fields(record: dict, fields) -> str:
    parts = []
    for key, label, spec in fields:
        value = record.get(key)
        if value is None:
            continue
        try:
            value = format(float(value), spec)
        except (TypeError, ValueError):
            value = str(value)
        parts.append(f'  {label}={value}')
    return ''.join(parts)


def _policy_log_line(record: dict, loss: float) -> str:
    # Rollout aggregates stay constant across an iteration's steps, so the step line keeps only the
    # step-level fields; PolicyMetrics.log_iteration prints the rest once per iteration.
    granularity = record.get('metric_granularity')
    fields = _POLICY_HEAD_FIELDS
    if granularity is not None:
        fields = tuple(field for field in fields if granularity.get(field[0], 'step') == 'step')
    return _log_line(record, loss) + _head_fields(record, fields)


class PolicyMetrics:
    """The logged metrics only the policy update knows: reward, advantage, correction, driver idleness.

    One instance per run; :meth:`fold` merges each prepared batch's advantage summary and
    ``StepState(extra_metrics_fn=...)`` reads the result between steps.
    """

    def __init__(self, critic: Optional[TrainingModel], driver: Optional[StreamingDriver] = None):
        from twinkle.metric import CompletionRewardMetric

        self.critic, self.driver = critic, driver
        self.reward_metric = CompletionRewardMetric()
        #: The policy-version span of each batch trained so far (``partial_ratio`` and friends).
        self.versions: list[int] = []
        #: What the last advantage call reported, logged under ``advantage/``.
        self.advantage_summary: dict = {}
        self.teacher_summary: dict = {}
        #: The rollout-side importance-sampling correction, logged under ``rollout_correction/``.
        self.correction: dict = {}
        #: How many prepared batches (rollout iterations) this run has folded.
        self.iteration = 0
        #: The iteration whose head signals the console already printed.
        self._logged_iteration = 0

    def fold(self, summary: dict, kept: dict, version_spans=()) -> None:
        """Merge one prepared batch's ``summary`` and the rows it kept into the metric records."""
        self.versions[:] = list(version_spans)
        self.iteration += 1
        self.advantage_summary.clear()
        self.teacher_summary.clear()
        for source, key in (('absmean_advantage', 'absmean'), ('zero_advantage_rows', 'zero_rows')):
            if source in summary:
                self.advantage_summary[key] = summary[source]
        # Matched by prefix: the estimator emits one ``unscored_<lane>_rows`` per lane, so a fixed
        # list would drop unnamed lanes.
        for key, value in summary.items():
            if key.startswith('unscored_'):
                self.advantage_summary[key] = value
            elif key.startswith('teacher_'):
                self.teacher_summary[key] = value
        if self.critic is not None:
            # The critic estimator reports flags per row instead of per-lane counts, and the reward
            # it used is its own total (the critic's scores are not an ORM score column).
            self.advantage_summary['unscored_orm_rows'] = sum(summary.get('unscored_flags') or ())
            self.reward_metric.reset()
            self.reward_metric.accumulate(
                rewards={'total': list(summary.get('reward_totals') or ())},
                completion_lengths=list(kept.get('response_lengths') or ()),
            )
        self.correction.update(summary.get('rollout_correction') or {})

    def extra_metrics(self, driver: Optional[StreamingDriver] = None) -> dict:
        driver = driver if driver is not None else self.driver
        extra = self.reward_metric.calculate()
        extra.update({f'advantage/{key}': value for key, value in self.advantage_summary.items()})
        extra.update(self.teacher_summary)
        extra.update({f'rollout_correction/{key}': value for key, value in self.correction.items()})
        if self.versions:
            versions = self.versions
            extra.update(
                partial_ratio=sum(v > 0 for v in versions) / len(versions),
                max_partial_span=max(versions),
                version_span_mean=sum(versions) / len(versions),
            )
        if self.critic is not None:
            for key, value in (self.critic.calculate_metric(is_training=True) or {}).items():
                extra[{'loss': 'value_loss', 'grad_norm': 'value_grad_norm'}.get(key, key)] = value
        elif driver is not None:
            stats = driver.stats()
            extra.update(
                trainer_idle_ratio=stats['train_idle_ratio'],
                dropped_stale=stats['dropped_stale'],
                policy_version=stats['version'],
                no_slot=stats['no_slot'],
                no_slot_dropped=stats['no_slot_dropped'],
            )
        return extra

    def log_iteration(self, extra: dict) -> None:
        """Print the iteration-level head signals once per rollout iteration, before its steps."""
        if self.iteration == self._logged_iteration:
            return
        self._logged_iteration = self.iteration
        logger.info(f'iteration {self.iteration}{_head_fields(extra, _POLICY_HEAD_FIELDS)}')


def run_policy(configs: RecipeConfigs, *, output_dir: str = 'output', _save_final: bool = True) -> list[dict]:
    from twinkle.perf import Perf

    from swift.dev.builder import build_prompt_dataloader
    from swift.dev.builder.optimizer import resolve_max_grad_norm

    if configs.reward is None:
        from swift.dev.config import RewardConfig

        configs.reward = RewardConfig()
    rl, rollout, train = configs.rl, configs.rollout, configs.train
    checkpoint = configs.checkpoint
    assert rl is not None and rollout is not None and checkpoint is not None
    normalize_rl_type(rl)
    repeats = policy_replay_count(rl)
    # The prompt rows stay the loaded (arrow-backed) dataset: the estimator samples them by index and
    # the dataloader reads each row when it is drawn, so no prompt list is ever built.
    prompt_rows = load_prompt_rows(configs.dataset)
    columns = set(getattr(prompt_rows, 'column_names', ()) or ())
    teacher_view = bool({'teacher_prompt', 'teacher_images'}.intersection(columns))
    if teacher_view and not rl.teacher_model:
        rl._teacher_dynamic_self = True
    template, resource_plan, meshes = initialize_rl_devices(
        configs,
        output_dir=output_dir,
        prompt_rows=prompt_rows,
        group_requests=lambda: policy_group_requests(configs),
    )
    geometry = rollout_batch_geometry(
        configs,
        resource_plan=resource_plan,
        num_prompts=len(prompt_rows),
        num_generations=rl.num_generations,
        num_iterations=repeats,
        recipe='run_policy',
    )
    dp, train_batch_size, batch_size, max_steps, epochs = (geometry.dp, geometry.train_batch_size, geometry.batch_size,
                                                           geometry.max_steps, geometry.epochs)
    ga = train.gradient_accumulation_steps
    resources = build_policy_objects(
        configs,
        template,
        max_steps=max_steps,
        batch_size=batch_size,
        resource_plan=resource_plan,
        auxiliary_meshes=meshes,
        teacher_prompt=teacher_view,
    )
    remote = configs.distributed.mode == 'remote'
    dataloader = build_prompt_dataloader(
        prompt_rows,
        system=configs.template.system,
        seed=configs.dataset.data_seed,
        shuffle=configs.dataset.train_dataloader_shuffle,
        batch_size=geometry.generation_batch_size,
    )

    # The driver is built AFTER the resume block below: it pickles the prompt dataloader into its
    # ray actor, so the restored read position must already be on the dataloader when it is built.
    metrics = PolicyMetrics(resources.critic)

    def extra_metrics():
        # Late-bound on purpose: the driver is built after the resume block below, and the state first
        # reads this when a step is recorded.
        extra = metrics.extra_metrics(driver)
        extra.update({
            f'rollout/{key}': value
            for key, value in _spec_decode_metrics(resources.sampler, rollout).items()
        })
        # A critic run reports these per step (its value head trains every step); a critic-free run
        # aggregates them per iteration, so the step line drops them and this line carries them.
        if resources.critic is None:
            metrics.log_iteration(extra)
        return extra

    state = RolloutStepState(
        resources.model,
        train,
        padding_free=configs.template.padding_free,
        dp_balance=train.dp_balance,
        gradient_accumulation_steps=ga,
        max_steps=max_steps,
        max_grad_norm=resolve_max_grad_norm(train),
        logging_config=configs.logging,
        output_dir=output_dir,
        save_steps=checkpoint.save_steps,
        save_on_epoch_end=checkpoint.save_strategy == 'epoch',
        manual_gc=bool(configs.megatron and configs.megatron.manual_gc),
        manual_gc_steps=configs.megatron.manual_gc_steps if configs.megatron else 0,
        empty_cache_steps=train.torch_empty_cache_steps,
        extra_metrics_fn=extra_metrics,
        extra_metrics_granularity='iteration' if resources.critic is None else 'step',
        log_formatter=_policy_log_line,
    )
    if not remote:
        state.setup_rollout_metrics(
            template.performance_device_groups,
            mode='colocate' if resources.colocate else rollout.resource_mode,
            parameter_sync_step=rollout.parameter_sync_step,
            num_generations=rl.num_generations,
            attributes={
                'adv_pipeline_scope': 'policy_signal_resolution',
                'unavailable_metrics': ['perf/mfu/actor']
            },
        )
    save_knobs = build_save_knobs(
        checkpoint, configs.dataset, configs.distributed, configs.tuner, output_dir=output_dir)
    snapshot_initial_adapter(resources.model, save_knobs.initial_adapter_dir)

    def save(name, is_final=False):
        path = save_training_step(
            resources.model,
            state.handler,
            name,
            save_knobs,
            consumed_train_samples=state.global_step,
            component_states={
                'training': {
                    'micro_step': state.micro_step
                },
                # The expert stream is drawn by this loop, so its loader position is saved here.
                'chord':
                chord_loader.get_state() if chord_loader is not None else {},
                # The prompt stream is iterated by the StreamingDriver actor on its own dataloader
                # copy, so the driver's own state is what a resume hands back.
                **rollout_component_states(
                    driver,
                    resources.engine,
                    trained_rows=geometry.trained_rows(state.global_step),
                    final_driver_state=state.final_driver_state),
            },
            is_final=is_final,
            requantize_source=configs.model.model
            if resources.critic is None and not has_adapter(configs.tuner) else None,
        )
        if resources.critic is not None:
            if remote:
                resources.critic.save(
                    name,
                    save_optimizer=not (checkpoint.no_save_optim or checkpoint.save_only_model),
                    consumed_train_samples=state.global_step,
                )
            else:
                save_value_checkpoint(
                    resources.critic,
                    path,
                    checkpoint,
                    state.global_step,
                    async_save=checkpoint.async_save and not is_final,
                )
        if not remote:
            write_ckpt_args_json(
                path,
                None,
                configs.model,
                configs.template,
                configs.tuner,
                configs.quantize,
                dataset_config=configs.dataset,
                task_type=configs.model.task_type,
                rl_config=rl,
                generation_config=configs.generation)
        return path

    ema = None
    if rl.sync_ref_model and resources.reference is not None:
        from twinkle.checkpoint_engine import CheckpointEngineManager

        ema = CheckpointEngineManager(
            model=resources.model,
            sampler=resources.reference,
            mode='standalone',
            channel='ema:reference' if resources.critic is not None else 'ema',
        )
    chord_loader = build_chord_loader(configs.dataset, rl, template) if rl.chord_sft_dataset else None
    if checkpoint.resume_from_checkpoint:
        if resources.colocate:
            # The restore materializes checkpoint state on the shared device; the hand-off that frees
            # it runs only inside fit_rollout, so the engine still holds its weights at this point.
            sleep_for_rollout(resources.sampler, rollout.sleep_level)
        progress = resume_training(
            resources.model,
            checkpoint_config=checkpoint,
            distributed_config=configs.distributed,
            megatron_config=configs.megatron,
            tuner_config=configs.tuner,
            dataloader=dataloader,
        )
        state.global_step, state.micro_step = progress.global_step, progress.micro_step
        # The weight manager's saved version is back before the first publication; the driver's own
        # state waits for fit_rollout, which applies it once the restored weights are published.
        state.resume_driver_state = restore_rollout_state(progress.component_states, engine=resources.engine)
        if chord_loader is not None:
            chord_loader.load_state(progress.component_states.get('chord'))
        if resources.critic is not None:
            options = dict(resume_only_model=checkpoint.resume_only_model)
            # A LoRA policy builds a LoRA critic (policy/assembly.py build_critic); the transformers
            # resume needs the adapter name.
            if has_adapter(configs.tuner) and configs.tuner.tuner == 'lora':
                options['adapter_name'] = 'default'
            if configs.distributed.is_megatron:
                options.update(
                    no_load_optim=checkpoint.no_load_optim,
                    no_load_rng=checkpoint.no_load_rng,
                    data_parallel_random_init=bool(configs.megatron and configs.megatron.data_parallel_random_init),
                )
            value_state = resources.critic.resume_from_checkpoint(
                os.path.join(checkpoint.resume_from_checkpoint, 'value_model'), **options)
            _check_policy_value_step_alignment(state.global_step, value_state)
    # Built after the resume, so the driver starts from the restored run.
    from swift.dev.recipe.utils import resolve_driver_batch_budget
    driver = build_policy_driver(
        resources,
        configs,
        prompt_dataloader=dataloader,
        batch_size=batch_size,
        num_train_epochs=epochs,
        max_steps=resolve_driver_batch_budget(
            max_steps,
            geometry.steps_per_batch,
            resume_driver_state=state.resume_driver_state,
            global_step=state.global_step,
            batch_size=batch_size),
    )
    chord_fn = ((lambda: chord_loader.next_batch(rl.chord_sft_per_device_train_batch_size * dp))
                if chord_loader is not None else None)
    # The model's MicroBatchConfig pops these off the forward kwargs; the derivation lives in one
    # place so no config field is validated here and then never forwarded.
    batching = micro_batch_config_from(train)
    completion_log = None
    if rl.log_completions or state.tracker.logs_prompts:
        from swift.dev.builder.streaming import CONTROL_GROUP
        from swift.dev.metric import CompletionLog

        completion_log = CompletionLog(remote_group=None if remote else CONTROL_GROUP)
    if not remote:
        Perf.initialize(
            filter_perf_actors(
                dict(
                    model=resources.model,
                    value_model=resources.critic,
                    sampler=resources.sampler,
                    reference=resources.reference,
                    teacher=resources.teacher,
                )))

    completions_path = os.path.join(local_run_dir(output_dir), 'completions.jsonl') if rl.log_completions else None

    # The update fit_rollout hands each delivered rollout batch; every step it chains is public,
    # so a hand-written loop can keep or replace any of them.
    def train_batch(rows, facts):
        with perf_span('_logging'):
            if completion_log is not None:
                logged = completion_log(
                    rows,
                    step=state.global_step + 1,
                    scores=facts.get('scores'),
                    path=completions_path,
                )
                if state.tracker.logs_prompts:
                    state.tracker.log_prompts(logged, state.global_step + 1)
        reward = configs.reward
        record_reward_metric(
            facts, orm_weights=reward.orm_weights if reward is not None else None, reward_metric=metrics.reward_metric)
        targets, lengths, summary, kept = prepare_policy_batch(
            resources, configs, state, rows, facts, train_batch_size=train_batch_size, batching=batching)
        metrics.fold(summary, kept, facts.get('version_spans') or ())
        train_mini_batches(
            state,
            rl,
            targets,
            lengths,
            train_batch_size=train_batch_size,
            temperature=float(resources.sampling_params.get('temperature', 1.0)),
            repeats=repeats,
            batching_kwargs=batching,
            critic=resources.critic,
            chord_fn=chord_fn,
            ema_manager=ema,
            save=save,
            group_size=rl.num_generations if rl.rl_type == 'real' else 1,
            trained_offset=int(facts.get('replay_trained_offset') or 0),
        )

    state.handler.on_train_begin()
    try:
        if not (state.reached_max() or state.should_stop()):
            fit_rollout(
                state,
                driver,
                resources.sampler,
                resources.engine,
                rollout,
                colocate=resources.colocate,
                companion_models=(),
                train_batch=train_batch,
                save=save,
                # A plain-LoRA policy on vLLM publishes the base once and the adapter alone after that.
                merge_and_sync=not supports_synced_lora(rollout.rollout_sampler, configs.tuner),
            )
        state.handler.on_train_end()
        if _save_final:
            resources.model.wait_async_saves()
            if resources.critic is not None:
                resources.critic.wait_async_saves()
            save('checkpoint-final', is_final=True)
    finally:
        finalize_rl_resources(
            state,
            resources=resources,
            remote_run=remote,
            driver=driver,
            value_model=resources.critic,
            companions=(ema, ),
            recipe='policy',
            finish=lambda: finish_policy_metrics(state, remote=remote),
        )
    return state.history
