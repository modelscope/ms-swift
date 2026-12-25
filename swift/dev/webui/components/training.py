# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import json
import os
import threading
from typing import Any, Dict, List, Optional

from swift.dev.utils.logger import get_logger
from ..component import ComponentError, StageComponent, slot_values
from ..numeric import LaneRef, deref, is_lazy, lane_rows
from ..registry import CHECKPOINT_DEFAULT_NAME, CHECKPOINT_DEFAULT_OUTPUT_DIR

logger = get_logger()

#: One serialisation gate per model actor: the checkpoint engine's ACTIVE channel is actor-wide
#: mutable state, so concurrent manager flows on one actor must not interleave activations.
_channel_gates: Dict[int, threading.Lock] = {}


def _channel_gate(model: Any) -> threading.Lock:
    lock = _channel_gates.get(id(model))
    if lock is None:
        lock = _channel_gates[id(model)] = threading.Lock()
    return lock


def _takes_temperature(cls: Any) -> bool:
    """Whether a metric class is constructed with a ``temperature`` (the RL ratio/clip metrics)."""
    import inspect
    try:
        return 'temperature' in inspect.signature(cls.__init__).parameters
    except (TypeError, ValueError):
        return False


def _int_value(raw: Any, default: int) -> int:
    if raw in (None, ''):
        return default
    try:
        return int(raw)
    except (TypeError, ValueError):
        raise ValueError(f'expected an integer, got {raw!r}') from None


def _float_value(raw: Any, default: float) -> float:
    if raw in (None, ''):
        return default
    try:
        return float(raw)
    except (TypeError, ValueError):
        raise ValueError(f'expected a number, got {raw!r}') from None


def _cadence_gate(stage: Any, inputs: Dict[str, Any]) -> bool:
    """Whether a cadence-gated stage (weight_sync / checkpoint) fires this circle.

    ``cadence`` is in optimizer STEPS: the stage accumulates ``optimizer_steps`` from each wired
    ``step`` receipt and fires when the cumulative count crosses a new multiple of cadence.
    cadence>1 with no step receipt wired fails loudly.
    """
    cadence = _int_value(stage.params.get('cadence'), 1)
    if cadence <= 1:
        return True
    receipt = inputs.get('step')
    if not isinstance(receipt, dict):
        raise ComponentError(f'{stage.node_id}: cadence={cadence} counts optimizer steps from the wired '
                             f'step receipt; wire train_step.step -> {stage.node_id}.step')
    # Lazy per-instance state (survives the per-round receipt replacement):
    # cumulative optimizer steps seen, and the last boundary fired at.
    state = stage.__dict__.setdefault('_cadence_state', {'cumulative': 0, 'fired': 0})
    state['cumulative'] += _int_value(receipt.get('optimizer_steps'), 0)
    boundary = (state['cumulative'] // cadence) * cadence
    if boundary > state['fired']:
        state['fired'] = boundary
        return True
    return False


def _aligned_slice(value: Any, start: int, stop: int) -> Any:
    """Slice one sample-aligned loss kwarg alongside a micro batch.

    A per-sample list is sliced with the batch; a tensor / ndarray is sliced on
    its leading (sample) axis; anything else rides every micro batch whole --
    the same convention the recipes use for scalar kwargs."""
    if isinstance(value, list):
        return value[start:stop]
    if hasattr(value, 'shape') and getattr(value, 'shape', None) and len(value.shape) >= 1:
        return value[start:stop]
    return value


def _micro_slices(value: Any, bounds: List[tuple]) -> List[Any]:
    """One loss kwarg's piece per micro batch, nothing materialised in the session.

    A pending forward handle (the reference / teacher logps a ``model_forward`` handed on) is split
    in ONE remote projection: the pieces are handles too, resolved on the model's own worker when
    the loss reads them. A plain value follows the sample-aligned slice convention."""
    if is_lazy(value):
        if len(bounds) == 1:
            return [value]
        return value.split([slice(start, stop) for start, stop in bounds])
    return [_aligned_slice(value, start, stop) for start, stop in bounds]


def _loss_lane(slot: str, value: Any, node_id: str) -> Any:
    """One MODEL_OUTPUT lane's bare row sequence under the lane's slot name.

    The slot names the channel when it matches; otherwise the forward must have produced exactly
    one channel. Nothing is resolved here: the selected handle reaches the loss on the model's worker.
    """
    if isinstance(value, LaneRef):
        if slot in value.channels:
            return value.get(slot)
        if len(value.channels) == 1:
            return value.get(value.channels[0])
        raise ComponentError(f'{node_id}: a loss lane must name one channel; slot {slot!r} got {list(value.channels)}')
    if isinstance(value, dict):
        if slot in value:
            return value[slot]
        if len(value) == 1:
            return next(iter(value.values()))
        raise ComponentError(f'{node_id}: a loss lane must name one channel; slot {slot!r} got {sorted(value)}')
    return value


def _teacher_lane(value: Any, node_id: str) -> tuple:
    """The teacher forward's channel as ``(loss kwarg, rows)``: logits bind GKD-style
    distillation, logps the SDAR/RLSD signal -- selected by name, logits first."""
    if not isinstance(value, (LaneRef, dict)):
        return 'teacher_logits', value
    names = value.channels if isinstance(value, LaneRef) else tuple(value)
    for key, channel in (('teacher_logits', 'logits'), ('teacher_logps', 'logps')):
        if channel in names:
            return key, lane_rows(value, (channel, ), node_id, 'a teacher lane')
    raise ComponentError(f'{node_id}: a teacher lane carries a logits or logps channel; got {list(names)}')


class TrainStepStage(StageComponent):
    """train_step: real forward_backward + optimizer step.

    The objective arrives wired on the loss port; optimizer and encoding rule are params here.
    The loss registers once under ``train:<node_id>``; the optimizer is configured once with the
    total horizon. Reference / teacher forwards and explicit ``lanes`` slots are the only
    supplementary loss kwargs, handed on as handles (never resolved in the session). Input must
    be encoded features / trajectories; raw rows are refused. The ``model`` output carries the
    trained model reference forward.
    """

    type = 'train_step'

    def _configure_optimizer(self, model: Any) -> None:
        """The update rule, built ONCE on the wired model with the TOTAL
        horizon (per-click budgets never reconfigure the scheduler)."""
        if getattr(self, '_optimizer_built', False):
            return
        from swift.dev.builder.optimizer import configure_optimizer
        from swift.dev.config import DistributedConfig
        kv = {
            'optim': self.params.get('optim', 'adamw'),
            'learning_rate': self.params.get('lr', 1e-5),
            'lr_scheduler': self.params.get('lr_scheduler_type', 'cosine'),
            'warmup_ratio': self.params.get('warmup_ratio', 0.05),
            'weight_decay': self.params.get('weight_decay', 0.0),
        }
        # optimizer_config carries further NATIVE TrainConfig field spellings;
        # _fill fails loudly on a name that is not a real field.
        kv.update(dict(self.params.get('optimizer_config') or {}))
        num_training_steps = _int_value(self.params.get('num_training_steps', 1000), 1000)
        from .resources import _configs, _fill
        train_config = _fill(_configs().TrainConfig, {k: v for k, v in kv.items() if v is not None}, self.node_id)
        distributed_config = getattr(model, 'distributed_config', None)
        if not isinstance(distributed_config, DistributedConfig):
            distributed_config = None
        configure_optimizer(
            model, train_config, num_training_steps=num_training_steps, distributed_config=distributed_config)
        self._optimizer_built = True

    def _register_metrics(self, model: Any) -> None:
        """The ``metrics`` param, registered ONCE next to the loss.

        Names resolve in ``twinkle.metric``; dev-only metric classes resolve from ``swift.dev.metric``
        and are passed as class objects (by name they would not exist worker-side). A remote handle
        installs by name only, so a dev metric there fails loudly.
        """
        names = [str(name) for name in (self.params.get('metrics') or [])]
        if not names or getattr(self, '_metrics_registered', False):
            return
        import twinkle.metric as twinkle_metrics

        import swift.dev.metric as dev_metrics
        for name in names:
            cls = getattr(twinkle_metrics, name, None) or getattr(dev_metrics, name, None)
            if cls is None:
                raise ComponentError(f'{self.node_id}: unknown metric {name!r}; expected a twinkle.metric or '
                                     'swift.dev.metric class name')
            # Metrics taking a temperature read the SAME value the forward logps are taken at;
            # a metric without that parameter is constructed plainly.
            kwargs = {}
            if _takes_temperature(cls):
                kwargs['temperature'] = float(self.params.get('temperature') or 1.0)
            if self.remote_target is not None:
                if not hasattr(twinkle_metrics, name):
                    raise ComponentError(
                        f'{self.node_id}: metric {name!r} is dev-only and cannot be installed on a served '
                        'model by name; run this node on a local / cluster resource')
                model.add_metric(name, is_training=True, **kwargs)
            else:
                model.add_metric(cls, is_training=True, **kwargs)
        self._metrics_registered = True

    def _features(self, data: Any) -> List[Any]:
        """The batch as the forward's feature list -- the encode node's (or a rollout's) layout verbatim.

        Raw standard rows are refused by name: encoding is the ``encode`` node's job, so the two
        consumers can never disagree on it."""
        from .resources import is_encoded
        items = data if isinstance(data, list) else ((data or {}).get('rows', []) if isinstance(data, dict) else [])
        if not is_encoded(items):
            raise ComponentError(
                f'{self.node_id}: train_step needs encoded features or rollout trajectories on its batch '
                'port; wire an encode node (or the rollout) -- raw rows are not encoded here')
        return list(items)

    def invoke(self, inputs: Dict[str, Any], batch: Any) -> Dict[str, Any]:
        model = inputs.get('model')
        if model is None:
            raise ComponentError(f'{self.node_id}: train_step needs a wired model')
        loss = inputs.get('loss')
        if loss is None:
            raise ComponentError(f'{self.node_id}: train_step needs a wired loss (a loss node)')
        # A LIST port value wins over the positional batch; its per-row handles are dereferenced
        # HERE (the micro-batch plan needs the row count). Forward payloads ride lanes as handles.
        port_batch = inputs.get('batch')
        data = batch if port_batch is None else deref(port_batch)
        features = self._features(data)
        if not isinstance(features, list):
            features = [features]
        if not features:
            raise ComponentError(f'{self.node_id}: the encoded batch is empty')
        # Standard training targets ride the trajectories and lift in the model's forward; only
        # reference / teacher forwards and explicit lane slots become loss kwargs here.
        loss_kwargs: Dict[str, Any] = {}
        for slot, value in (inputs.get('lanes') or []):
            if value is not None:
                loss_kwargs[str(slot)] = _loss_lane(str(slot), value, self.node_id)
        reference = inputs.get('reference')
        if reference is not None:
            loss_kwargs['ref_logps'] = _loss_lane('logps', reference, self.node_id)
        teacher = inputs.get('teacher')
        if teacher is not None:
            key, lane = _teacher_lane(teacher, self.node_id)
            loss_kwargs[key] = lane
        ga = _int_value(self.params.get('gradient_accumulation_steps'), 1)
        micro = _int_value(self.params.get('micro_batch_size'), 1)
        max_grad_norm = _float_value(self.params.get('max_grad_norm'), 1.0)
        loss_key = f'train:{self.node_id}'
        if not getattr(self, '_loss_registered', False):
            set_loss = getattr(model, 'set_loss', None)
            if not callable(set_loss):
                raise ComponentError(f'{self.node_id}: model exposes no set_loss()')
            from swift.dev.builder.remote import RemoteLossSpec, RemoteModel
            if isinstance(model, RemoteModel):
                # A served model installs the loss by NAME + scalar kwargs; everything registered
                # here crosses HTTP as strings and scalars.
                if not isinstance(loss, RemoteLossSpec):
                    raise ComponentError(f'{self.node_id}: a remote train_step needs a remote-compatible loss '
                                         '(a loss node under a remote resource produces the class-name spec); '
                                         'an in-process loss object cannot cross HTTP.')
                set_loss(loss.name, loss_key=loss_key, **loss.kwargs)
                model.add_metric('LossMetric', is_training=True, loss_key=loss_key)
            else:
                set_loss(loss, loss_key=loss_key)
                # A keyed loss disables the model's default LossMetric, so a keyed LossMetric rides
                # the same registration; without it calculate_metric reports nothing.
                from twinkle.metric import LossMetric
                model.add_metric(LossMetric, is_training=True, loss_key=loss_key)
            self._loss_registered = True
            self._register_metrics(model)
        self._configure_optimizer(model)
        from twinkle.processor.tasks import get_task_spec

        from swift.dev.recipe.utils import backend_owns_gradient_accumulation, is_grad_sync_boundary

        # The forward task follows the model's task_type; a value loss forces the value task.
        # Tasks marked micro_batchable=False submit the whole batch as one forward.
        model_kv = dict(self.params.get('model_config') or {})
        task_type = str(model_kv.get('task_type') or 'causal_lm')
        if bool(getattr(loss, 'require_values', False)):
            forward_task = 'value'
        elif task_type != 'causal_lm':
            forward_task = task_type
        else:
            forward_task = None
        if not get_task_spec(forward_task).micro_batchable and micro < len(features):
            micro = len(features)
        temperature = self.params.get('temperature')
        temperature = float(temperature) if temperature not in (None, '') else 1.0
        task_kwargs = {'task': forward_task} if forward_task else {}
        if temperature != 1.0:
            # The sampling temperature the forward logps are read at (the recipes pass
            # ``sampling_params.temperature``); the graph validator keeps it equal to the sampler's.
            task_kwargs['temperature'] = temperature
        optimizer_steps = 0
        metrics = None
        if backend_owns_gradient_accumulation(model):
            # Megatron slices one update batch and accumulates its gradients in forward_backward.
            model.forward_backward(
                inputs=features,
                loss_key=loss_key,
                micro_batch_size=micro or None,
                return_outputs=False,
                **task_kwargs,
                **loss_kwargs)
            metrics = model.clip_grad_and_step(
                max_grad_norm=max_grad_norm, gradient_accumulation_steps=1, return_metrics=True)
            optimizer_steps = 1
        else:
            bounds = [(start, min(start + micro, len(features))) for start in range(0, len(features), micro)]
            pieces = {key: _micro_slices(value, bounds) for key, value in loss_kwargs.items()}
            for index, (start, stop) in enumerate(bounds):
                mini_kwargs = {key: part[index] for key, part in pieces.items()}
                self._micro_step = getattr(self, '_micro_step', 0) + 1
                # not sync: a worker-side failure surfaces at the next call on the model handle
                # (twinkle's unread-result check).
                model.forward_backward(
                    inputs=features[start:stop],
                    loss_key=loss_key,
                    gradient_accumulation_steps=ga,
                    return_outputs=False,
                    **task_kwargs,
                    **mini_kwargs)
                if is_grad_sync_boundary(self._micro_step, ga):
                    optimizer_steps += 1
                    metrics = model.clip_grad_and_step(
                        max_grad_norm=max_grad_norm, gradient_accumulation_steps=ga, return_metrics=True)
                else:
                    model.clip_grad_and_step(max_grad_norm=max_grad_norm, gradient_accumulation_steps=ga)
        metric_row = None
        if metrics is not None:
            # The clip result carries the step's failure (including a failed forward/backward
            # dependency); surface it instead of mistaking it for a metric read error.
            metric_row = metrics.result() if callable(getattr(metrics, 'result', None)) else metrics
        metric = getattr(model, 'calculate_metric', None)
        if metric_row is None and callable(metric):
            try:
                metric_row = metric(True)
            except Exception as exc:  # noqa
                # A metric read-back failure must not fail the finished step, but it must stay
                # visible in the log.
                logger.warning('%s: calculate_metric failed: %r', self.node_id, exc)
                metric_row = None

        # The curve lives on the component (receipts are replaced every round); the x axis is
        # cumulative optimizer steps. Native metrics return numbers as STRINGS -- coerce them.
        def _numeric(value: Any) -> Any:
            if isinstance(value, bool):
                return None
            if isinstance(value, (int, float)):
                return value
            if isinstance(value, str):
                try:
                    return float(value)
                except ValueError:
                    return None
            return None

        history = getattr(self, '_metric_history', None)
        if history is None:
            history = self._metric_history = []
        self._steps_done = getattr(self, '_steps_done', 0) + optimizer_steps
        scalars: Dict[str, Any] = {}
        if isinstance(metric_row, dict):
            for key, value in metric_row.items():
                number = _numeric(value)
                if number is not None:
                    scalars[str(key)] = number
        if scalars:
            point = {'optimizer_steps': self._steps_done, **scalars}
            history.append(point)
        return {
            'step': {
                'status': 'completed',
                'optimizer_steps': optimizer_steps,
                'micro_step': getattr(self, '_micro_step', 0)
            },
            'model': model,
            'optimizer_steps': optimizer_steps,
            'then': {
                'done': True
            },
            'metric': {
                'values': scalars,
                'history': list(history)
            } if scalars else None
        }


class WeightSyncStage(StageComponent):
    """Push the trained weights into every wired sampler, for real.

    The push runs inside this invoke through a resident CheckpointEngineManager per
    (model, sampler) pair -- bucketed device-to-device transfer over the ray channel.
    The manager's channel state (base_sync_done) must survive across pushes.
    """

    type = 'weight_sync'

    def invoke(self, inputs: Dict[str, Any], batch: Any) -> Dict[str, Any]:
        if not _cadence_gate(self, inputs):
            return {'sync': {'state': 'skipped', 'reason': 'cadence'}}
        model = inputs.get('model')
        targets = slot_values(inputs.get('targets'))
        if model is None or not targets:
            raise ComponentError(f'{self.node_id}: weight_sync needs a wired source model and target samplers')
        for target in targets:
            # One model actor's checkpoint channels flow strictly in turn (see
            # _channel_gates above): the gate spans the whole manager flow.
            with _channel_gate(model):
                self._manager_for(model, target).sync_weights(merge_and_sync=True)
        return {'sync': {'state': 'completed', 'targets': [getattr(t, 'name', str(i)) for i, t in enumerate(targets)]}}

    def _manager_for(self, model: Any, target: Any) -> Any:
        """One resident sync engine per (model, sampler) pair, in every mode.

        Under mode='remote' the sync is the server's own store hand-off (``RemoteWeightSync``).
        ``sync_config`` names the engine constructor's own fields; unknown names are refused,
        and a remote pair has no local engine to configure.
        """
        managers = getattr(self, '_managers', None)
        if managers is None:
            managers = self._managers = {}
        manager = managers.get((id(model), id(target)))
        if manager is None:
            from swift.dev.builder.remote import RemoteModel, RemoteWeightSync

            sync_config = dict(self.params.get('sync_config') or {})
            if isinstance(model, RemoteModel):
                if sync_config:
                    raise ComponentError(
                        f'{self.node_id}: sync_config does not apply to a remote model: its sync is the '
                        "server's own store hand-off, with no local engine to configure")
                manager = RemoteWeightSync(model, target)
            else:
                from twinkle.checkpoint_engine import CheckpointEngineManager

                from .resources import _reject_unknown_kwargs
                _reject_unknown_kwargs(CheckpointEngineManager, sync_config, self.node_id, 'weight_sync sync_config')
                manager = CheckpointEngineManager(model=model, sampler=target, **sync_config)
            managers[(id(model), id(target))] = manager
        return manager


class WeightAverageStage(StageComponent):
    """weight_average: copy or EMA-blend from one explicit model into another.

    The target's role is never hardcoded; copy goes through the torch state_dict pair, EMA
    through a resident CheckpointEngineManager over the (policy, reference) pair.
    """

    type = 'weight_average'

    def invoke(self, inputs: Dict[str, Any], batch: Any) -> Dict[str, Any]:
        source = inputs.get('source')
        target = inputs.get('target')
        if source is None or target is None:
            raise ComponentError(f'{self.node_id}: weight_average needs source and target')
        from swift.dev.builder.remote import RemoteModel

        if isinstance(source, RemoteModel) or isinstance(target, RemoteModel):
            # Copy/EMA read in-process state dicts and rank-local channels; a remote pair has
            # neither. Fail loudly instead of degrading.
            raise ComponentError(f'{self.node_id}: weight_average needs in-process model pairs; a remote '
                                 'served-model pair has no local state dict or transfer channel to blend. Run '
                                 'on a local / cluster resource, or drop the node.')
        mode = str(self.params.get('mode', 'ema') or 'ema')
        alpha = float(self.params.get('alpha', '0.9') or 0.9)
        if mode == 'copy':
            sync = getattr(target, 'load_state_dict', None)
            state = getattr(source, 'state_dict', None)
            if callable(sync) and callable(state):
                sync(state())
                return {'sync': {'state': 'completed'}}
            raise ComponentError(f'{self.node_id}: copy mode needs state_dict/load_state_dict')
        if mode != 'ema':
            raise ComponentError(f'{self.node_id}: unknown weight_average mode {mode!r}')
        # One model actor's checkpoint channels flow strictly in turn (see
        # _channel_gates above): the gate spans the whole manager flow.
        with _channel_gate(source):
            self._manager_for(source, target).sync_ema(alpha)
        return {'sync': {'state': 'completed'}}

    def _manager_for(self, source: Any, target: Any) -> Any:
        """One resident CheckpointEngineManager per (source, target) pair, on
        its own channel so an EMA pair never shares transport state with the
        rollout weight-sync channel."""
        managers = getattr(self, '_managers', None)
        if managers is None:
            managers = self._managers = {}
        manager = managers.get((id(source), id(target)))
        if manager is None:
            from twinkle.checkpoint_engine import CheckpointEngineManager
            manager = CheckpointEngineManager(model=source, sampler=target, channel=f'ema:{self.node_id}')
            managers[(id(source), id(target))] = manager
        return manager


def _saved_base_model(path: str) -> Optional[str]:
    """The base an adapter checkpoint folds into, read off the checkpoint's own records.

    Only local directories can be read: a remote save reports a ``twinkle://`` URI whose files
    live on the server, so there is nothing to open here.
    """
    if not path or '://' in path or not os.path.isdir(path):
        return None
    adapter_config = os.path.join(path, 'adapter_config.json')
    if os.path.isfile(adapter_config):
        try:
            with open(adapter_config) as f:
                base = json.load(f).get('base_model_name_or_path')
            if base:
                return str(base)
        except (OSError, ValueError):
            pass
    return None


def _checkpoint_artifact(path: str, model: Any) -> Dict[str, Any]:
    """The saved checkpoint as an ARTIFACT value: its path, and the base an adapter in it folds into.

    ``model_id`` is the origin the model loaded; under ray the driver-side handle never runs
    ``__init__`` so the attribute may be None -- fall back to the adapter checkpoint's own
    ``base_model_name_or_path`` record.
    """
    artifact: Dict[str, Any] = {'path': path, 'format': 'native'}
    model_id = getattr(model, 'model_id', None) or _saved_base_model(path)
    if model_id:
        artifact['model_id'] = str(model_id)
    return artifact


class CheckpointStage(StageComponent):
    """Persist the real weights and training state; the artifact path is the
    one the model's own save() reports (its return value IS the truth --
    never a path the caller guesses)."""

    type = 'checkpoint'

    def invoke(self, inputs: Dict[str, Any], batch: Any) -> Dict[str, Any]:
        if not _cadence_gate(self, inputs):
            return {'artifact': {'state': 'skipped', 'reason': 'cadence'}}
        model = inputs.get('model')
        if model is None:
            raise ComponentError(f'{self.node_id}: checkpoint needs a wired model')
        save = getattr(model, 'save_checkpoint', None) or getattr(model, 'save', None)
        if not callable(save):
            raise ComponentError(f'{self.node_id}: model exposes no save surface')
        name = str(self.params.get('name') or CHECKPOINT_DEFAULT_NAME)
        # profile='training' means resumable: carry the optimizer state. Default 'model' keeps
        # the weights-only save.
        save_optimizer = str(self.params.get('profile') or 'model') == 'training'
        from swift.dev.builder.remote import RemoteModel
        if isinstance(model, RemoteModel):
            # mode='remote': the server owns the store; the save carries only name + optimizer flag
            # (no output_dir). The response's twinkle:// URI / server dir ARE the artifact.
            response = save(name, save_optimizer=save_optimizer)
            twinkle_path = str(getattr(response, 'twinkle_path', '') or '')
            checkpoint_dir = str(getattr(response, 'checkpoint_dir', '') or '')
            if not twinkle_path and not checkpoint_dir:
                raise ComponentError(f'{self.node_id}: the served model reported no checkpoint from save()')
            # ``model_id`` is the origin the model loaded (the base an adapter folds into): the
            # artifact is self-describing, so a downstream merge needs no path spelled by hand.
            artifact: Dict[str, Any] = _checkpoint_artifact(twinkle_path or checkpoint_dir, model)
            if checkpoint_dir:
                artifact['checkpoint_dir'] = checkpoint_dir
            logger.info(f'{self.node_id}: remote checkpoint saved as {twinkle_path} '
                        f'(server dir {checkpoint_dir})')
            return {'artifact': artifact}
        output_dir = str(self.params.get('output_dir') or CHECKPOINT_DEFAULT_OUTPUT_DIR)
        os.makedirs(output_dir, exist_ok=True)
        path = save(name, output_dir=output_dir, save_optimizer=save_optimizer)
        path = str(path or os.path.join(output_dir, name))
        if not os.path.exists(path):
            raise ComponentError(f'{self.node_id}: save reported no artifact at {path}')
        # Capability probe: a model carrying a detached task head must persist it beside the
        # checkpoint or the saved / merged model cannot score.
        sidecar = getattr(model, 'save_scoring_head_sidecar', None)
        if callable(sidecar) and self.remote_target is None:
            # "No worker wrote it" (a headless model) is a normal answer, not a failure.
            sidecar(path)
        return {'artifact': _checkpoint_artifact(path, model)}
