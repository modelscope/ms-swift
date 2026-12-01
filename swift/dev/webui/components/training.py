# Copyright (c) ModelScope Contributors. All rights reserved.
"""Training-side bindings: the real forward_backward / step / publish / save.

Contract highlights (see the plan's training and publish sections):

- ``train_step`` runs real ``forward_backward`` per micro batch, the GA
  boundary, ``clip_grad_and_step``; ``optimizer_steps`` counts only real
  optimizer completions. Partial mutation errors keep their completed marks --
  no transparent rollback is promised.
- ``weight_sync`` pushes the trained weights into every wired sampler inside
  its own invoke, through a resident CheckpointEngineManager per
  (model, sampler) pair -- the disaggregated shape's sync point (native
  bucketed device-to-device transfer over the ray channel).
- ``weight_average`` copies or EMA-blends between two explicit models through
  the native transfer surface; the target's role is never hardcoded.
"""
from __future__ import annotations

import json
import logging
import os
import threading
from typing import Any, Dict, List, Optional

from ..component import ComponentError, StageComponent, slot_values
from ..numeric import LaneRef, deref, is_lazy, lane_rows
from ..registry import CHECKPOINT_DEFAULT_NAME, CHECKPOINT_DEFAULT_OUTPUT_DIR

logger = logging.getLogger(__name__)

#: One serialisation gate per model actor (keyed by the resident proxy's id).
#: The checkpoint engine's ACTIVE channel is actor-wide mutable state: the
#: activate call selects it and the data calls (prepare/init/send/receive)
#: consume the selection. Two manager flows driving one actor concurrently
#: (a canvas wave runs weight_average and weight_sync together when the graph
#: declares them independent) interleave an activation inside the other
#: channel's flow: the send runs on the WRONG engine and the receiver waits
#: forever on a socket nobody publishes to. The recipe driver is sequential
#: and never exposes this; the wave is parallel, so the flows gate here.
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

    ``cadence`` is declared in optimizer STEPS, so the stage accumulates the
    ``optimizer_steps`` of each wired ``step`` receipt and fires only when the
    cumulative count crosses a new multiple of cadence: a 9-step loop with
    cadence=3 publishes / saves at steps 3, 6 and 9, not every circle. A
    cadence of 1 (the default) always fires, which keeps a graph that never set
    the knob -- and the GRPO circle's every-round weight push -- unchanged.

    cadence>1 with no step receipt wired fails loudly: the gate would have no
    step count to divide, and silently firing every circle is exactly the
    dead-parameter behaviour the cadence knob must not have.
    """
    cadence = _int_value(stage.params.get('cadence'), 1)
    if cadence <= 1:
        return True
    receipt = inputs.get('step')
    if not isinstance(receipt, dict):
        raise ComponentError(
            f'{stage.node_id}: cadence={cadence} counts optimizer steps from the wired '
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

    A lane is a forward's whole output (a :class:`LaneRef`: the handle plus the declared channel
    names). The slot names the channel when it matches (``ref_logps`` reads the ``logps``
    channel); otherwise the forward must have produced exactly one channel -- its rows become the
    loss kwarg (the loss's pad-and-align iterates SAMPLES; a dict would iterate the dict's KEYS).
    Nothing is resolved here: the selected handle reaches the loss on the model's worker."""
    if isinstance(value, LaneRef):
        if slot in value.channels:
            return value.get(slot)
        if len(value.channels) == 1:
            return value.get(value.channels[0])
        raise ComponentError(
            f'{node_id}: a loss lane must name one channel; slot {slot!r} got {list(value.channels)}')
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

    The objective arrives WIRED on the loss port (a loss node's resident
    object); the optimizer and the encoding rule are PARAMS on this node.
    The loss instance is registered ONCE per node on the model's own loss
    registry under ``train:<node_id>`` (the same registry any model_forward
    probe uses with its own key), and the optimizer is configured ONCE on
    the wired model with the total horizon. The training targets lift off
    the trajectories themselves (the model's own rollout-feature lift); the
    wired reference / teacher forwards and the explicit ``lanes`` slots are
    the only supplementary loss kwargs, handed on as handles (never resolved
    in the session). The input is encoded features / trajectories -- an
    ``encode`` node's output; raw rows are refused. The ``model`` output carries
    the trained model reference forward (an identity downstream effects
    consume instead of an actor fan-out)."""

    type = 'train_step'

    def _configure_optimizer(self, model: Any) -> None:
        """The update rule, built ONCE on the wired model with the TOTAL
        horizon (per-click budgets never reconfigure the scheduler)."""
        if getattr(self, '_optimizer_built', False):
            return
        from swift.dev.builder.optimizer import configure_optimizer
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
        train_config = _fill(_configs().TrainConfig,
                             {k: v for k, v in kv.items() if v is not None},
                             self.node_id)
        configure_optimizer(model, train_config, num_training_steps=num_training_steps)
        self._optimizer_built = True

    def _register_metrics(self, model: Any) -> None:
        """The ``metrics`` param, registered ONCE next to the loss (the recipes' ``configure_*_metric``).

        A name resolves inside ``twinkle.metric`` by class name (``construct_class`` on the worker);
        the dev-only metric classes (``DecisionScoringMetric``) resolve from ``swift.dev.metric`` and
        are passed as the class object -- by name they would not exist worker-side. The remote
        (served-model) handle installs by name only, so a dev metric there fails loudly by name.
        """
        names = [str(name) for name in (self.params.get('metrics') or [])]
        if not names or getattr(self, '_metrics_registered', False):
            return
        import twinkle.metric as twinkle_metrics
        import swift.dev.metric as dev_metrics
        for name in names:
            cls = getattr(twinkle_metrics, name, None) or getattr(dev_metrics, name, None)
            if cls is None:
                raise ComponentError(
                    f'{self.node_id}: unknown metric {name!r}; expected a twinkle.metric or '
                    'swift.dev.metric class name')
            # Metrics that report at the sampling temperature (the recipes' ``configure_rl_metrics``)
            # read the SAME value the forward logps are taken at; a metric without that parameter
            # (loss / accuracy / decision scoring) is constructed plainly.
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
        # The training rows ride the wired batch PORT when the frame source
        # delivers a grouped object (the challenger's ChallengeBatch: its
        # port projection is the flattened lane) or projects its last batch
        # (the streaming driver); the positional batch is the loader shape,
        # whose port value is the resident DataLoader object itself. A LIST
        # port value wins -- including a stash-delivered list of per-row
        # handles, dereferenced member by member HERE: the rows (text, token
        # ids, per-token targets) are the recipes' own driver-side load, and
        # the micro-batch plan needs their count. Forward payloads (logps /
        # logits) are NOT rows: they ride the reference / teacher / lanes
        # ports as handles and are resolved on the model's worker.
        port_batch = inputs.get('batch')
        data = batch if port_batch is None else deref(port_batch)
        features = self._features(data)
        if not isinstance(features, list):
            features = [features]
        if not features:
            raise ComponentError(f'{self.node_id}: the encoded batch is empty')
        # The supplementary loss kwargs: the standard training targets (advantages /
        # returns / old_logps / ...) ride the trajectories and lift in the model's
        # forward -- only the reference / teacher forwards and the EXPLICIT lane
        # slots (custom-formula losses) become kwargs here.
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
                # A served model installs the loss by NAME + scalar kwargs (a remote loss node's
                # resident IS that spec); the keyed registration rides the kwargs the
                # server-side set_loss pops, and the keyed LossMetric rides its NAME the same
                # way -- everything the canvas registers here crosses HTTP as strings and
                # scalars.
                if not isinstance(loss, RemoteLossSpec):
                    raise ComponentError(
                        f'{self.node_id}: a remote train_step needs a remote-compatible loss '
                        '(a loss node under a remote resource produces the class-name spec); '
                        'an in-process loss object cannot cross HTTP.')
                set_loss(loss.name, loss_key=loss_key, **loss.kwargs)
                model.add_metric('LossMetric', is_training=True, loss_key=loss_key)
            else:
                set_loss(loss, loss_key=loss_key)
                # A keyed loss DISABLES the model's default LossMetric (the metric
                # dispatcher only accumulates a metric whose key matches the
                # forward's), so one keyed LossMetric rides the same registration:
                # without it calculate_metric reports nothing and the loss stays
                # invisible in the node's preview. The same keyed-metric pattern
                # ``configure_rl_metrics`` applies for the algorithm metrics.
                from twinkle.metric import LossMetric
                model.add_metric(LossMetric, is_training=True, loss_key=loss_key)
            self._loss_registered = True
            self._register_metrics(model)
        self._configure_optimizer(model)
        from swift.dev.recipe.utils import backend_owns_gradient_accumulation, is_grad_sync_boundary
        from twinkle.processor.tasks import get_task_spec
        # The forward task follows the model's task_type (the recipes' ``forward_task =
        # template.task_type``): a seq_cls / embedding / reranker / decision head runs its own
        # readout, not the causal_lm logits. A value loss still forces the value task (the PPO
        # critic flag). Tasks the registry marks ``micro_batchable=False`` (embedding, decision)
        # submit the whole batch as one forward: sample-level splitting desynchronises a readout.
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
        if backend_owns_gradient_accumulation(model):
            # Megatron internalises the micro-batch schedule: the feature LIST
            # is the micro-batch plan (GA = its length), so one call is one
            # optimizer step; loss kwargs are sliced worker-side by the loss's
            # own micro_batch_kwargs.
            model.forward_backward(inputs=features, loss_key=loss_key,
                                    micro_batch_size=micro or None,
                                    **task_kwargs,
                                    **loss_kwargs)
            model.clip_grad_and_step(max_grad_norm=max_grad_norm)
            optimizer_steps = 1
        else:
            bounds = [(start, min(start + micro, len(features))) for start in range(0, len(features), micro)]
            pieces = {key: _micro_slices(value, bounds) for key, value in loss_kwargs.items()}
            for index, (start, stop) in enumerate(bounds):
                mini_kwargs = {key: part[index] for key, part in pieces.items()}
                self._micro_step = getattr(self, '_micro_step', 0) + 1
                # forward_backward / clip_grad_and_step are declared sync=True on both
                # backends: a worker-side failure raises at the call itself -- a step
                # never silently no-ops behind an unread handle.
                model.forward_backward(inputs=features[start:stop], loss_key=loss_key,
                                        gradient_accumulation_steps=ga,
                                        **task_kwargs,
                                        **mini_kwargs)
                model.clip_grad_and_step(max_grad_norm=max_grad_norm,
                                         gradient_accumulation_steps=ga)
                if is_grad_sync_boundary(self._micro_step, ga):
                    optimizer_steps += 1
        metric_row = None
        metric = getattr(model, 'calculate_metric', None)
        if callable(metric):
            try:
                metric_row = metric(True)
            except Exception as exc:  # noqa
                # A metric read-back failure must not fail the finished step,
                # but it must stay visible: a silent None here reads as "the
                # training produced no loss" in the node's preview.
                logger.warning('%s: calculate_metric failed: %r', self.node_id, exc)
                metric_row = None
        # The curve lives on the component instance: the receipt is replaced
        # every round, the history must survive it. The x axis is CUMULATIVE
        # optimizer steps (a GA-wrapped round counts its real steps); every
        # scalar calculate_metric reports rides the same lane, so algorithm
        # metrics plot next to the loss without a second channel. The native
        # metrics return numbers as STRINGS ('%.5f' formatting) -- coerce, the
        # curve needs values the SVG axis can scale.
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
        return {'step': {'status': 'completed', 'optimizer_steps': optimizer_steps,
                         'micro_step': getattr(self, '_micro_step', 0)},
                'model': model,
                'optimizer_steps': optimizer_steps,
                'then': {'done': True},
                'metric': {'values': scalars, 'history': list(history)} if scalars else None}


class WeightSyncStage(StageComponent):
    """Push the trained weights into every wired sampler, for real.

    The session is disaggregated: every sampler owns its own DeviceGroup, so
    the push runs inside this stage's own invoke through the native
    CheckpointEngineManager -- bucketed device-to-device transfer over the
    ray channel, the same surface the disaggregated recipes use. The
    streaming driver's publish window is the on-the-fly sync path and rides
    the driver itself; deferring to it from here would require a
    model-attached driver handle this graph never wires. Each (model,
    sampler) pair keeps one resident manager: its channel state
    (base_sync_done) must survive across pushes.
    """

    type = 'weight_sync'

    def invoke(self, inputs: Dict[str, Any], batch: Any) -> Dict[str, Any]:
        if not _cadence_gate(self, inputs):
            return {'sync': {'state': 'skipped', 'reason': 'cadence'}}
        model = inputs.get('model')
        targets = slot_values(inputs.get('targets'))
        if model is None or not targets:
            raise ComponentError(
                f'{self.node_id}: weight_sync needs a wired source model and target samplers')
        for target in targets:
            # One model actor's checkpoint channels flow strictly in turn (see
            # _channel_gates above): the gate spans the whole manager flow.
            with _channel_gate(model):
                self._manager_for(model, target).sync_weights(merge_and_sync=True)
        return {'sync': {'state': 'completed',
                         'targets': [getattr(t, 'name', str(i)) for i, t in enumerate(targets)]}}

    def _manager_for(self, model: Any, target: Any) -> Any:
        """One resident sync engine per (model, sampler) pair, in every mode.

        mode='remote': the pair is (client handle, served sampler) with no local ranks to
        carry a device-to-device channel, so the sync is the server's own store hand-off
        (``RemoteWeightSync``: save a sampler-serving checkpoint, stamp the returned
        ``twinkle://`` URI onto the client sampler) -- the same face the recipes drive their
        remote engines with, so this stage's call sites are mode-blind.

        ``sync_config`` names the engine constructor's own fields (sync_backend,
        rpc_timeout, ...), read when the engine is built; an unknown name is
        refused there. A remote pair has no local engine to configure.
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

    The target's role is never hardcoded (reference, teacher, value...); the
    transfer rides the native surfaces: copy goes through the torch
    state_dict pair, EMA through a resident CheckpointEngineManager over the
    (policy, reference) pair -- the same channel the PPO recipe builds, its
    bucketed transfer running device-to-device over the ray channel."""

    type = 'weight_average'

    def invoke(self, inputs: Dict[str, Any], batch: Any) -> Dict[str, Any]:
        source = inputs.get('source')
        target = inputs.get('target')
        if source is None or target is None:
            raise ComponentError(f'{self.node_id}: weight_average needs source and target')
        from swift.dev.builder.remote import RemoteModel

        if isinstance(source, RemoteModel) or isinstance(target, RemoteModel):
            # The copy/EMA transfers read in-process state dicts and rank-local channels; a
            # remote pair has neither (the CLI's validate refuses sync_ref_model under remote
            # for the same gap). Fail loudly instead of degrading.
            raise ComponentError(
                f'{self.node_id}: weight_average needs in-process model pairs; a remote '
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
            manager = CheckpointEngineManager(
                model=source, sampler=target, channel=f'ema:{self.node_id}')
            managers[(id(source), id(target))] = manager
        return manager


def _saved_base_model(path: str) -> Optional[str]:
    """The base an adapter checkpoint folds into, read off the checkpoint's own records.

    Only local directories can be read: a remote save reports a ``twinkle://`` URI whose files
    live on the server, so there is nothing to open here.
    """
    if not path or '://' in path or not os.path.isdir(path):
        return None
    adapter_config = os.path.join(path, "adapter_config.json")
    if os.path.isfile(adapter_config):
        try:
            with open(adapter_config) as f:
                base = json.load(f).get("base_model_name_or_path")
            if base:
                return str(base)
        except (OSError, ValueError):
            pass
    return None


def _checkpoint_artifact(path: str, model: Any) -> Dict[str, Any]:
    """The saved checkpoint as an ARTIFACT value: its path, and the base an adapter in it folds into.

    ``model_id`` is the origin the model loaded. The handle attribute cannot be the sole source:
    the training models do set it in ``__init__`` (twinkle ``TransformersModel`` / ``MegatronModel``),
    but under ray the driver-side handle never runs ``__init__``, so reading it there yields None
    and every ckpt->merge chain refused with "the wired ARTIFACT records none" -- even though an
    adapter checkpoint on disk names its own base (PEFT's ``base_model_name_or_path``). Fall back
    to that record. Only adapters are merged, so only the adapter record is read.
    """
    artifact: Dict[str, Any] = {'path': path, 'format': 'native'}
    model_id = getattr(model, "model_id", None) or _saved_base_model(path)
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
        # profile='training' means the checkpoint must be resumable: carry the
        # optimizer state. Default 'model' keeps the weights-only save (small,
        # deploy-oriented) that profiles without training semantics expect.
        save_optimizer = str(self.params.get('profile') or 'model') == 'training'
        from swift.dev.builder.remote import RemoteModel
        if isinstance(model, RemoteModel):
            # mode='remote': the server owns the checkpoint store, so the save
            # carries only the name (plus the optimizer flag above) -- the
            # SaveRequest schema has no output_dir
            # (a client-side dir would have to already exist on the server, the
            # same refusal apply_remote_tuner's save_dir note makes). The
            # response's twinkle:// URI and server-side dir ARE the artifact:
            # os.path.exists cannot reach across HTTP, so the response itself
            # is the only truth a remote save can report.
            response = save(name, save_optimizer=save_optimizer)
            twinkle_path = str(getattr(response, 'twinkle_path', '') or '')
            checkpoint_dir = str(getattr(response, 'checkpoint_dir', '') or '')
            if not twinkle_path and not checkpoint_dir:
                raise ComponentError(
                    f'{self.node_id}: the served model reported no checkpoint from save()')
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
        # Capability probe, not a mode branch (the recipe's DecisionCheckpointCallback): a model
        # carrying a detached task head (the decision scoring head) must persist it beside the
        # checkpoint or the saved / merged model cannot score. A model without the sidecar face
        # has nothing to write and nothing happens here.
        sidecar = getattr(model, 'save_scoring_head_sidecar', None)
        if callable(sidecar) and self.remote_target is None:
            # "No worker wrote it" (a headless model) is a normal answer, not a failure.
            sidecar(path)
        return {'artifact': _checkpoint_artifact(path, model)}
