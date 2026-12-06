# Copyright (c) ModelScope Contributors. All rights reserved.
"""mode='remote' object sources: local builders yield in-process objects, these yield
twinkle_client handles over HTTP.

The remote shape (e2e-verified by examples/server/client.py): the dataset and template stay
in THIS process (build_dataset/build_template are reused; the InputFeature rows they emit
cross the wire as forward inputs), only the model is a MultiLoraTransformersModel handle.
That handle exposes the same method face as the local TrainableModel, with arguments
narrowed to "class name + serializable kwargs" -- the str branch of the local
``Union[instance, type, str]`` signatures. Loss and tuner therefore need remote variants
(the local ones pass peft/Loss instances); configure_optimizer's transformers branch is
already a description ("set_optimizer(name, scalar kwargs)") and is reused as is.

The server-side processor is swift's own dev one, registered into ``twinkle.processor`` at
worker startup via ``TWINKLE_WORKER_SETUP_HOOK``; the client asks for it by class NAME and
ships a serialized ``TemplateSpec`` so the server rebuilds the dev Template itself.
"""
from __future__ import annotations
import threading
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import dataclass, field
from time import monotonic, sleep
from typing import TYPE_CHECKING, Any, Dict, Optional
from uuid import uuid4

from swift.dev.utils.logger import get_logger

if TYPE_CHECKING:
    from swift.dev.config import DistributedConfig, ModelConfig, TemplateConfig, TrainConfig, TunerConfig

logger = get_logger()

#: Micro-batching knobs refused for record-level readouts on remote attached-head hosts.
#: Token-level readouts (value) retain the ordinary sample-level micro-batch path.
_READOUT_MICRO_BATCH_KEYS = ('micro_batch_size', 'max_tokens_per_micro_batch')


def _remote_forward_kwargs(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize record-level readouts onto the remote host's whole-batch path.

    Token-level readouts use the shared unpack/merge path and keep the caller's micro-batch knobs;
    only record-level labels/decision_meta need the attached-head restriction.
    """
    from twinkle.processor.tasks import get_task_spec

    spec = get_task_spec(kwargs.get('task', 'causal_lm'))
    if spec.readout and not spec.token_level_labels:
        return {key: value for key, value in kwargs.items() if key not in _READOUT_MICRO_BATCH_KEYS}
    return kwargs


def _decode_decision_output(result: Any) -> Dict[str, Any]:
    """Decode the server's JSON-safe decision scoring output back into the ScoringOutput tensors.

    The server's ``decision_forward_output`` flattens the padded [total_q, max_opt] tensors into
    lists (padded slots zeroed so the payload stays finite and JSON-safe). The mode-blind
    consumers (the temperature-calibration callback) read the same tensor face a local
    forward_only returns, so the decode lives here at the remote boundary with the other
    response unwraps, instead of at every consumption point.
    """
    import math

    import torch

    keys = ('logits', 'option_mask', 'kinds', 'counts')
    if not isinstance(result, dict) or not all(key in result for key in keys):
        raise ValueError('A remote decision forward_only with return_logits must return the scoring '
                         'output (logits/option_mask/kinds/counts); got a different payload.')
    rows, masks = result['logits'], result['option_mask']
    kinds, counts = result['kinds'], result['counts']
    if (not isinstance(rows, list) or not isinstance(masks, list) or len(rows) != len(masks)
            or not isinstance(kinds, list) or not isinstance(counts, list)):
        raise ValueError('Remote decision scoring output has malformed outer shapes.')
    width = 0
    for row, mask in zip(rows, masks):
        if (not isinstance(row, list) or not isinstance(mask, list) or len(row) != len(mask)
                or any(type(bit) is not bool for bit in mask)):
            raise ValueError('Remote decision option masks must be boolean and align with the logits.')
        width = max(width, len(row))
    if (len(rows) != len(kinds) or any(type(k) is not int for k in kinds)
            or any(type(c) is not int or c < 0 for c in counts) or sum(counts) != len(kinds)):
        raise ValueError('Remote decision kinds and record counts must match the question rows.')
    logits = torch.zeros((len(rows), width), dtype=torch.float32)
    option_mask = torch.zeros((len(rows), width), dtype=torch.bool)
    for i, (row, mask) in enumerate(zip(rows, masks)):
        if any(not math.isfinite(value) for value in row):
            raise ValueError('Remote decision logits must be finite.')
        logits[i, :len(row)] = torch.as_tensor(row, dtype=torch.float32)
        option_mask[i, :len(mask)] = torch.as_tensor(mask, dtype=torch.bool)
    return {
        'logits': logits,
        'option_mask': option_mask,
        'kinds': torch.as_tensor(kinds, dtype=torch.long),
        'counts': torch.as_tensor(counts, dtype=torch.long),
    }


def _remote_handle(model_config: 'ModelConfig', distributed_config: 'DistributedConfig') -> tuple:
    from twinkle_client.model import MultiLoraTransformersModel

    from twinkle_client import init_twinkle_client

    client = init_twinkle_client(base_url=distributed_config.server_base_url, api_key=distributed_config.server_api_key)
    return MultiLoraTransformersModel(model_config.model or ''), client


def _handle_data_world_size(handle: Any) -> int:
    """The served model's data-parallel width via the adapter-free model healthz GET.

    ``get_train_configs`` is an adapter-scoped TrainingRequest (protocol requires a training_id the
    client only minted at add_adapter_to_model), so it cannot answer before the adapter exists; the
    dataloader needs the DP width earlier still. healthz carries ``data_world_size`` and needs no
    training handle. Old servers omit the field -> 1.
    """
    healthz_url = handle.server_url.rsplit('/twinkle', 1)[0] + '/healthz'
    payload = handle._transport.get(healthz_url).json()
    dp = int(payload.get('data_world_size') or 1)
    logger.info(f"[remote] served data_world_size={dp} (healthz keys={sorted(payload.keys())})")
    return dp


def remote_data_world_size(model_config: 'ModelConfig', distributed_config: 'DistributedConfig') -> int:
    """The served DP width, queried before the local model/adapter exist so the dataloader can size its
    global batch by it (the server's slice_dp shards that batch)."""
    handle, _ = _remote_handle(model_config, distributed_config)
    return _handle_data_world_size(handle)


def build_remote_model(model_config: 'ModelConfig', distributed_config: 'DistributedConfig') -> Any:
    """Connect to the twinkle-server and return the client-side trainable model handle.

    ``model`` names the SERVER-side served model id (e.g. 'ms://Qwen/Qwen2.5-7B-Instruct');
    the handle strips the scheme itself. The server must already run it as a multi-LoRA host
    (``swift deploy`` / a server_config.yaml with a model app); this function never starts one.
    """
    handle, client = _remote_handle(model_config, distributed_config)
    logger.info(f"[remote] driving server {distributed_config.server_base_url!r} model {model_config.model!r}")
    return RemoteModel(handle, client)


class RemoteModel:
    """Normalizes the twinkle_client handle's RESPONSES onto the local TrainableModel face.

    The handle mirrors the local method signatures (narrowed to class-name + scalar kwargs), but
    replies with protocol Response objects where the local model returns plain values:
    ``calculate_metric`` / ``resume_from_checkpoint`` wrap their dict payload in a ``result``
    field. The shared recipe code is mode-blind and reads those returns as dicts, so the unwrap
    lives here with the other remote object sources instead of at every consumption point.
    """

    def __init__(self, handle: Any, client: Any = None) -> None:
        self._handle = handle
        self.client = client
        self._device_mesh = None

    @property
    def device_mesh(self) -> Any:
        # The shared loop sizes its global batch and per-rank micro-batches off
        # ``device_mesh.data_world_size``. Remotely the server's slice_dp shards the batch the client
        # sends across its OWN data-parallel ranks, so the client must size that batch by the served
        # model's real DP width -- a dp=1 view undersizes it (each rank lands fewer rows than
        # micro_batch_size, and a chosen/rejected pair can split across ranks). Queried lazily and
        # cached; the adapter-free healthz GET answers even before the recipe attaches its adapter.
        if self._device_mesh is None:
            from twinkle import DeviceMesh

            self._device_mesh = DeviceMesh.from_sizes(dp_size=_handle_data_world_size(self._handle))
        return self._device_mesh

    def __getattr__(self, name: str) -> Any:
        # forward_backward / set_* / add_adapter_to_model / save / ... delegate unchanged.
        return getattr(self.__dict__['_handle'], name)

    def calculate_metric(self, is_training: bool = True, **kwargs: Any) -> Any:
        response = self._handle.calculate_metric(is_training=is_training, **kwargs)
        return getattr(response, 'result', response)

    def resume_from_checkpoint(self, path: str, **kwargs: Any) -> Any:
        response = self._handle.resume_from_checkpoint(path, **kwargs)
        return getattr(response, 'result', response)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        # The local face returns the ModelOutput dict directly; the client wraps it in
        # ForwardResponse.result. Downstream consumers (advantage _lane) call .get(field) on it.
        response = self._handle.forward(*args, **_remote_forward_kwargs(kwargs))
        return getattr(response, 'result', response)

    def forward_only(self, *args: Any, **kwargs: Any) -> Any:
        response = self._handle.forward_only(*args, **_remote_forward_kwargs(kwargs))
        result = getattr(response, 'result', response)
        # A decision readout that asked for logits crosses the wire as JSON-safe lists (see
        # _decode_decision_output); every other forward_only payload is already the local shape.
        if kwargs.get('task') == 'decision' and kwargs.get('return_logits'):
            return _decode_decision_output(result)
        return result

    def forward_backward(self, *args: Any, **kwargs: Any) -> Any:
        return self._handle.forward_backward(*args, **_remote_forward_kwargs(kwargs))

    def task_head_temperatures(self, *, adapter_name: str = 'default', update: Optional[dict] = None) -> Any:
        """Translate the temperature response onto the TrainableModel return shape."""
        response = self._handle.task_head_temperatures(adapter_name=adapter_name, update=update)
        return {'temperatures': None if response.temperatures is None else response.temperatures.model_dump()}

    def wait_async_saves(self, *args: Any, **kwargs: Any) -> None:
        # Remote saves are synchronous (the client blocks to the terminal state), so there are no
        # pending async saves to wait for; the local decorated method has no client-side counterpart.
        return None


@dataclass(frozen=True)
class RemoteLossSpec:
    """A loss as (class NAME, construction kwargs) -- what crosses HTTP.

    The webui canvas wires a loss OBJECT on its LOSS channel; over HTTP only the name and the
    (scalar) construction kwargs travel, so the remote canvas loss component produces this spec
    and its train_step consumer calls ``set_loss(name, **kwargs)`` on the client handle. A custom
    user formula cannot take this form and is refused at the component instead. ``require_values``
    carries the value-task flag the local object exposes as an attribute (the PPO critic's
    forward_backward must run the value task).
    """

    name: str
    kwargs: Dict[str, Any] = field(default_factory=dict)
    require_values: bool = False


def apply_remote_tuner(model: Any, tuner_config: Optional['TunerConfig'],
                       gradient_accumulation_steps: int,
                       task_type: Optional[str] = None,
                       model_config: Optional['ModelConfig'] = None,
                       adapter_name: str = 'default') -> None:
    """Attach the tuner on the server: LoRA becomes a named adapter on the resident base model.

    trainable_tokens has no server-side counterpart yet, so it fails loudly rather than degrade.
    For a task with a readout head (seq_cls / reranker / decision) the adapter call also builds
    the head server-side: the server model is a plain causal-lm host, and
    ``add_adapter_to_model(task=...)`` is the channel that attaches heads to it (the local path
    instead resolves a head-carrying model_cls or a family loader at build time).
    """
    from peft import LoraConfig

    if tuner_config.tuner != 'lora':
        raise ValueError(
            f"--mode remote does not support tuner={tuner_config.tuner!r}: the server-side adapter "
            "mechanism is LoRA (a named adapter on the resident base). Use --tuner lora, or run "
            "mode=local/ray.")
    if tuner_config.target_parameters or tuner_config.trainable_token_indices:
        raise ValueError(
            '--mode remote does not support target_parameters / trainable_token_indices: they need '
            'the in-process module graph (parameter objects / embedding tensors) that cannot cross '
            'HTTP. Drop the knobs, or run with mode=local/ray.')
    # The SAME LoraConfig construction the local path uses (all-linear expansion, DoRA/bias flags, init
    # resolution): a hand-rolled narrower config here silently dropped those knobs and left the default
    # ['all-linear'] list unexpanded, which peft only expands for the bare string. BUT pass task_type=None
    # so _lora_common_kwargs skips the seq_cls/reranker head-module injection: the server multi-tenant host
    # rejects modules_to_save (add_adapter_to_model) because a readout head is a HOST-CONSTRUCTION property
    # (the deployment YAML's task_type, bound per-tenant through the task= kwarg below), not a peft
    # modules_to_save injection -- that is the local in-process path. Refuse an explicit modules_to_save
    # loudly rather than let the server reject it opaquely.
    from swift.dev.builder.adapter import _lora_common_kwargs

    if tuner_config.modules_to_save:
        raise ValueError(
            '--mode remote does not support --modules_to_save: the server multi-tenant host binds a '
            'seq_cls/reranker readout head from its deployment task_type (the host YAML), not from peft '
            'modules_to_save. Drop --modules_to_save; the task head rides --task_type + the server host.')
    lora_config = LoraConfig(**_lora_common_kwargs(tuner_config, task_type=None))
    # No save_dir: the server owns the checkpoint store (a client-side dir would have to exist
    # on the server already). GA rides the adapter because the server's grad-sync gate is
    # per-adapter state, not a forward kwarg. The head kwargs are plain names/ints, so they
    # cross HTTP with the rest of the call.
    training_id = model.add_adapter_to_model(adapter_name, lora_config, gradient_accumulation_steps=gradient_accumulation_steps,
                                             **_remote_task_head_kwargs(task_type, model_config))
    # The server-side run id reaches the log on purpose: the webui executor parses it to map
    # THIS task onto the server's training-run APIs (checkpoint list / prune / explicit stop).
    logger.info(f'[remote] server training created: id={training_id} adapter={adapter_name!r}')


def _remote_task_head_kwargs(task_type: Optional[str], model_config: Optional['ModelConfig']) -> Dict[str, Any]:
    """The ``add_adapter_to_model`` kwargs that bind the task's readout head server-side.

    No head at all for causal_lm / embedding / generative_reranker (pooling or the vocab head
    already serve the task). seq_cls and reranker bind the host's pre-allocated standard Linear
    head and narrow it to ``num_labels`` (reranker is a single-score one); decision binds the
    family head the host pre-allocated from its (module, class) loader NAME -- the same names
    the local Megatron path ships across the Ray boundary.
    """
    if task_type in (None, 'causal_lm', 'embedding', 'generative_reranker'):
        return {}
    if task_type == 'seq_cls':
        if model_config is None or model_config.num_labels is None:
            raise ValueError('ModelConfig.num_labels is required for task_type="seq_cls".')
        return {'task': 'seq_cls', 'num_labels': model_config.num_labels}
    if task_type == 'reranker':
        num_labels = getattr(model_config, 'num_labels', None) if model_config is not None else None
        return {'task': 'reranker', 'num_labels': num_labels or 1}
    if task_type == 'decision':
        if model_config is None:
            raise ValueError('task_type="decision" needs the ModelConfig to resolve its family loader.')
        from swift.dev.builder.model import _resolve_model_loader
        from swift.dev.model.loader.decision import ScoringLoader

        model_loader = _resolve_model_loader(model_config)
        if not isinstance(model_loader, ScoringLoader):
            raise ValueError(
                f'task_type="decision" needs a decision family loader; model_type='
                f'{model_config.model_type!r} resolved {model_loader!r}.')
        return {'task': 'decision', 'task_head_loader': model_loader.task_head_loader()}
    raise ValueError(f'--mode remote has no readout-head configuration for task_type={task_type!r}.')


def configure_remote_loss(model: Any, train_config: 'TrainConfig',
                           task_type: Optional[str] = None,
                           model_config: Optional['ModelConfig'] = None) -> None:
    """Set the run's loss on the server model by NAME (the instance the local path passes
    cannot cross HTTP).

    causal_lm keeps the supervised main line (cross entropy, channel-grouped, DFT-weighted,
    liger fused, or a ``register_loss`` class named by ``--loss``). The task heads route by the
    same swift loss names the local ``configure_*_loss`` family resolves -- embedding (infonce &
    friends), reranker / generative_reranker (pointwise / listwise), seq_cls (problem_type x
    num_labels), decision (scoring / distill_rps / smooth_brier / ce_rps) -- and the resolved CLASS
    name is what crosses the wire; a dev-registered loss class is exported into ``twinkle.loss`` by
    ``register_loss``, so the server resolves it the same way this process does. A server
    without the class (e.g. liger not installed there) fails at set_loss time, loudly.
    """
    from swift.dev.loss.configure import DECISION_LOSS_TYPES, EMBEDDING_LOSS_TYPES, PROBLEM_TYPES, RERANKER_LOSS_TYPES
    from swift.dev.loss.configure import resolve_supervised_loss

    if _liger_fused_ce_enabled(train_config) and (train_config.enable_channel_loss
                                                  or train_config.enable_dft_loss):
        # Same refusal the local configure_loss makes: the fused kernel computes CE itself, so
        # forwarding dft would be silently swallowed by the loss's **kwargs and the channel name
        # dropped by the elif -- a remote run must not degrade silently where local fails loudly.
        raise ValueError('fused_linear_cross_entropy replaces the standard CE path and cannot be combined '
                         'with enable_channel_loss or enable_dft_loss.')

    task_type = task_type or 'causal_lm'
    kwargs: Dict[str, Any] = {}
    builtin = ('cross_entropy', )
    if task_type == 'causal_lm':
        name = train_config.loss or 'cross_entropy'
        if _liger_fused_ce_enabled(train_config):
            name = 'liger_fused_linear_cross_entropy'
        elif train_config.enable_channel_loss:
            name = 'channel'
        if name != train_config.loss:
            builtin = (name, )
        kwargs = {'reduction': 'sum', 'dft': bool(train_config.enable_dft_loss),
                  'label_smoothing': train_config.label_smoothing_factor or 0.0}
    elif task_type == 'embedding':
        name, builtin = train_config.loss or 'infonce', EMBEDDING_LOSS_TYPES
        if train_config.mrl_dims is not None:
            kwargs['mrl_dims'] = train_config.mrl_dims
    elif task_type in ('reranker', 'generative_reranker'):
        name, builtin = train_config.loss or 'pointwise_reranker', RERANKER_LOSS_TYPES
    elif task_type == 'seq_cls':
        problem_type = getattr(model_config, 'problem_type', None) if model_config is not None else None
        num_labels = getattr(model_config, 'num_labels', None) if model_config is not None else None
        if problem_type not in PROBLEM_TYPES:
            raise ValueError(f'problem_type must be one of {list(PROBLEM_TYPES)}, got {problem_type!r}. '
                             'It is required (not inferred) so the training objective is explicit.')
        if num_labels is None:
            raise ValueError('ModelConfig.num_labels is required for task_type="seq_cls".')
        name, builtin = 'seq_cls', ('seq_cls', )
        kwargs = {'problem_type': problem_type, 'num_labels': num_labels}
    elif task_type == 'decision':
        name, builtin = train_config.loss or 'scoring', DECISION_LOSS_TYPES
    else:
        raise ValueError(f'--mode remote has no loss configuration for task_type={task_type!r}.')
    model.set_loss(resolve_supervised_loss(name, builtin).__name__, **kwargs)


class RemoteWeightSync:
    """Publish the remote policy's LoRA weights to the sampler over HTTP.

    Async rollout retains named snapshots while sampling requests use them.
    """

    def __init__(self, model: Any, sampler: Any, *, versioned: bool = False) -> None:
        self.model = model
        self.sampler = sampler
        self._version = 0
        self._versioned = versioned
        self._publish_lock = threading.Lock()
        self._snapshot_lock = threading.Lock()
        self._snapshots: dict[str, int] = {}
        self._unconfirmed: dict[str, set[str | None]] = {}
        self._pending_saves: dict[str, str | None] = {}
        self._retiring: set[str] = set()
        self._closed = False
        if versioned:
            if not hasattr(sampler, 'on_adapter_task_unknown') or getattr(model, 'client', None) is None:
                raise RuntimeError('Remote async GRPO requires a Twinkle HTTP sampler with adapter lease support.')
            if not callable(getattr(model, 'save_tracked', None)):
                raise RuntimeError('Remote async GRPO requires Twinkle tracked checkpoint saving (save_tracked).')
            sampler.adapter_lease = self._lease_adapter
            sampler.on_adapter_task_unknown = self._note_unknown_sample

    @contextmanager
    def _lease_adapter(self, uri):
        with self._snapshot_lock:
            if self._closed:
                raise RuntimeError('Remote weight sync is closed.')
            if uri is None:
                uri = self.sampler.adapter_path
            if uri in self._retiring:
                raise ValueError(f'Remote sampler snapshot is being reclaimed: {uri}')
            tracked = uri in self._snapshots
            if tracked:
                self._snapshots[uri] += 1
        try:
            yield uri
        finally:
            if tracked:
                with self._snapshot_lock:
                    self._snapshots[uri] -= 1
                    reclaim = self._snapshots[uri] == 0 and (self._closed or uri != self.sampler.adapter_path)
                if reclaim:
                    with self._publish_lock:
                        self._reclaim_snapshots(keep=None if self._closed else self.sampler.adapter_path)

    def _note_unknown_sample(self, uri, request_id) -> None:
        with self._snapshot_lock:
            if uri in self._snapshots:
                self._unconfirmed.setdefault(uri, set()).add(request_id)

    def sync_weights(self, merge_and_sync: bool = True) -> None:
        with self._publish_lock:
            if self._closed:
                raise RuntimeError('Remote weight sync is closed.')
            self._publish()

    def _publish(self) -> None:
        import os
        import time

        perf = os.environ.get('TWINKLE_PERF') == '1'
        start = time.perf_counter() if perf else None
        name = f'remote-sampler-weights-{uuid4().hex}' if self._versioned else 'remote-sampler-weights'
        if self._versioned:
            response = self.model.save_tracked(
                name,
                save_optimizer=False,
                is_sampler=True,
                on_outcome_unknown=lambda request_id: self._pending_saves.__setitem__(name, request_id),
            )
        else:
            response = self.model.save(name, save_optimizer=False, is_sampler=True)
        if perf:
            logger.info(f'[remote][perf] weight-sync save round-trip {time.perf_counter() - start:.3f}s '
                        f'version={self._version + 1}')
        uri = getattr(response, 'twinkle_path', None)
        if not uri:
            raise ValueError('the remote weight sync got no twinkle:// path back from model.save().')
        self._pending_saves.pop(name, None)
        with self._snapshot_lock:
            if hasattr(self.sampler, 'adapter_path'):
                self.sampler.adapter_path = uri
            else:
                self.sampler.adapter_uri = uri
            self._version += 1
            if self._versioned:
                self._snapshots[uri] = 0
        if self._versioned:
            self._reclaim_snapshots(keep=None if self._closed else uri)

    def _reclaim_snapshots(self, *, keep=None, deadline: float | None = None) -> None:
        self._reconcile_tasks(deadline=deadline)
        with self._snapshot_lock:
            candidates = [
                uri for uri, count in self._snapshots.items()
                if uri != keep and count == 0 and uri not in self._unconfirmed
            ]
        for uri in candidates:
            with self._snapshot_lock:
                if self._snapshots[uri] or uri in self._unconfirmed:
                    continue
                timeout_options = {}
                if deadline is not None:
                    remaining = deadline - monotonic()
                    if remaining <= 0:
                        return
                    timeout_options['timeout'] = remaining
                del self._snapshots[uri]
                self._retiring.add(uri)
            try:
                run_id, kind, name = uri.removeprefix('twinkle://').split('/')
                if not uri.startswith('twinkle://') or kind != 'sampler_weights':
                    raise ValueError(f'Unexpected sampler checkpoint URI: {uri!r}')
                response = self.model.client.delete_checkpoint(run_id, f'{kind}/{name}', missing_ok=True,
                                                               **timeout_options)
                if not response.success:
                    raise RuntimeError(response.message)
            except Exception as exc:
                # Failed deletions are retried at the next publication or close.
                logger.warning(f'Could not reclaim remote sampler snapshot {uri}: {exc}')
                with self._snapshot_lock:
                    self._snapshots[uri] = 0
                # The delete may still finish on the server after a transport error.
                # Keep the URI unavailable to new readers while retrying.
            else:
                with self._snapshot_lock:
                    self._retiring.remove(uri)

    def _retrieve_task(self, request_id, *, deadline: float | None = None):
        from requests import RequestException

        if request_id is None:
            return None
        timeout_options = {}
        if deadline is not None:
            remaining = deadline - monotonic()
            if remaining <= 0:
                return None
            timeout_options['timeout'] = min(2.0, remaining)
        try:
            return self.model.client.retrieve_task(request_id, **timeout_options)
        except (RequestException, ValueError):
            return None

    def _reconcile_tasks(self, *, deadline: float | None = None) -> None:
        from twinkle.protocol.types.lifecycle import TERMINAL_STATUSES

        for name, request_id in tuple(self._pending_saves.items()):
            task = self._retrieve_task(request_id, deadline=deadline)
            if task is None or task.status not in TERMINAL_STATUSES:
                continue
            if task.status == 'completed':
                uri = task.result.get('twinkle_path') if isinstance(task.result, dict) else None
                if not isinstance(uri, str) or not uri.endswith(f'/sampler_weights/{name}'):
                    logger.warning(f'Could not identify the completed sampler snapshot {name}')
                    continue
                with self._snapshot_lock:
                    self._snapshots[uri] = 0
            del self._pending_saves[name]

        with self._snapshot_lock:
            unknown_samples = [(uri, tuple(ids)) for uri, ids in self._unconfirmed.items()
                               if self._snapshots[uri] == 0]
        for uri, request_ids in unknown_samples:
            for request_id in request_ids:
                task = self._retrieve_task(request_id, deadline=deadline)
                if task is not None and task.status in TERMINAL_STATUSES and (
                        task.status == 'completed' or getattr(task, 'execution_finished', None) is True):
                    with self._snapshot_lock:
                        self._unconfirmed[uri].discard(request_id)
                        if not self._unconfirmed[uri]:
                            del self._unconfirmed[uri]

    def version(self) -> int:
        return self._version

    def close(self, *, reconcile_timeout: float = 30.0) -> None:
        if not self._versioned:
            return
        deadline = monotonic() + reconcile_timeout
        with self._snapshot_lock:
            self._closed = True
        if reconcile_timeout > 0:
            outcome = Future()

            def reconcile():
                try:
                    self._close_snapshots(deadline)
                except BaseException as exc:
                    outcome.set_exception(exc)
                    if monotonic() >= deadline:
                        logger.exception('Remote sampler cleanup failed after shutdown returned')
                else:
                    outcome.set_result(None)

            # Requests bounds idle time. A slow response must not hold the caller past the deadline.
            cleanup = threading.Thread(target=reconcile, name='remote-snapshot-cleanup', daemon=True)
            cleanup.start()
            cleanup.join(timeout=max(0.0, deadline - monotonic()))
            if not cleanup.is_alive():
                outcome.result()

        with self._snapshot_lock:
            remaining_snapshots = tuple(sorted(self._snapshots.keys() | self._retiring))
            unresolved_samples = {uri: set(ids) for uri, ids in self._unconfirmed.items()}
        pending_saves = self._pending_saves.copy()
        if pending_saves or remaining_snapshots or self._publish_lock.locked():
            logger.warning(
                'Remote sampler snapshots still pending after shutdown: snapshots=%s, saves=%s, samples=%s',
                remaining_snapshots, pending_saves, unresolved_samples)

    def _close_snapshots(self, deadline: float) -> None:
        while (remaining := deadline - monotonic()) > 0:
            if not self._publish_lock.acquire(timeout=remaining):
                break
            try:
                self._reclaim_snapshots(deadline=deadline)
                with self._snapshot_lock:
                    if not self._pending_saves and not self._snapshots:
                        return
            finally:
                self._publish_lock.release()
            remaining = deadline - monotonic()
            if remaining > 0:
                sleep(min(0.25, remaining))



def configure_remote_metric(model: Any, task_type: Optional[str] = None) -> None:
    """Register the run's metric on the server model by NAME (classes cannot cross HTTP).

    embedding gets twinkle's own ``EmbeddingMetric`` (the local ``configure_embedding_metric``
    passes the class). seq_cls / reranker / decision have no remote metric registration yet:
    training and the loss/grad numerics are unaffected, only their eval-side readouts are
    absent -- the decision metric family is a swift.dev class pending the same namespace export.
    """
    if task_type == 'embedding':
        model.add_metric('EmbeddingMetric', is_training=True)


def _liger_fused_ce_enabled(train_config: 'TrainConfig') -> bool:
    """Same predicate the local recipe uses to select the fused-linear loss."""
    from swift.dev.loss import liger_fused_ce_enabled

    return liger_fused_ce_enabled(train_config)


#: The server-side processor class the remote path asks for by NAME. The server must have imported
#: ``swift.dev.builder.server_plugin`` in every backend worker (``TWINKLE_WORKER_SETUP_HOOK`` in
#: the model app's runtime env); ``register`` then exports this class into ``twinkle.processor``,
#: so no client-supplied plugin path ever crosses the wire.
REMOTE_PROCESSOR_CLS = 'DevInputProcessor'


def _cp_needs_packing(distributed_config: 'DistributedConfig') -> bool:
    """Megatron CP must ride the packed (cu_seqlens) path.

    With a dense attention mask twinkle shards the ids but mcore splits the full mask again
    (``gpt_model`` splits ``padding_mask`` by 2*cp), so the two cuts disagree. Packing drops the
    mask and lets the cu_seqlens path carry the zigzag cut.
    """
    if distributed_config.backend != "megatron":
        return False
    from swift.dev.processor.base import processor_cp_size

    return processor_cp_size(distributed_config) > 1


def configure_remote_processor(model: Any, template_config: 'TemplateConfig', model_config: 'ModelConfig',
                               distributed_config: 'DistributedConfig') -> None:
    """Set the server-side processor to swift's dev one, enabled at server startup.

    The dev Template itself is rebuilt inside the worker from the serialized ``TemplateSpec``
    below, so the per-row stages (position_ids/mrope, bookkeeping drops) run next to the batch
    stages twinkle already owns, and the client no longer finishes rows before shipping them.
    """
    from dataclasses import asdict

    import json

    from swift.dev.builder.template import build_template_spec

    spec = build_template_spec(template_config, model_config)
    # JsonValue on the wire: tuples become lists; TemplateSpec.from_dict accepts either.
    template_spec = json.loads(json.dumps(asdict(spec)))
    model.set_template(
        'SwiftTemplate',
        template_spec=template_spec,
    )
    model.set_processor(
        REMOTE_PROCESSOR_CLS,
        template_spec=template_spec,
        padding_free=template_config.padding_free or _cp_needs_packing(distributed_config),
        padding_side=template_config.padding_side,
        cp_partition_mode=distributed_config.cp_partition_mode,
    )
