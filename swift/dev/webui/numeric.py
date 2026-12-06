# Copyright (c) ModelScope Contributors. All rights reserved.
"""The numeric compute plane for remote-execution stages.

Heavy forward payloads (logps / logits) must never materialise in the session
process: they flow between stages as infra references (LazyCollect), and
every numeric consumer -- response alignment, KL, shaping, advantage
estimation, combination, reduction -- runs on a twinkle signal component
placed on the numeric group, where the references are resolved. The session
only carries small control scalars back.

The session is ALWAYS ray: a reference passed as an argument is resolved by
the dispatch layer on the component's worker; the return value rides back as
ONE reference (``lazy_collect=True``), which downstream consumers (the next
component, ``train_step``'s small scalar read-back, the preview
materialisation) dereference where THEY run. The components are stateless
(every knob is a call argument), so one actor per class serves every node.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any, Dict, Sequence, Tuple, Type

try:
    from ray import ObjectRef as _RayObjectRef, get as _ray_get
except ImportError:  # pragma: no cover -- a driver that never imports ray
    _RayObjectRef, _ray_get = None, None

from .placement import NUMERIC_GROUP


def _resolve(value: Any):
    """``(is_reference, payload)``: the payload behind ``value`` when it is a reference of
    either kind, otherwise ``value`` ITSELF (a non-reference passes through -- returning a
    ``None`` sentinel here made ``deref``'s loop overwrite every plain or freshly resolved
    container with ``None``).

    Two reference kinds reach this module: a ``ray.ObjectRef`` (what ``ray.put`` and a stash channel
    hand out -- it carries NO ``result`` attribute, so it resolves through ``ray.get``) and a
    future-like handle exposing ``result()``.
    """
    if _RayObjectRef is not None and isinstance(value, _RayObjectRef):
        return True, _ray_get(value)
    if not isinstance(value, (list, tuple, dict)) and hasattr(value, "result"):
        return True, value.result()
    # Not a reference: the value itself is the payload (``deref`` passes plain values through).
    return False, value


@dataclass(frozen=True)
class LaneRef:
    """A MODEL_OUTPUT port value: the producer's whole-output handle plus its channel names.

    The channel names are the producing forward's declared ``outputs`` -- metadata, known without
    touching the payload -- so a consumer picks its lane (``logps`` / ``logits``) by NAME and hands
    the selected handle on to its own remote call, where the dispatch layer resolves it on the
    worker. ``get`` on a lazy handle is a remote projection (one small task on a worker, never a
    collect in the session); on a plain ModelOutput (local mode) it is a dict lookup.
    """

    handle: Any
    channels: Tuple[str, ...]

    def get(self, channel: str) -> Any:
        if channel not in self.channels:
            raise KeyError(f'{channel!r} is not among the forward outputs {list(self.channels)}')
        return self.handle[channel]


def lane_handle(value: Any) -> Any:
    """The bare whole-output handle behind a MODEL_OUTPUT port value (pass-through otherwise).

    For twinkle signal components that read the whole ModelOutput themselves (the advantage
    estimator's ``ref_out`` lanes)."""
    return value.handle if isinstance(value, LaneRef) else value


def lane_rows(value: Any, channels: Sequence[str], node_id: str, what: str) -> Any:
    """One MODEL_OUTPUT lane's bare row sequence under the first channel present.

    ``channels`` is the consumer's preference order (the teacher binds ``logits`` before
    ``logps``). Nothing is materialised: a LaneRef selects by its declared names, a plain
    ModelOutput (local mode) by its keys, and a bare row sequence passes through.
    """
    if isinstance(value, LaneRef):
        for channel in channels:
            if channel in value.channels:
                return value.get(channel)
        raise ValueError(
            f'{node_id}: {what} must carry one of {list(channels)}; the forward produced {list(value.channels)}')
    if isinstance(value, dict):
        for channel in channels:
            if channel in value:
                return value[channel]
        raise ValueError(f'{node_id}: {what} must carry one of {list(channels)}; got {sorted(value)}')
    return value


def is_lazy(value: Any) -> bool:
    """Whether ``value`` is a pending remote result (resolved by the consumer's worker, never HERE)."""
    return hasattr(value, 'result') and hasattr(value, 'done')


def numeric_group(component: Any) -> Any:
    """Where a stage's worker-side body runs: the numeric group under ray, in-process when served.

    A ray session declares the CPU group the numeric components are placed on; a served-model
    session has no such group and runs the body in the session process -- that session may carry
    data, the ray driver may not.
    """
    return None if getattr(component, 'remote_target', None) is not None else NUMERIC_GROUP


def resolve(value: Any) -> Any:
    """The payload behind a reference CHAIN, at the top level only.

    A reference whose payload is itself a reference (a stash channel hands its payload out
    element-wise -- one reference per stashed element) is followed until a non-reference sits on
    top. The payload's own members are left untouched, so a caller that pages over the payload
    materialises only its page.
    """
    is_ref, value = _resolve(value)
    while is_ref:
        is_ref, value = _resolve(value)
    return value


def deref(value: Any) -> Any:
    """Resolve a maybe-lazy remote result HERE (never in the driver); pass others through.

    A stash channel delivers its payload element-wise: resolving the reference leaves a LIST of
    references (one per stashed element, e.g. a trajectory batch). Resolution therefore repeats
    while a reference is left, then descends into the containers it produced. A plain value list has
    no reference members and passes through unchanged.
    """
    if isinstance(value, LaneRef):
        value = value.handle
    value = resolve(value)
    if isinstance(value, list):
        return [deref(item) for item in value]
    if isinstance(value, tuple):
        return tuple(deref(item) for item in value)
    if isinstance(value, dict):
        return {key: deref(item) for key, item in value.items()}
    return value


_components: Dict[Tuple[str, type], Any] = {}
_components_lock = threading.Lock()


def numeric_component(cls: Type[Any], remote_group: str = NUMERIC_GROUP) -> Any:
    """The process-resident actor of a stateless twinkle signal component (one per class per group).

    Built on first use under ``remote_group`` -- the CPU group the session bootstrap declared at
    ``twinkle.initialize`` time (the placement module's NUMERIC_GROUP, the single spelling of that
    name). A session started without the group fails on the first remote-execution stage.

    The lock is load-bearing: the DAG runs concurrently-ready stages in parallel threads, and a
    plain cache lets two simultaneous first uses BOTH construct the actor -- its name is
    deterministic (group + class + call site), so the second creation dies with 'actor already
    exists'.
    """
    key = (remote_group, cls)
    component = _components.get(key)
    if component is not None:
        return component
    with _components_lock:
        component = _components.get(key)
        if component is None:
            component = cls(remote_group=remote_group)
            _components[key] = component
        return component
