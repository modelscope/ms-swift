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
from typing import Any, Dict, Tuple, Type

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
    return False, value


def deref(value: Any) -> Any:
    """Resolve a maybe-lazy remote result HERE (never in the driver); pass others through.

    A stash channel delivers its payload element-wise: resolving the reference leaves a LIST of
    references (one per stashed element, e.g. a trajectory batch). Resolution therefore repeats
    while a reference is left, then descends into the containers it produced. A plain value list has
    no reference members and passes through unchanged.
    """
    is_ref, value = _resolve(value)
    while is_ref:
        is_ref, value = _resolve(value)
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
