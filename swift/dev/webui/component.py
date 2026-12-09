# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple, Type

from .descriptor import ComponentDescriptor
from .registry import REGISTRY


class ComponentError(RuntimeError):
    """A component-level failure the session reports as the node's error."""


def slot_values(entries: Any) -> List[Any]:
    """The values of a many-port input, in slot declaration order.

    Many-port inputs arrive as ``[(slot, value), ...]``; the slot is the consuming parameter name.
    """
    if entries is None:
        return []
    return [value for _slot, value in entries]


@dataclass(frozen=True)
class RemoteTarget:
    """The twinkle-server endpoint a remote-mode session drives.

    In remote mode the model / sampler engines run on the server (client handles over HTTP);
    everything else -- data, scoring, driver -- stays in the session process.
    """

    server_url: str
    server_api_key: str = ''


class ResourceComponent:
    """Base for built-once resources: model, sampler, template, trainer..."""

    #: The descriptor type this component binds; set by subclasses.
    type: str = ''

    #: The session's planned DeviceGroup name for this node ('' when it owns no GPUs); injected at
    #: construction because groups exist only at twinkle.initialize time, never at build time.
    remote_group: str = ''

    #: The server endpoint in remote mode (None otherwise); injected by the session beside
    #: ``remote_group``. Only components that build served objects (model / sampler / loss) read it.
    remote_target: Optional[RemoteTarget] = None

    #: Build-chain entry modules, imported serially on the calling thread before parallel
    #: construction so pool workers never race a half-initialised module's first load.
    IMPORTS: Tuple[str, ...] = ()

    def __init__(self, node_id: str, params: Dict[str, str]):
        self.node_id = node_id
        self.params = dict(params)
        self.obj: Any = None  #: the resident native object

    def build(self, inputs: Dict[str, Any]) -> Any:
        """Construct the native object once. Inputs carry upstream residents."""
        raise NotImplementedError

    def release(self) -> None:
        """Close the resident resource; idempotent and best-effort."""
        obj = getattr(self, 'obj', None)
        if obj is None:
            return
        close = getattr(obj, 'close', None)  # samplers, envs, endpoints
        if callable(close):
            try:
                close()
            except Exception:  # release must never mask the primary error
                pass
        self.obj = None


class IteratorComponent(ResourceComponent):
    """Base for on-demand batch sources: the iterator starts once, calls advance.

    The source keeps the current delivered batch and its acknowledgement state: a debug re-click
    reuses this batch; only a fully consumed batch is acknowledged exactly once.
    """

    def start(self, inputs: Dict[str, Any]) -> None:
        """Create the native iterator (called at most once per source)."""
        raise NotImplementedError

    def take_batch(self) -> Any:
        """Advance the iterator: the next batch, as a native reference."""
        raise NotImplementedError

    def commit(self, steps: int) -> None:
        """Acknowledge full consumption of the current batch (exactly once)."""
        raise NotImplementedError

    def skip_batch(self) -> None:
        """Explicitly drop the current batch: commit(0), cursor advances."""
        self.commit(0)


class StageComponent:
    """Base for per-batch invocations: encode, score, advantage, train_step..."""

    type: str = ''

    #: The server endpoint in remote mode (None otherwise); injected by the session beside
    #: ``remote_group``. Stages read it to route served objects, so direct construction must
    #: default to local mode rather than raise AttributeError.
    remote_target: Optional[RemoteTarget] = None

    def __init__(self, node_id: str, params: Dict[str, str]):
        self.node_id = node_id
        self.params = dict(params)

    def invoke(self, inputs: Dict[str, Any], batch: Any) -> Dict[str, Any]:
        """Run the stage on one batch; inputs are named top-level arguments.

        Returns the named outputs. Heavy payloads must stay references: this
        method receives them and passes them on without materialising.
        """
        raise NotImplementedError


class TaskComponent:
    """Base for one-shot actions over training products: merge, deploy..."""

    type: str = ''

    def __init__(self, node_id: str, params: Dict[str, str]):
        self.node_id = node_id
        self.params = dict(params)

    def run(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError


#: Component class per descriptor type; the session looks bindings up here first and falls back
#: to the descriptor's factory import path.
COMPONENT_CLASSES: Dict[str, Type] = {}


def register_component(cls: Type, descriptor: Optional[ComponentDescriptor] = None) -> None:
    """Register a component binding class (built-in or plugin) under its type.

    The descriptor must already exist in the registry, and the class must carry ``type`` matching it.
    """
    type_key = getattr(cls, 'type', '')
    if not type_key:
        raise ComponentError(f'{cls.__name__}: component classes must set .type')
    descriptor = descriptor or REGISTRY.get(type_key)
    if descriptor is None:
        raise ComponentError(f'{cls.__name__}: no descriptor for type {type_key!r}')
    COMPONENT_CLASSES[type_key] = cls


def load_code_component(code: str, entry: str = 'fn') -> Callable:
    """Load the canvas code blob's entry callable.

    The entry name defaults to ``fn``; when absent, the LAST callable defined in the blob is the entry.
    """
    namespace: Dict[str, Any] = {}
    exec(code, namespace)  # noqa: S102
    fn = namespace.get(entry)
    if fn is None:
        fn = next((v for v in reversed(list(namespace.values())) if callable(v)), None)
    if fn is None:
        raise ComponentError('the code defines no callable (name it fn, or make the last def the entry)')
    return fn


def load_plugin_source(source: str) -> None:
    """Load one external plugin source; its register_component calls take effect."""
    from twinkle.utils import load_module
    load_module(source)
