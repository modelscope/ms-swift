# Copyright (c) ModelScope Contributors. All rights reserved.
"""swift's own plugin mechanism: the product's extension points, with swift's own base classes.

An extension point is a *product* concern, so swift declares it -- twinkle's roster is not a
substitute, and the two are not the same thing:

  - A swift reward rule (``RewardRule``) scores trajectory rows, ``(trajectories, **kwargs) ->
    List[float]``; it rides twinkle's ``Reward`` protocol for the row shape but has a name registry
    and a plugin construction contract twinkle's own base lacks -- twinkle's base is not consumed
    anywhere inside twinkle, it exists for its cookbook.
  - twinkle's string-to-class path (``construct_class`` -> ``Plugin.load_plugin`` -> ``load_module``)
    resolves a name in a kernel namespace, a class, or a source to import. Its loader now accepts a
    local ``.py`` file, a local folder, or a ``hf://`` / ``ms://`` id under one unique-module-name
    scheme, so swift delegates loading to it instead of keeping a parallel loader of its own.

So: swift owns the base classes, the registry and the kind declarations; twinkle owns loading, and is
handed constructed objects.

Two levels, so the mechanism itself is extensible -- a third party adds a whole new *kind* of plugin
without editing swift:

    kind  = PluginRegistry.register_kind('reward', RewardRule, config_field='orm')
    @PluginRegistry.register('reward', 'my_reward')
    class MyReward(RewardRule): ...

A kind may adopt an *existing* dict as its ``entries``, which is how "one registry per kind" is kept
literal: ``reward_rules`` stays the very dict it has always been, so the idiom
``reward_rules['my'] = MyReward`` and the decorator above write to the same place, and no caller has to learn
which one a plugin came from.

Deliberately NOT a swift extension point: the optimizer *class* -- ``TrainConfig.optim`` is a name that
``naming.py`` resolves inside twinkle's kernel optimizer namespace, so swift declares no kind for it.
Customizing how parameters are *grouped* (per-tower / LoRA+ learning rates, per-group weight decay) IS a
swift extension point: the ``param_groups`` kind in ``swift/dev/optimizer_plugins.py``, whose plugins
return serializable grouping rules that twinkle applies worker-side on both backends. The tuner stays a
capability, not a hook.
"""
from __future__ import annotations
import json
import os
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Dict, Iterable, List, Optional, Tuple, Type, Union

from swift.dev.utils import get_logger

logger = get_logger()

__all__ = ['SwiftPlugin', 'ToolPlugin', 'PluginKind', 'PluginRegistry']

#: Env var carrying the JSON list of external plugin sources for Ray workers to re-import at startup;
#: local paths are stored absolute so a worker on another node with a different CWD still finds them.
_EXTERNAL_PLUGINS_ENV = 'SWIFT_EXTERNAL_PLUGINS'
_WORKER_RELOAD_HOOK = 'swift.dev.utils.plugin:_reload_external_in_worker'


def publish_worker_setup_hook(target: str) -> None:
    """Append a ``module:attr`` worker-startup hook to ``TWINKLE_WORKER_SETUP_HOOK`` for this driver's workers.

    Targets are comma-separated and each runs once per worker process; an already-registered target
    is kept where it is.
    """
    from twinkle.utils.loader import WORKER_SETUP_HOOK_ENV

    targets = [item.strip() for item in os.environ.get(WORKER_SETUP_HOOK_ENV, '').split(',') if item.strip()]
    if target not in targets:
        targets.append(target)
    os.environ[WORKER_SETUP_HOOK_ENV] = ','.join(targets)


class SwiftPlugin:
    """Base of every swift plugin.

    ``args`` is the Config the recipe runs with, so a plugin reads its hyperparameters off it.
    The name must stay ``args``: legacy and user plugin files are constructed as ``cls(args=...)``.
    """

    #: Registry key. Optional: ``PluginRegistry.register`` also takes the name explicitly.
    name: ClassVar[Optional[str]] = None

    def __init__(self, args: Optional[Any] = None, **kwargs):
        self.args = args


class ToolPlugin(SwiftPlugin):
    """Build the tools a multi-turn rollout exposes to the model.

    Constructed once per run (``cls(args=RolloutConfig)``); :meth:`build` returns the twinkle ``Tool``
    instances every episode may call (the rollout copies them per episode). Returning ``[]``
    contributes nothing. Sandbox env tools are bound by the rollout, not built here.

    Example::

        @PluginRegistry.register('tool', 'my_tools')
        class MyTools(ToolPlugin):
            def build(self):
                return [MyTool()]
    """

    def build(self) -> List[Any]:
        raise NotImplementedError


@dataclass(frozen=True)
class PluginKind:
    """One extension point: what it is called, what it must subclass, and what selects it."""

    name: str
    #: Every implementation must subclass this; a tuple when one point accepts several contracts.
    #: May be a twinkle base when the plugin is a kernel part (loss).
    base: Union[type, Tuple[type, ...]]
    #: The Config field a run picks an implementation with, e.g. ``orm``. Recorded so the
    #: "no plugin field is silently ignored" test can pair kinds with Config fields generically.
    config_field: Optional[str] = None
    #: name -> implementation. Shared by reference when a kind adopts a pre-existing registry.
    entries: Dict[str, type] = field(default_factory=dict)

    @property
    def base_names(self) -> str:
        """The accepted base classes, for error messages."""
        bases = self.base if isinstance(self.base, tuple) else (self.base, )
        return ' / '.join(base.__name__ for base in bases)


#: Modules whose import declares swift's built-in plugin kinds; must be imported BEFORE any user
#: plugin file so its ``@register`` calls find the kinds declared.
_BUILTIN_KIND_MODULES = ('swift.dev.reward.rules', 'swift.dev.reward.prm',
                         'swift.dev.builder.sandbox',
                         'swift.dev.callback', 'swift.dev.builder.optimizer_plugins',
                         'swift.dev.harness', 'swift.dev.episode_end')


def _declare_builtin_kinds() -> None:
    """Import the modules that declare swift's built-in plugin kinds.

    Idempotent and lazy (function-level import) to avoid the cycle those modules create by importing
    :class:`PluginRegistry` at their own top level.
    """
    import importlib
    for name in _BUILTIN_KIND_MODULES:
        importlib.import_module(name)


class PluginRegistry:
    """The registry of kinds, and of the implementations of each kind."""

    KINDS: ClassVar[Dict[str, PluginKind]] = {}

    #: Guards every KINDS / entries mutation; needed for lazy kind declarations, whose slow base
    #: import between check and registration would otherwise race.
    _LOCK: ClassVar[threading.RLock] = threading.RLock()

    @staticmethod
    def register_kind(name: str,
                      base: Union[type, Tuple[type, ...]],
                      *,
                      config_field: Optional[str] = None,
                      entries: Optional[Dict[str, type]] = None,
                      exist_ok: bool = False) -> PluginKind:
        """Declare an extension point. Pass ``entries`` to adopt an existing registry dict as-is."""
        with PluginRegistry._LOCK:
            if not exist_ok and name in PluginRegistry.KINDS:
                raise ValueError(f'plugin kind `{name}` is already registered with base '
                                 f'{PluginRegistry.KINDS[name].base_names}.')
            kind = PluginKind(name, base, config_field, entries if entries is not None else {})
            PluginRegistry.KINDS[name] = kind
        return kind

    @staticmethod
    def ensure_kind(name: str,
                    base: Union[type, Tuple[type, ...]],
                    *,
                    config_field: Optional[str] = None,
                    entries: Optional[Dict[str, type]] = None) -> PluginKind:
        """Atomically declare-or-fetch a kind: the lock covers check AND register.

        Lazy declarations must use this; a plain check-then-register races on the base import.
        """
        with PluginRegistry._LOCK:
            existing = PluginRegistry.KINDS.get(name)
            if existing is None:
                return PluginRegistry.register_kind(name, base, config_field=config_field,
                                                    entries=entries)
            if existing.base != base:
                raise ValueError(f'plugin kind `{name}` is already registered with base '
                                 f'{existing.base_names}, not the requested base.')
            return existing

    @staticmethod
    def kind(kind: Union[str, PluginKind]) -> PluginKind:
        """A kind name (or a kind, passed straight through) -> the kind."""
        if isinstance(kind, PluginKind):
            return kind
        if kind not in PluginRegistry.KINDS:
            raise ValueError(f'plugin kind `{kind}` is not registered. Available: {sorted(PluginRegistry.KINDS)}')
        return PluginRegistry.KINDS[kind]

    @staticmethod
    def register(kind: Union[str, PluginKind], name: Optional[str] = None, *, exist_ok: bool = False):
        """Register an implementation. Usable as ``@register('reward', 'my_reward')`` or bare.

        Unlike a plain dict assignment this checks the shape at *registration* time: a reward that
        does not subclass the kind's base is rejected here rather than halfway through a rollout.
        """

        def _register(cls: type) -> type:
            entry = name or cls.name
            assert entry, f'{cls.__name__} must set `name` or be registered with an explicit name.'
            registry = PluginRegistry.kind(kind)
            if not (isinstance(cls, type) and issubclass(cls, registry.base)):
                raise TypeError(f'{cls.__name__} must subclass {registry.base_names} '
                                f'to be registered as a `{registry.name}` plugin.')
            with PluginRegistry._LOCK:
                if not exist_ok and entry in registry.entries:
                    raise ValueError(f'`{registry.name}` plugin `{entry}` is already registered '
                                     f'by {registry.entries[entry].__name__}.')
                registry.entries[entry] = cls
            return cls

        return _register

    @staticmethod
    def get(kind: Union[str, PluginKind], name: str) -> type:
        """The implementation class registered under ``name``."""
        registry = PluginRegistry.kind(kind)
        if name not in registry.entries:
            raise ValueError(f'`{registry.name}` plugin {name!r} is not registered '
                             f'(available: {sorted(registry.entries)}). Pass a registered name, or '
                             f'load your own with --external_plugins.')
        return registry.entries[name]

    @staticmethod
    def resolve(kind: Union[str, PluginKind], spec: Union[str, type, Any], *, config: Optional[Any] = None) -> Any:
        """A name / class / instance / plain callable -> something ready to be called.

        Kinds whose construction needs arguments of its own (``loss``) use :meth:`get` and instantiate
        themselves; this is for the plugins that are built from a Config and nothing else.
        """
        if isinstance(spec, str):
            spec = PluginRegistry.get(kind, spec)
        if isinstance(spec, type):
            return spec(args=config) if issubclass(spec, SwiftPlugin) else spec()
        if callable(spec):
            return spec
        raise ValueError(f'`{PluginRegistry.kind(kind).name}` plugin {spec!r} must be a registered name, '
                         f'a class, or a callable.')

    @staticmethod
    def display_name(plugin: Any) -> str:
        """How a resolved plugin is labelled in metrics and error messages."""
        return getattr(plugin, '__name__', None) or plugin.__class__.__name__

    @staticmethod
    def load_configured(plugin_config: Optional[Any]) -> List[str]:
        """Load every plugin source a run's ``PluginConfig`` names.

        ``None`` loads nothing (sources were already imported earlier in the config lifecycle).
        Built-in kinds are declared even when ``external_plugins`` is empty: a run may use a
        built-in plugin alone, and its kind must exist before the first resolve.
        """
        if plugin_config is None:
            return []
        _declare_builtin_kinds()
        return PluginRegistry.load_external(plugin_config.external_plugins)

    @staticmethod
    def load_external(paths: Union[str, Iterable[str], None]) -> List[str]:
        """Import user plugin sources so the ``@register`` calls inside them run.

        Each entry may be a local ``.py`` file, a local folder, or a ``hf://`` / ``ms://`` id; all go
        through twinkle's :func:`twinkle.utils.load_module` (unique path-derived module name, cached),
        so loading is idempotent and plugins never collide on a shared name.
        """
        raw_paths = [paths] if isinstance(paths, str) else list(paths or [])
        if not raw_paths:
            return []
        # Declare swift's own extension points first: a user plugin file may @register against any
        # built-in kind, which fails if that kind's declaring module has not been imported yet.
        _declare_builtin_kinds()
        from twinkle.utils import load_module
        for raw in raw_paths:
            load_module(raw)
        _publish_to_workers(raw_paths)
        logger.info(f'Loaded {len(raw_paths)} external plugin source(s): {raw_paths}')
        return list(raw_paths)


def _publish_to_workers(raw_paths: List[str]) -> None:
    """Record the loaded sources + the reload hook in the environment so every Ray worker inherits them.

    Local paths are resolved to absolute so a worker on another node (different CWD, no inherited
    ``sys.path``) still finds the file; hub ids pass through untouched.
    """
    published = [
        raw if raw.startswith(('hf://', 'ms://')) else str(Path(raw).expanduser().resolve()) for raw in raw_paths
    ]
    os.environ[_EXTERNAL_PLUGINS_ENV] = json.dumps(published)
    publish_worker_setup_hook(_WORKER_RELOAD_HOOK)


def _reload_external_in_worker() -> None:
    """Ray worker startup hook: re-import the driver's external plugins so their ``@register`` runs here.

    Runs once per worker process BEFORE any actor argument is deserialised, so plugin classes passed
    by reference resolve. Built-in kinds are declared first; ``load_external`` is idempotent.
    """
    raw = os.environ.get(_EXTERNAL_PLUGINS_ENV)
    sources = json.loads(raw) if raw else []
    if not sources:
        # Nothing to reload means the driver's publication did not reach this worker's runtime_env;
        # log it, since it surfaces as the same ModuleNotFoundError as the hook never running.
        logger.warning(f'worker plugin hook ran with nothing to reload: {_EXTERNAL_PLUGINS_ENV} is '
                       f'{"unset" if raw is None else "empty"}. A plugin the driver imported will fail '
                       'to deserialize in this worker.')
        return
    PluginRegistry.load_external(sources)
    # Plugin module names derive from resolved absolute paths; logging what this worker holds
    # separates a wrong-path reload from a failure elsewhere.
    logger.info(f'worker plugin hook reloaded {len(sources)} source(s) {sources}; '
                f'modules now {sorted(n for n in sys.modules if n.startswith("twinkle_plugin_"))}')
