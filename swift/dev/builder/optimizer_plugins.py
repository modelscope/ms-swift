# Copyright (c) ModelScope Contributors. All rights reserved.
"""The ``param_groups`` extension point: plugins return declarative, serializable param-group rules
(not callables) so the spec crosses the Ray boundary and twinkle applies it worker-side on both
backends; the rule grammar is documented on ``build_param_groups_spec``."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from swift.dev.utils.plugin import PluginRegistry, SwiftPlugin

__all__ = ['ParamGroupsPlugin', 'PARAM_GROUPS']


class ParamGroupsPlugin(SwiftPlugin):
    """Return extra optimizer param-group rules for a run.

    ``__call__`` receives the run's ``TrainConfig`` and ``TunerConfig`` (``None`` on a full-parameter
    run) and returns rules in the :func:`~swift.dev.builder.optimizer.build_param_groups_spec` grammar. The
    built-in per-tower / LoRA+ rules come first and the first rule matching a parameter wins, so a
    plugin appended here only claims parameters no built-in rule already matched.

    Example::

        @PluginRegistry.register('param_groups', 'no_decay_embeddings')
        class NoDecayEmbeddings(ParamGroupsPlugin):
            def __call__(self, *, train_config, tuner_config):
                return [{'match': {'module_type': 'Embedding'}, 'weight_decay': 0.0}]
    """

    def __call__(self, *, train_config: Any, tuner_config: Optional[Any]) -> List[Dict[str, Any]]:
        raise NotImplementedError


#: Declared in the base's own module (never ``__init__.py``) so the kind exists before any register
#: decorator runs; listed in ``PluginRegistry._BUILTIN_KIND_MODULES`` for ``--external_plugins``.
PARAM_GROUPS = PluginRegistry.register_kind('param_groups', ParamGroupsPlugin, config_field='param_groups_plugins')
