# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import asyncio
import inspect
from typing import Any, Callable, List, Optional, Sequence, Tuple

from swift.dev.utils.plugin import PluginRegistry, SwiftPlugin
from twinkle.data_format import ground_truth, last_assistant_text
from twinkle.reward.base import Reward

# A reward rule: (trajectories, **kwargs) -> one score per trajectory.
RewardFunc = Callable[..., List[float]]

__all__ = ['RewardRule', 'RewardFunc', 'get_reward_funcs', 'is_registered_reward']


class RewardRule(SwiftPlugin, Reward):
    """A swift reward rule over trajectory rows: ``__call__(trajectories, **kwargs)``.

    A row is a trajectory dict (``messages`` + flat extras + ``response_token_ids``) -- one
    shape for every reward kind.
    """

    @staticmethod
    def completion(trajectory: Any) -> str:
        """The newest assistant turn's text -- the completion a rule scores."""
        return last_assistant_text(trajectory)

    @staticmethod
    def column(trajectory: Any, key: str, default: Any = None) -> Any:
        """A row's dataset label: the packed ``user_data`` entry, or the flat column, or ``default``."""
        value = ground_truth(trajectory, key)
        return default if value is None else value


def is_registered_reward(spec: Any) -> bool:
    """True when ``spec`` is a reward RULE rather than a reward-model id.

    A registered name, a plugin class, or an already-callable reward is a rule; anything else is
    a reward-model id. Registered-name-first.
    """
    from .rules import REWARD  # imported lazily (rules imports this module for the rule base)

    if isinstance(spec, str):
        return spec in PluginRegistry.kind(REWARD).entries
    return isinstance(spec, type) or callable(spec)


class _AwaitableToSync:
    """Call ``func`` and run a returned coroutine to completion -- the async-reward seam.

    The scoring loop invokes rewards synchronously; an async plugin is resolved with one
    ``asyncio.run``, so its internal gather still overlaps its batch's round trips.
    """

    def __init__(self, func: RewardFunc):
        self._func = func
        # display_name() reads __name__ first, so the shell keeps the reward's metric label.
        self.__name__ = PluginRegistry.display_name(func)

    def __call__(self, *args, **kwargs):
        result = self._func(*args, **kwargs)
        if inspect.isawaitable(result):
            result = asyncio.run(result)
        return result


def get_reward_funcs(reward_funcs: Sequence[Any],
                     config: Optional[Any] = None) -> Tuple[List[RewardFunc], List[str]]:
    """Resolve reward specs to callables + display names.

    A spec is a name registered at the ``reward`` extension point (instantiated as ``cls(args=config)``
    so the plugin reads its own hyperparameters off the Config), a plugin class, or an already-callable
    reward function passed through unchanged. ``names`` are suitable for per-reward metric keys.
    """
    funcs: List[RewardFunc] = []
    names: List[str] = []
    from .rules import REWARD

    for spec in reward_funcs:
        func = PluginRegistry.resolve(REWARD, spec, config=config)
        funcs.append(_AwaitableToSync(func))
        names.append(PluginRegistry.display_name(func))
    return funcs, names
