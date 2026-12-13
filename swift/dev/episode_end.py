# Copyright (c) ModelScope Contributors. All rights reserved.
"""The 'episode_end' plugin kind: user code the rollout runs when an episode ends, inside the
episode's sandbox session and before that session closes."""
from typing import Any

from swift.dev.utils.plugin import PluginRegistry, SwiftPlugin

__all__ = ['EpisodeEndPlugin', 'episode_end']


class EpisodeEndPlugin(SwiftPlugin):
    """What runs for an episode the moment it ends.

    Constructed once per run (``args=RolloutConfig``) and handed to the rollout, which calls it
    once per episode with ``(trajectory, env, episode_id)``: ``env`` is the episode's sandbox
    session, still open, so the plugin may run scripts in it. The return value lands in
    ``RolloutStatus.extra``.
    """

    def __call__(self, trajectory: Any, env: Any, episode_id: str) -> Any:
        raise NotImplementedError


#: The kind: selected by ``RolloutConfig.episode_end``.
episode_end = PluginRegistry.register_kind('episode_end', EpisodeEndPlugin, config_field='episode_end')
