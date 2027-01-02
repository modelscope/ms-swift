# Copyright (c) ModelScope Contributors. All rights reserved.
"""The 'harness' plugin kind: an external agent program (codex, ms_agent, or your own) the rollout
runs per episode; ``build()`` returns the twinkle CliAgent instance, while the rollout owns the
callback endpoint, the per-episode env session and the generation accounting."""
from twinkle_agentic.harness.base import CliAgent

from swift.dev.utils.plugin import PluginRegistry, SwiftPlugin

__all__ = ['HarnessPlugin', 'harness']


class HarnessPlugin(SwiftPlugin):
    """Build the :class:`CliAgent` a rollout episode runs.

    Constructed once per run (``args=RolloutConfig``), asked for the agent once; the
    rollout starts one instance of the program per episode, in that episode's session.
    """

    def build(self) -> CliAgent:
        raise NotImplementedError

    def _agent_kwargs(self) -> dict:
        # RolloutConfig.harness_timeout overrides the CliAgent default episode bound when set.
        if self.args is not None and getattr(self.args, 'harness_timeout', None) is not None:
            return {'timeout': self.args.harness_timeout}
        return {}


#: The kind: selected by ``RolloutConfig.harness``.
harness = PluginRegistry.register_kind('harness', HarnessPlugin, config_field='harness')


# The built-in programs, under the names the config accepts.
@PluginRegistry.register('harness', 'codex')
class _Codex(HarnessPlugin):

    def build(self) -> CliAgent:
        from twinkle_agentic.harness.codex import CodexAgent
        return CodexAgent(**self._agent_kwargs())


@PluginRegistry.register('harness', 'ms_agent')
class _MSAgent(HarnessPlugin):

    def build(self) -> CliAgent:
        from twinkle_agentic.harness.ms_agent import MsAgent
        return MsAgent(**self._agent_kwargs())
