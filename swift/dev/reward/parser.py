# Copyright (c) ModelScope Contributors. All rights reserved.
"""The 'reward_parser' plugin kind: user code that reads a generative judge's verdict text.

A generative judge answers in free text, so the score is whatever convention the reader defines.
The built-in convention is ``Reward: <score>`` (:func:`swift.dev.reward.scorer.parse_judge_score`);
a judge trained or prompted to answer differently needs its own reader, and that reader must apply
wherever the judge runs -- riding the policy sampler, on its own engine, or behind an http endpoint.
"""
from typing import Optional

from swift.dev.utils.plugin import PluginRegistry, SwiftPlugin

__all__ = ['RewardParser', 'reward_parser']


class RewardParser(SwiftPlugin):
    """Read one judge verdict into a score.

    Constructed once per run (``args=RewardConfig``) and called once per candidate with the judge's
    decoded text. Return ``None`` when the text carries no score: it is recorded as ``nan`` and
    skipped by the nan-aware reward fold, rather than ranked as a genuinely bad candidate.

    Example::

        @PluginRegistry.register('reward_parser', 'json_verdict')
        class JsonVerdict(RewardParser):
            def __call__(self, text):
                import json
                try:
                    return float(json.loads(text)['score'])
                except (ValueError, KeyError, TypeError):
                    return None
    """

    def __call__(self, text: Optional[str]) -> Optional[float]:
        raise NotImplementedError


#: The kind: selected by ``RewardConfig.orm_parser`` / ``RewardConfig.prm_parser``.
reward_parser = PluginRegistry.register_kind('reward_parser', RewardParser, config_field='orm_parser')
