# Copyright (c) ModelScope Contributors. All rights reserved.
"""Reward rules of coding_pro.sh: the defect and truncation channels of the mixed reward.

The reward fold of the refined recipe has three sources:
- the checklist pass rate (run gate + component/constraint/dynamic checklist), scored by
  score_page_pro via run_checks and returned as its score vector's first slot;
- the screenshot RM score (posted by score_page_pro when served), the vector's second slot;
- rewards.orm    (the two rules below, weighted by --orm_weights).
The vector folds into rewards.env at --sandbox_reward_weights and --env_reward_weight; the orm
rules carry their own weights, which is where the defect penalty is tuned.
"""
from typing import Any, List

from swift.dev.reward.reward import RewardRule
from swift.dev.utils.plugin import PluginRegistry

__all__ = ['PageDefects', 'TruncationPenalty']


@PluginRegistry.register('reward', 'page_defects')
class PageDefects(RewardRule):
    """Penalise defects the checklist does not cover: console/page errors and external requests.

    Reads the census score_page_pro returned in traj['episode_end']; an episode that never
    reached the census (crash, no page) gets the load-failure penalty instead.
    """

    def __call__(self, trajectories, **kwargs) -> List[float]:
        rewards = []
        for trajectory in trajectories:
            census = trajectory.get('episode_end') or {}
            if not isinstance(census, dict) or not census.get('load_ok', False):
                rewards.append(-0.5)
                continue
            penalty = (-0.1 * census.get('console_errors', 0) - 0.1 * census.get('page_errors', 0)
                       - 0.2 * census.get('external_requests', 0))
            rewards.append(max(-1.0, penalty))
        return rewards


@PluginRegistry.register('reward', 'truncation_penalty')
class TruncationPenalty(RewardRule):
    """A cut-off episode never reached the browser check; penalise it so the policy learns to fit
    the page inside the completion budget instead of writing half a page (the 1024-token failure
    mode documented in ../coding.sh)."""

    def __call__(self, trajectories, **kwargs) -> List[float]:
        return [-0.5 if trajectory.get('truncated') else 0.0 for trajectory in trajectories]
