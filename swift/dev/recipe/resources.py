# Copyright (c) ModelScope Contributors. All rights reserved.
"""Owned resource declarations; algorithms do not define separate policy lifecycles."""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, List, Optional, Tuple

if TYPE_CHECKING:
    from twinkle.advantage.base import Advantage
    from twinkle.dataloader import DataLoader
    from twinkle.processor import RoutingReplay, TrajectoryFilter, TrajectoryUpdate
    from twinkle.reward import FunctionWorker, GenerativeWorker
    from twinkle_agentic.async_rl import ClusterAdapter
    from twinkle_agentic.rollout import MultiTurnRollout

    from swift.dev.recipe.online import RolloutSampler, WeightSync
    from swift.dev.recipe.preparation import ModelProcessor, TrainingModel
    from swift.dev.reward.prm import PRMSegmentWorker
    from swift.dev.template import Template
    from swift.dev.utils.scoring import PrivilegedView


@dataclass(kw_only=True)
class OfflineResources:
    model: TrainingModel
    processor: ModelProcessor
    template: Template
    dataloader: DataLoader
    eval_dataloader: Optional[DataLoader]
    total_opt_steps: int
    task_type: Optional[str]
    forward_task: str


@dataclass(kw_only=True)
class OnlineResources:
    model: TrainingModel
    sampler: RolloutSampler
    rollout: MultiTurnRollout
    engine: WeightSync
    sampling_params: dict
    colocate: bool

    def owned(self) -> List[Tuple[str, Any]]:
        """The actors ``finalize_rl_resources`` does not close by name, as ``(label, actor)``."""
        return []

    def closers(self) -> List[Tuple[str, int, Callable[[], None]]]:
        """``owned()`` reduced to what has a ``close``, in the order the teardown should run."""
        return [
            (label, id(actor), close)
            for label, actor in self.owned()
            if actor is not None and callable(close := getattr(actor, "close", None))
        ]


@dataclass(kw_only=True)
class PolicyResources(OnlineResources):
    advantage: Advantage
    critic: Optional[TrainingModel] = None
    adapter: Optional[ClusterAdapter] = None
    reference: Optional[TrainingModel] = None
    teacher: Optional[TrainingModel] = None
    orm_scorers: list[FunctionWorker | GenerativeWorker] = field(default_factory=list)
    orm_names: list[str] = field(default_factory=list)
    prm_scorers: list[FunctionWorker] = field(default_factory=list)
    prm_names: list[str] = field(default_factory=list)
    privileged: Optional[PrivilegedView] = None
    routing: Optional[RoutingReplay] = None
    traj_filter: Optional[TrajectoryFilter] = None
    prm_segment: Optional[PRMSegmentWorker] = None
    traj_update: Optional[TrajectoryUpdate] = None

    def owned(self) -> List[Tuple[str, Any]]:
        return [
            ("adapter", self.adapter),
            ("reference", self.reference),
            ("teacher", self.teacher),
            ("advantage", self.advantage),
            ("routing", self.routing),
            ("privileged", self.privileged),
            ("traj_filter", self.traj_filter),
            ("prm_segment", self.prm_segment),
            ("traj_update", self.traj_update),
            *((f"orm_scorers[{i}]", scorer) for i, scorer in enumerate(self.orm_scorers)),
            *((f"prm_scorers[{i}]", scorer) for i, scorer in enumerate(self.prm_scorers)),
        ]


@dataclass(kw_only=True)
class DistillResources(OnlineResources):
    """The distillation cluster; ``teacher_options`` describes the teachers for :func:`teacher_signal`."""

    teachers: list[TrainingModel]
    signal: str
    teacher_options: dict[str, Any]
    adapter: Optional[ClusterAdapter] = None
    privileged: Optional[PrivilegedView] = None

    def owned(self) -> List[Tuple[str, Any]]:
        return [
            ("adapter", self.adapter),
            ("privileged", self.privileged),
            *((f"teachers[{i}]", teacher) for i, teacher in enumerate(self.teachers)),
        ]


@dataclass(kw_only=True)
class RFTResources(OnlineResources):
    orm_scorers: list[FunctionWorker | GenerativeWorker]
    orm_scorer_names: list[str]

    def owned(self) -> List[Tuple[str, Any]]:
        return [*((f"orm_scorers[{i}]", scorer) for i, scorer in enumerate(self.orm_scorers))]
