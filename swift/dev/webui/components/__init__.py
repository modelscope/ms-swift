# Copyright (c) ModelScope Contributors. All rights reserved.
"""Built-in component bindings; importing this package registers them into COMPONENT_CLASSES."""
from . import data, encoding, resources, signals, training  # noqa: F401 -- registration side effect


def _register_all() -> None:
    from ..component import register_component
    from .data import (ChallengerComponent, DataloaderComponent, GenerateStage,
                       ScoreStage, SelectStage, StreamingDriverComponent)
    from .encoding import EncodeStage, KlEstimateStage
    from .resources import (ApiEndpointComponent, CodeComponent, DatasetComponent,
                            GroupRuleComponent, LossComponent, ModelComponent,
                            RolloutComponent, SamplerComponent, SandboxEnvComponent,
                            ScorerComponent, ToolsetComponent)
    from .signals import AdvantageStage, ModelForwardStage, PrivilegedViewStage
    from .tasks import (DeployTask, EvalTask, HubPushTask, InferTask, MergeTask,
                        QuantizeTask, TemperatureCalibrationTask)
    from .training import (CheckpointStage, TrainStepStage, WeightAverageStage,
                           WeightSyncStage)
    for cls in (
            ModelComponent, DatasetComponent, SamplerComponent,
            RolloutComponent, GroupRuleComponent, LossComponent, ScorerComponent,
            ToolsetComponent, SandboxEnvComponent,
            ApiEndpointComponent, CodeComponent,
            DataloaderComponent, StreamingDriverComponent, ChallengerComponent,
            GenerateStage, ScoreStage, SelectStage, EncodeStage, KlEstimateStage,
            ModelForwardStage, PrivilegedViewStage, AdvantageStage,
            TrainStepStage, WeightSyncStage, WeightAverageStage,
            CheckpointStage, MergeTask, QuantizeTask, EvalTask, InferTask,
            DeployTask, HubPushTask, TemperatureCalibrationTask):
        register_component(cls)


_register_all()
