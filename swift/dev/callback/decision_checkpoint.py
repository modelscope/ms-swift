# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

from typing import Optional

from swift.dev.callback.base import CALLBACK, CallbackControl, CallbackState, TrainCallback
from swift.dev.utils import get_logger
from swift.dev.utils.plugin import PluginRegistry

logger = get_logger()

__all__ = ['DecisionCheckpointCallback']


@PluginRegistry.register(CALLBACK, 'decision_checkpoint')
class DecisionCheckpointCallback(TrainCallback):
    """Write the attached ``scoring_head`` into every checkpoint dir (weights iff adapter run)."""

    def __init__(self, args=None, **kwargs):
        super().__init__(args=args, **kwargs)
        self._model = None
        self._save_weights: Optional[bool] = None

    def bind(self, model, save_weights: Optional[bool] = None) -> None:
        """Attach the model; ``save_weights`` fixes the adapter/full choice and is REQUIRED.

        The caller derives it from the run's own configuration (the recipe passes
        ``has_adapter(tuner_config)``). The callback never inspects the model's module graph:
        that graph only exists in-process, so probing it would behave differently under
        local/ray/remote. One config-driven code path for all three forms.
        """
        if save_weights is None:
            raise ValueError('decision_checkpoint: save_weights is required (derive it from the run '
                             'configuration, e.g. has_adapter(tuner_config)); the callback does not inspect '
                             'the model module graph.')
        self._model = model
        self._save_weights = save_weights

    def on_save(self, state: CallbackState, control: CallbackControl, checkpoint_dir: Optional[str] = None) -> None:
        if self._model is None or not checkpoint_dir:
            return
        # Capability probe, not a mode branch: a model without the sidecar face (e.g. the remote
        # handle, whose server save already persists the head) has nothing to write here.
        if getattr(self._model, 'save_scoring_head_sidecar', None) is None:
            return
        save_weights = self._save_weights
        # The write lease is taken where the head lives: the worker stages/uploads checkpoint_dir
        # itself; a driver-side staging dir would be unwritable from a worker on another node.
        try:
            saved = self._model.save_scoring_head_sidecar(checkpoint_dir, save_weights=save_weights)
        except Exception as e:  # noqa: BLE001 -- logged, then re-raised: the checkpoint is missing its head
            logger.error(f'decision_checkpoint: failed to save scoring_head to {checkpoint_dir} ({e}).')
            raise
        # One answer per worker (a list under ray, a bool otherwise); a worker without the
        # head answers False, and "no worker wrote it" must not be reported as saved.
        saved = saved if isinstance(saved, bool) else any(saved)
        if not saved:
            return
        from swift.dev.model.decision_head import ScoringHead
        if save_weights:
            logger.info(
                (f'decision: saved scoring_head ({ScoringHead.HEAD_WEIGHTS_NAME} + {ScoringHead.HEAD_META_NAME}) to '
                 f'{checkpoint_dir}.'))
        else:
            logger.info(f'decision: saved scoring_head meta ({ScoringHead.HEAD_META_NAME}) to {checkpoint_dir} '
                        '(weights in model state_dict).')
