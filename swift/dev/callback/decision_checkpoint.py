# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

from typing import Optional

from swift.dev.callback.base import CALLBACK, CallbackControl, CallbackState, TrainCallback
from swift.dev.utils import get_logger
from swift.dev.utils.plugin import PluginRegistry

logger = get_logger()

__all__ = ['DecisionCheckpointCallback']


def _is_adapter_model(model) -> bool:
    """Whether the bound model's live module is a PEFT adapter wrap (LoRA training)."""
    try:
        from peft import PeftModel
    except ImportError:
        return False
    inner = getattr(model, 'model', None)
    if isinstance(inner, PeftModel):
        return True
    return isinstance(getattr(inner, 'peft_model', None), PeftModel)


@PluginRegistry.register(CALLBACK, 'decision_checkpoint')
class DecisionCheckpointCallback(TrainCallback):
    """Write the attached ``scoring_head`` into every checkpoint dir (weights iff adapter run)."""

    def __init__(self, args=None, **kwargs):
        super().__init__(args=args, **kwargs)
        self._model = None
        self._save_weights: Optional[bool] = None

    def bind(self, model, save_weights: Optional[bool] = None) -> None:
        """Attach the model (head discovery); ``save_weights`` forces the adapter/full choice.

        ``None`` (the default) auto-detects from the live module (PEFT wrap -> weights, else
        meta-only); the recipe passes ``save_weights=has_adapter(tuner_config)`` so the choice
        follows the run's own configuration.
        """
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
        if save_weights is None:
            # Auto-detection reads the live module graph, which only exists in-process. Under ray
            # the driver-side remote_class handle never runs the component __init__, so the probe
            # would silently answer 'full' and drop the head weights -- refuse instead.
            if getattr(self._model, '_actors', None) is not None:
                raise ValueError('decision_checkpoint: pass save_weights explicitly under ray; the '
                                 'driver-side handle exposes no live module to auto-detect the adapter wrap.')
            save_weights = _is_adapter_model(self._model)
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
