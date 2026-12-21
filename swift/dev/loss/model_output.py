# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

from twinkle.data_format import LossOutput
from twinkle.loss import CrossEntropyLoss

from swift.dev.utils.naming import register_loss

__all__ = ['ModelOutputLoss']


@register_loss('model_output')
class ModelOutputLoss(CrossEntropyLoss):
    """Hand out the summed objective the model's own forward computed as ``outputs['loss']``.

    A family whose training forward computes its objective inside the model (several heads, non
    text targets) publishes a loss summed over its supervised positions; this loss only reduces it
    the way the trainer asked. The supervised positions are the ``labels`` entries that are not
    the ignore index, so gradient-accumulation scaling is the cross-entropy one.
    """

    require_logits = False
    require_logps = False

    def __init__(self, ignore_index: int = -100, reduction: str = 'mean', **kwargs):
        # The builder always forwards the supervised defaults (dft=False, label_smoothing=0); those
        # are no-ops here. Only an *enabled* per-token option would be silently swallowed, so refuse
        # those rather than the mere presence of a disabled default.
        enabled = sorted(name for name, value in kwargs.items() if value)
        if enabled:
            raise ValueError('model_output loss reduces the loss the model computed itself and takes no '
                             f'per-token options; got enabled {enabled}.')
        super().__init__(ignore_index=ignore_index, reduction=reduction)

    def __call__(self, inputs, outputs, **kwargs):
        loss = outputs.get('loss')
        if loss is None:
            raise ValueError("model_output loss needs the model's forward to return 'loss' in its outputs.")
        # The model already summed over its supervised positions; the token count only scales
        # gradient accumulation, exactly as the cross-entropy token mask does.
        num_tokens = (inputs['labels'] != self.ignore_index).sum().clamp(min=1)
        if self.reduction == 'sum':
            return LossOutput(loss=loss, num_tokens=num_tokens)
        return LossOutput(loss=loss / num_tokens.to(loss.dtype), num_tokens=0)
