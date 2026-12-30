# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

from twinkle.model.tasks import get_task_spec_obj
from twinkle.model.transformers import TransformersModel as TwinkleTransformersModel


class TransformersModel(TwinkleTransformersModel):

    def _forward_with_task_readout(self, unwrapped_model, task, inputs, adapter_name=None):
        # Custom forwards bypass Twinkle's readout hook. Only the outer PEFT host owns the adapter heads.
        if (task == 'decision' and getattr(unwrapped_model, 'task_forward', None) is not None
                and getattr(unwrapped_model, 'task_heads', None) is not None):
            head = get_task_spec_obj(task).head_for(unwrapped_model, adapter_name)
            inputs = dict(inputs, decision_head=head)
        return super()._forward_with_task_readout(unwrapped_model, task, inputs, adapter_name)
