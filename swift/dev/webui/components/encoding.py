# Copyright (c) ModelScope Contributors. All rights reserved.
"""The canvas's explicit encoding stages: raw rows -> forward features.

The format is a PARAMETER here (``format``), validated against the standard-row contract
(``swift.dev.dataset.schema``), never inferred from the rows' shape: the layout a batch gets is a
decision the canvas must show. Every consumer downstream (train_step, model_forward) receives the
same feature list verbatim, so the policy and the reference forwards can never disagree on it.

Both stages are thin session-side bindings: the row-contract check runs here (rows are text), the
batch work runs on :mod:`workers` (the numeric group under ray, in-process when served) and the
session only passes handles on -- see ``numeric.py`` for the data-pressure rule.
"""
from __future__ import annotations

from typing import Any, Dict

from ..component import ComponentError, StageComponent
from ..numeric import deref, numeric_group
from .workers import RowEncoder, SequenceKl, format_task


class EncodeStage(StageComponent):
    """encode: one batch of standard rows -> forward features under a declared format.

    ``format`` names WHAT the rows are (the custom-dataset contract's objectives); the template's
    task head comes from ``model_config.task_type`` (the same dict the model node carries). KTO
    also emits the mismatched KL batch and the per-row binary labels; other formats leave those
    outputs ``None``.
    """

    type = 'encode'

    def _encoder(self) -> Any:
        encoder = getattr(self, '_encoder_instance', None)
        if encoder is None:
            import uuid
            fmt = str(self.params.get('format') or 'conversation')
            # instance_id feeds the actor NAME (group + class + id): the node id keeps same-type
            # nodes distinct, the random suffix keeps a rebuilt node from colliding with its
            # predecessor whose kill may not have landed yet.
            encoder = self._encoder_instance = RowEncoder(
                str(self.params.get('tokenizer') or ''),
                dict(self.params.get('template_config') or {}),
                dict(self.params.get('model_config') or {}), fmt,
                data_parallel_size=int(self.params.get('data_parallel_size', 1) or 1), node_id=self.node_id,
                remote_group=numeric_group(self), instance_id=f'{self.node_id}-{uuid.uuid4().hex[:8]}')
        return encoder

    def release(self) -> None:
        """Kill the encoder's worker: the session calls this on invalidation (param change /
        graph revision), so the actor never outlives the component that built it."""
        encoder = getattr(self, '_encoder_instance', None)
        self._encoder_instance = None
        if encoder is not None:
            try:
                encoder.close()
            except Exception:
                pass

    def invoke(self, inputs: Dict[str, Any], batch: Any) -> Dict[str, Any]:
        from swift.dev.dataset.schema import validate_standard_row
        from ..numeric import deref
        from .resources import is_encoded

        data = inputs.get('batch')
        data = deref(data) if data is not None else batch
        rows = list(data if isinstance(data, list) else (data or {}).get('rows', []))
        if not rows:
            raise ComponentError(f'{self.node_id}: encode needs a non-empty batch of rows')
        fmt = str(self.params.get('format') or 'conversation')
        # Already-encoded inputs (a rollout trajectory) are the authority: pass them through.
        if not is_encoded(rows):
            task_type = format_task(fmt, dict(self.params.get('model_config') or {}))
            mode = {'preference_pairs': 'rlhf', 'kto': 'kto'}.get(fmt)
            for row in rows:
                try:
                    validate_standard_row(row, task_type=task_type, mode=mode)
                except ValueError as exc:
                    raise ComponentError(
                        f"{self.node_id}: a row does not match format={fmt!r} ({exc})") from None
        # ``[key]`` on a lazy result is a remote projection (the features never pass through the
        # session here); on an in-process result it is the dict lookup.
        result = self._encoder().encode(rows)
        kto = fmt == 'kto'
        return {
            'features': result['features'],
            'kl_features': result['kl_features'] if kto else None,
            'label': result['label'] if kto else None,
        }


class KlEstimateStage(StageComponent):
    """kl_estimate: z_KL = mean(seq_logp_policy - seq_logp_ref).clamp(min=0) over the KL batch.

    Both forwards arrive as MODEL_OUTPUT lanes (``logps``) from the two ``model_forward`` nodes
    that scored the same KL features; the result is a detached scalar the KTO loss reads as its
    reference point. Omitting the node (or its lane) is the ``calculate_KL=False`` spelling.
    The handles are handed to the worker unresolved; only the scalar comes back.
    """

    type = 'kl_estimate'

    def _estimator(self) -> Any:
        estimator = getattr(self, '_estimator_instance', None)
        if estimator is None:
            import uuid
            estimator = self._estimator_instance = SequenceKl(
                node_id=self.node_id, remote_group=numeric_group(self),
                instance_id=f'{self.node_id}-{uuid.uuid4().hex[:8]}')
        return estimator

    def release(self) -> None:
        estimator = getattr(self, '_estimator_instance', None)
        self._estimator_instance = None
        if estimator is not None:
            try:
                estimator.close()
            except Exception:
                pass

    def invoke(self, inputs: Dict[str, Any], batch: Any) -> Dict[str, Any]:
        policy = inputs.get('policy')
        reference = inputs.get('reference')
        features = inputs.get('batch')
        features = features if features is not None else batch
        if policy is None or reference is None or features is None:
            raise ComponentError(
                f'{self.node_id}: kl_estimate needs the policy and reference logps forwards and the KL batch')
        # The scalar IS the control value the KTO loss reads: the one small read-back this stage
        # makes (a blocking wait for the forwards to finish, as the DAG would do anyway).
        return {'z_kl': float(deref(self._estimator().z_kl(policy, reference, features)))}
