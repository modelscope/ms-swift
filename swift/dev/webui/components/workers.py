# Copyright (c) ModelScope Contributors. All rights reserved.
"""The worker-side bodies of the session-side stages that touch the batch.

A ``StageComponent`` runs in the session process; when its body has to read the batch (tokenise
rows, reduce logps) that body lives HERE as a twinkle remote class, built with ``remote_group``:
the numeric group under ray (the batch and the forward handles are resolved on that worker -- the
session only passes handles on), or no group in a served-model session (the body runs in-process:
that session may carry data, the ray driver may not). The bodies raise ``ValueError`` -- a plain,
picklable type that survives the trip back to whichever consumer collects the result.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from twinkle import remote_class, remote_function

#: The forward task each task-specific format encodes for when ``model_config.task_type`` is unset
#: (the recipes' ``task_type = model_config.task_type or <default>``).
FORMAT_TASK = {'seq_cls': 'seq_cls', 'embedding': 'embedding', 'reranker': 'reranker', 'decision': 'decision'}


def format_task(fmt: str, model_kv: Optional[dict]) -> str:
    """The forward task a format encodes for: the model's task_type, else the format's own."""
    return str(dict(model_kv or {}).get('task_type') or FORMAT_TASK.get(fmt) or 'causal_lm')


@remote_class(execute='first')
class RowEncoder:
    """One batch of standard rows -> forward features under a declared format.

    The template (and its tokenizer) is built in THIS process at construction, so the tokenisation
    never runs in the session. Already-encoded inputs (a rollout trajectory) are the authority and
    pass through untouched.
    """

    def __init__(self, tokenizer: str, template_kv: dict, model_kv: dict, fmt: str, data_parallel_size: int = 1,
                 node_id: str = 'encode'):
        from .resources import build_template_from
        self.node_id = node_id
        self.fmt = fmt
        self.data_parallel_size = int(data_parallel_size or 1)
        self.template = build_template_from(
            str(tokenizer or ''), dict(template_kv or {}), node_id, model_kv=dict(model_kv or {}),
            task_type=format_task(fmt, model_kv))

    @remote_function(execute='first', collect='first')
    def encode(self, rows: Any) -> Dict[str, Any]:
        """``{'features', 'kl_features', 'label'}``; the KTO-only outputs are None for other formats."""
        from .resources import is_encoded
        data = list(rows if isinstance(rows, list) else (rows or {}).get('rows', []))
        if not data:
            raise ValueError(f'{self.node_id}: encode needs a non-empty batch of rows')
        if is_encoded(data):
            return {'features': data, 'kl_features': None, 'label': None}
        if self.fmt == 'preference_pairs':
            if len(data) % self.data_parallel_size:
                raise ValueError(
                    f'{self.node_id}: preference updates need a record count divisible by '
                    f'data_parallel_size={self.data_parallel_size}; got {len(data)} records (each rank must '
                    'receive whole chosen/rejected pairs)')
            return {'features': self._preference_pairs(data), 'kl_features': None, 'label': None}
        if self.fmt == 'kto':
            features, kl_features, labels = self._kto(data)
            return {'features': features, 'kl_features': kl_features, 'label': labels}
        if self.fmt == 'conversation':
            result = self.template.batch_encode(data)
            return {'features': result if isinstance(result, list) else [result], 'kl_features': None, 'label': None}
        # seq_cls / embedding / reranker / decision: the template's own task encoder per row.
        features = [self.template.encode(row) for row in data]
        return {'features': features, 'kl_features': None, 'label': None}

    def _side(self, encoded: Any, name: str, what: str) -> Dict[str, Any]:
        """One side of a preference / KTO encode as a standalone feature.

        ``length`` is per-side bookkeeping the collator does not consume; drop it so the feature is
        just the model inputs (the recipe encoder's ``_strip_side`` contract).
        """
        feature = dict((encoded or {}).get(name) or {})
        feature.pop('length', None)
        if 'input_ids' not in feature:
            raise ValueError(
                f'{self.node_id}: the {what} row produced no {name!r} sequence; '
                f'{what} training needs that side of every row')
        return feature

    def _preference_pairs(self, rows: List[dict]) -> List[dict]:
        from swift.dev.template.inputs import preference_sample_from_row
        features: List[dict] = []
        for row in rows:
            encoded = self.template.encode(preference_sample_from_row(row))
            features.append(self._side(encoded, 'chosen', 'preference'))
            features.append(self._side(encoded, 'rejected', 'preference'))
        return features

    def _kto(self, rows: List[dict]) -> tuple:
        """KTO: completion features + the mismatched KL batch + labels.

        The pairing and truncation policy is the template layer's (``swift.dev.template.preference``,
        shared with the recipe encoder); this body only converts rows to typed samples and reads
        the nested result.
        """
        from swift.dev.template.inputs import kto_sample_from_row
        from swift.dev.template.preference import encode_kto_pair, last_assistant_content, mismatched_completions
        completions = [last_assistant_content(row) for row in rows]
        features: List[dict] = []
        kl_features: List[dict] = []
        labels: List[bool] = []
        for row, kl_completion in zip(rows, mismatched_completions(completions)):
            pair = kto_sample_from_row({**row, 'rejected_response': kl_completion})
            encoded = encode_kto_pair(
                self.template, lambda: self.template.encode(pair),
                lambda: self.template.encode(kto_sample_from_row(row)))
            features.append(self._side(encoded, 'chosen', 'KTO'))
            kl_features.append(self._side(encoded, 'rejected', 'KTO'))
            labels.append(bool(encoded['label']))
        return features, kl_features, labels


@remote_class(execute='first')
class SequenceKl:
    """z_KL = mean(seq_logp_policy - seq_logp_ref).clamp(min=0) over a KTO KL batch.

    Both forwards arrive as the two ``model_forward`` nodes' whole outputs (their ``logps``
    channel read by name); the result is a detached scalar the KTO loss reads as its reference
    point.
    """

    def __init__(self, node_id: str = 'kl_estimate'):
        self.node_id = node_id

    @remote_function(execute='first', collect='first')
    def z_kl(self, policy: Any, reference: Any, features: Any) -> float:
        from swift.dev.utils.scoring import sequence_logps
        from ..numeric import lane_rows
        rows = list(features or [])
        if policy is None or reference is None or not rows:
            raise ValueError(
                f'{self.node_id}: kl_estimate needs the policy and reference logps forwards and the KL batch')
        policy_seq = sequence_logps(lane_rows(policy, ('logps', ), self.node_id, 'the policy forward'), rows)
        reference_seq = sequence_logps(lane_rows(reference, ('logps', ), self.node_id, 'the reference forward'), rows)
        return float((policy_seq - reference_seq).mean().clamp(min=0).detach())
