# Copyright (c) ModelScope Contributors. All rights reserved.
# The offline RLHF family's batch encoder + console line: raw rows -> forward kwargs.
from __future__ import annotations

from twinkle.processor import PrecollatedBatch, is_precollated_batch
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from swift.dev.utils.logger import get_logger

if TYPE_CHECKING:
    from swift.dev.model import TrainableModel

logger = get_logger()


def _strip_preference_side(encoded: dict, prefix: str) -> dict:
    """Extract one ``<prefix>_*`` side of an encoded preference row."""
    feature = {key[len(prefix) + 1:]: value for key, value in encoded.items() if key.startswith(prefix + '_')}
    feature.pop('length', None)
    return feature


def preference_row_transform(rows: List[dict]) -> List[dict]:
    """Flatten already-encoded preference rows into the interleaved DPO layout."""
    features: List[dict] = []
    for row in rows:
        for encoded in row if isinstance(row, (list, tuple)) else [row]:
            for prefix in ('chosen', 'rejected'):
                feature = _strip_preference_side(encoded, prefix)
                # The processor re-derives the model-specific position layout from media/input ids.
                feature.pop('position_ids', None)
                if 'input_ids' not in feature:
                    raise ValueError(f'preference row did not encode a {prefix!r} sequence (no {prefix}_input_ids).')
                features.append(feature)
    return features


class PreferenceBatchEncoder:
    """Build one update's preference inputs and reference signals for training or evaluation.

    Its ``__call__`` is the shared loop's ``micro_step_fn`` seam, so the same encoding and
    reference-forward preparation feed both training and val-loss evaluation, with no backend
    branch here. The model owns micro-batch splitting.
    """

    def __init__(self,
                 model: 'TrainableModel',
                 template: Any,
                 *,
                 rl_type: str,
                 reference: Optional[Any] = None,
                 calculate_kl: bool = True,
                 input_data_world_size: int = 1,
                 offload_ref_model: bool = False):
        self.model = model
        self.template = template
        self.rl_type = rl_type
        self.reference = reference
        #: Move the separately built reference to the CPU between its forwards: under
        #: --sampler_mode colocate it shares the trainer's cards, one set of weights at a time.
        self.offload_ref_model = offload_ref_model
        #: KTO only: whether to estimate the z_KL reference point from a mismatched KL batch. Off
        #: (``calculate_KL=False``) anchors the KTO loss at z_KL=0 and skips the two extra KL forwards.
        self.calculate_kl = calculate_kl
        self.input_data_world_size = input_data_world_size
        #: RM scores a num_labels=1 seq_cls head (no labels, no logps); the rest read per-token labels.
        self._is_reward = rl_type == 'rm'

    def _encode_pair(self, row: dict) -> List[dict]:
        """Encode one raw preference row into ``[chosen_feature, rejected_feature]``.

        The template (mode rlhf) yields a single dict with ``chosen_*`` / ``rejected_*`` keys; we
        strip the prefixes back into two standalone InputFeatures. RM (seq_cls) has no labels, so
        only input_ids survive -- RewardLoss scores the head's logits, not logps.
        """
        if 'chosen_input_ids' in row and 'rejected_input_ids' in row:
            return preference_row_transform([row])
        encoded = self.template.encode(row)
        pair = []
        for prefix in ('chosen', 'rejected'):
            feature = _strip_preference_side(encoded, prefix)
            if 'input_ids' not in feature:
                raise ValueError(f'preference row did not encode a {prefix!r} sequence (no {prefix}_input_ids). '
                                 f'rl_type={self.rl_type} needs paired chosen/rejected data.')
            pair.append(feature)
        return pair

    def _interleave(self, rows: List[dict]) -> List[dict]:
        """Raw rows -> interleaved feature list ``[chosen_1, rejected_1, chosen_2, rejected_2, ...]``."""
        features: List[dict] = []
        for row in rows:
            features.extend(self._encode_pair(row))
        return features

    def _encode_kto_batch(self, rows: List[dict]) -> Tuple[List[dict], List[dict], List[bool]]:
        """Encode a KTO batch into ``(completion_features, kl_features, labels)``.

        KTO is UNPAIRED: each row is one completion with a binary ``label``. The loss also needs a
        reference point z_KL estimated over a MISMATCHED "KL batch" -- each prompt paired with an
        unrelated completion (the pairing rule is ``template.preference.mismatched_completions``);
        ``rejected_response`` reuses the template's kto encode (``chosen_*`` / ``rejected_*`` /
        ``label`` in one pass).
        """
        from swift.dev.template.preference import last_assistant_content, mismatched_completions
        completions = [last_assistant_content(row) for row in rows]
        completion_features: List[dict] = []
        kl_features: List[dict] = []
        labels: List[bool] = []
        for row, kl_completion in zip(rows, mismatched_completions(completions)):
            encoded = self._encode_kto_pair(row, kl_completion)
            completion = _strip_preference_side(encoded, 'chosen')
            if 'input_ids' not in completion:
                raise ValueError('KTO row did not encode a completion (no chosen_input_ids).')
            completion_features.append(completion)
            kl_features.append(_strip_preference_side(encoded, 'rejected'))
            labels.append(bool(encoded['label']))
        return completion_features, kl_features, labels

    def _encode_kto_pair(self, row: dict, kl_completion: str) -> dict:
        """Encode one (chosen, mismatched-KL) pair; the truncation policy is the shared
        ``template.preference.encode_kto_pair`` (this class only supplies the legacy-mode rows)."""
        from swift.dev.template.preference import encode_kto_pair
        pair = {**row, 'rejected_response': kl_completion}
        return encode_kto_pair(self.template, lambda: self.template.encode(pair), lambda: self.template.encode(row))

    def _sequence_logps(self, logps: Any, features: List[dict]) -> Any:
        """Per-feature summed sequence logps; the shared reduction lives in ``utils.scoring``."""
        from swift.dev.utils.scoring import sequence_logps
        return sequence_logps(logps, features)

    def _kto_kl_term(self, kl_features: List[dict], *, micro_batch_size: int) -> Optional[float]:
        """z_KL: the detached, clamped KL(pi||pi_ref) estimate over the mismatched KL batch.

        Mirrors TRL/legacy KTO: ``z_KL = mean(seq_logp_pi - seq_logp_ref).clamp(min=0)``, detached
        -- a reference POINT, never a gradient path. Both forwards are no-grad (``forward_only``);
        returns None when ``calculate_KL`` is off, which KTOLoss reads as z_KL=0.
        """
        if not self.calculate_kl or not kl_features:
            return None
        policy_out = self.model.forward_only(inputs=kl_features, compute_loss=False, micro_batch_size=micro_batch_size)
        policy_logps = policy_out.get('logps')
        ref_logps = self._ref_logps(kl_features, micro_batch_size=micro_batch_size)
        if policy_logps is None or ref_logps is None:
            return None
        policy_seq = self._sequence_logps(policy_logps, kl_features)
        ref_seq = self._sequence_logps(ref_logps, kl_features)
        return float((policy_seq - ref_seq).mean().clamp(min=0).detach())

    def _kto_step_kwargs(self, rows: List[dict], kwargs: Dict[str, Any], *, micro_batch_size: int) -> List[dict]:
        """Assemble one KTO update: fill ``kwargs`` with its loss inputs, return the completions.

        The KTOLoss needs three extras threaded through ``kwargs``: the per-example binary ``label``,
        the reference logps for the SAME completions (the log-ratio anchor), and the detached
        ``z_kl`` reference point. z_KL is omitted when ``calculate_KL`` is off (KTOLoss reads 0).
        """
        completion_features, kl_features, labels = self._encode_kto_batch(rows)
        ref_logps = self._ref_logps(completion_features, micro_batch_size=micro_batch_size)
        if ref_logps is not None:
            kwargs['ref_logps'] = ref_logps
        z_kl = self._kto_kl_term(kl_features, micro_batch_size=micro_batch_size)
        if z_kl is not None:
            kwargs['z_kl'] = z_kl
        kwargs['label'] = labels
        return completion_features

    @staticmethod
    def _same_device_mesh(reference, model) -> bool:
        ref_mesh, model_mesh = reference.device_mesh, model.device_mesh
        return (ref_mesh.world_size == model_mesh.world_size and ref_mesh.data_world_size == model_mesh.data_world_size
                and ref_mesh.tp_world_size == model_mesh.tp_world_size
                and ref_mesh.pp_world_size == model_mesh.pp_world_size
                and ref_mesh.cp_world_size == model_mesh.cp_world_size)

    def _ref_logps(self, features: List[dict], *, micro_batch_size: int, shard: bool = False) -> Optional[Any]:
        """Per-token reference logps for this batch, or None when the type is reference-free.

        The shared-weights LoRA view IS the policy with its adapter disabled (no second model); the
        full fine-tuning reference is the separate frozen model. Both are read with forward_only,
        which fills ``outputs['logps']`` for a logps-consuming loss.
        """
        if self.reference is None:
            return None
        if self.reference is self.model:
            outputs = self.model.forward_only(
                inputs=features,
                disable_lora=True,
                compute_loss=False,
                micro_batch_size=micro_batch_size,
            )
        else:
            use_shards = shard and self._same_device_mesh(self.reference, self.model)
            forward = self.reference.forward_only_logps if use_shards else self.reference.forward_only
            if self.offload_ref_model:
                # A no-op until the first offload below has moved something.
                self.reference.reload_to_gpu()
            try:
                outputs = forward(
                    inputs=features,
                    compute_loss=False,
                    micro_batch_size=micro_batch_size,
                )
            finally:
                if self.offload_ref_model:
                    self.reference.offload_to_cpu()
            if use_shards:
                return outputs.uncollected() if hasattr(outputs, 'uncollected') else outputs
        return outputs.get('logps')

    def __call__(self, unit: Any, *, micro_batch_size: int) -> Dict[str, Any]:
        """Encode raw preference rows into ``forward_backward``/``forward_only`` args.

        ``unit`` is a flat iterable of raw rows, encoded identically for training and val-loss
        evaluation. KTO is unpaired (:meth:`_kto_step_kwargs` assembles its layout / ``label`` /
        ``z_kl``); the paired types interleave chosen/rejected and add reference logps when needed.
        Their micro-batch size of B original records becomes 2B sequences, preserving pairs.
        """
        rows = list(unit)
        if rows and all(is_precollated_batch(item) for item in rows):
            kwargs: Dict[str, Any] = {}
            if not self._is_reward and self.reference is self.model:
                # Let the Megatron actor run the shared reference forward in the same dispatch.
                kwargs['compute_reference'] = True
            elif not self._is_reward:
                ref_inputs = [PrecollatedBatch(dict(item)) for item in rows]
                ref_logps = self._ref_logps(ref_inputs, micro_batch_size=None, shard=True)
                if ref_logps is not None:

                    def parts_for(items):
                        parts = []
                        offset = 0
                        for item in items:
                            count = item[PrecollatedBatch.sample_count_key]
                            parts.append(slice(offset, offset + count))
                            offset += count
                        return parts

                    same_mesh = self._same_device_mesh(self.reference, self.model)
                    if same_mesh and isinstance(ref_logps, list) and all(
                            hasattr(handle, 'split') for handle in ref_logps):
                        data_world_size = self.model.device_mesh.data_world_size
                        if len(rows) % data_world_size:
                            raise ValueError('The precollated micro-batch count must be divisible by model DP.')
                        if len(ref_logps) != data_world_size:
                            raise ValueError('The reference must return one lazy handle per model data rank.')
                        local_count = len(rows) // data_world_size
                        ref_logps = [
                            part
                            for rank, handle in enumerate(ref_logps)
                            for part in handle.split(parts_for(rows[rank * local_count:(rank + 1) * local_count]))
                        ]
                    elif same_mesh:
                        ref_logps = [ref_logps[part] for part in parts_for(rows)]
                    else:
                        parts = parts_for(rows)
                        ref_logps = (
                            ref_logps.split(parts)
                            if hasattr(ref_logps, 'uncollected') else [ref_logps[part] for part in parts])
                    kwargs['ref_logps'] = ref_logps
            kwargs['inputs'] = [PrecollatedBatch(dict(item)) for item in rows]
            if self._is_reward:
                kwargs['task'] = 'seq_cls'
            kwargs['gradient_accumulation_steps'] = 1
            kwargs['micro_batch_size'] = None
            return kwargs
        if self.rl_type != 'kto' and len(rows) % self.input_data_world_size:
            raise ValueError(f'Preference updates need a record count divisible by DP={self.input_data_world_size}; '
                             f'got {len(rows)} records. Each rank must receive whole chosen/rejected pairs.')
        # Convert records to sequences once; every forward uses this call's micro-batch size.
        micro_batch_size *= 1 if self.rl_type == 'kto' else 2
        kwargs: Dict[str, Any] = {}
        if self.rl_type == 'kto':
            kwargs['inputs'] = self._kto_step_kwargs(rows, kwargs, micro_batch_size=micro_batch_size)
        else:
            features = self._interleave(rows)
            if not self._is_reward:
                ref_logps = self._ref_logps(features, micro_batch_size=micro_batch_size)
                if ref_logps is not None:
                    kwargs['ref_logps'] = ref_logps
            kwargs['inputs'] = features
        if self._is_reward:
            kwargs['task'] = 'seq_cls'
        kwargs['gradient_accumulation_steps'] = 1
        kwargs['micro_batch_size'] = micro_batch_size
        return kwargs


def preference_log_line(record: dict, loss: float) -> str:
    """Console head signal for the preference loops: loss plus the DPO reward margin and accuracy.

    The margin (chosen-reward minus rejected-reward) and the accuracy (fraction of pairs where
    chosen wins) show preference learning converging, which the loss alone hides. Both come from the
    registered DPOMetric; they are absent for the unpaired kto and the seq_cls rm, so those fall
    back to loss + grad_norm.
    """
    parts = [f"step {record.get('step')}", f'loss={loss:.4f}']
    margins = record.get('rewards/margins')
    if margins is not None:
        parts.append(f'rewards/margins={margins:.4f}')
    accuracies = record.get('rewards/accuracies')
    if accuracies is not None:
        parts.append(f'rewards/accuracies={accuracies:.1f}%')
    gn = record.get('grad_norm')
    if gn is not None:
        parts.append(f'grad_norm={gn:.6g}')
    return '  '.join(parts)
