# Copyright (c) ModelScope Contributors. All rights reserved.

from __future__ import annotations

import torch
from twinkle import Platform
from twinkle.processor import InputProcessor as TwinkleInputProcessor
from typing import Any, Callable, Dict, List, Optional

from swift.dev.data_format import VISION_DUMMY_FLAG, InputFeature
from swift.dev.template.conventions import is_bookkeeping_key, model_payload_keys
from swift.dev.utils.naming import mixed_precision_for, resolve_megatron_attn_backend

# Private per-row slot carrying a row's model-specific payload past twinkle's text stages to collate_fn.
_MEDIA_SLOT = '_media'


def get_sequence_padding_to(tp_size: int,
                            sequence_parallel: bool,
                            cp_size: int,
                            attention_backend_name: Optional[str],
                            fp8_format=None,
                            fp4_format=None,
                            fp8_recipe: Optional[str] = None) -> Optional[int]:
    """Sequence-length alignment the kernels require, shared by the training data path and the
    weight converter's repartition collation. TE's fp8 GEMM asserts the token dimension is a
    multiple of 8; Megatron's fp8 alignment is 16 (delayed/tensorwise), 32 (mxfp8) or 128 (blockwise).
    """
    padding_to = None
    if tp_size > 1 and sequence_parallel:
        padding_to = tp_size
    if cp_size > 1:
        padding_to = (padding_to or 1) * cp_size
    origin_padding_to = padding_to
    if fp8_recipe == 'blockwise':
        padding_to = (padding_to or 1) * 128
    elif fp8_recipe == 'mxfp8':
        # MXFP8's block size is 32; under sequence parallel each per-rank shard (seq_len / TP) must
        # be divisible by 32, so pad the total length to TP * 32.
        padding_to = (padding_to or 1) * 32
    elif fp8_format is not None or fp4_format is not None:
        padding_to = (padding_to or 1) * 16
    if attention_backend_name == 'fused':
        padding_to = max(padding_to or 1, ((origin_padding_to) or 1) * 64)
    return padding_to


def processor_kwargs(template: Any) -> Dict[str, Any]:
    """The InputProcessor kwargs a model bound to ``template`` needs (``model.set_processor(..., **kw)``)."""
    kwargs: Dict[str, Any] = {}
    if template is None or not hasattr(template, 'task_type'):
        return kwargs
    kwargs['template'] = template
    kwargs['task_type'] = template.task_type
    kwargs['multimodal_graph_adapter'] = template.multimodal_graph_adapter
    pad_token_id = getattr(template.tokenizer, 'pad_token_id', None)
    if pad_token_id is not None:
        kwargs['pad_token_id'] = pad_token_id
    return kwargs


def processor_cp_size(distributed_config) -> int:
    """The policy's context-parallel width for token padding, read off the layout the mesh is built with."""
    return int(distributed_config.parallel_axes.get('cp_size', 1))


def fp8_seq_align_option(model_config, distributed_config) -> Optional[int]:
    """The processor's fp8/fp4 token-dimension alignment; None when fp8/fp4 is off or the backend
    is not megatron, so bf16 runs keep twinkle's padding untouched."""
    if not distributed_config.is_megatron:
        return None
    if model_config.fp8_format is None and model_config.fp4_format is None:
        return None
    attn_backend = resolve_megatron_attn_backend(
        model_config.attn_impl, mixed_precision=mixed_precision_for(model_config.torch_dtype))
    seq_align_to = get_sequence_padding_to(
        int(distributed_config.parallel_axes.get('tp_size', 1)),
        bool(distributed_config.parallel_axes.get('sequence_parallel')),
        processor_cp_size(distributed_config),
        attn_backend.name,
        fp8_format=model_config.fp8_format,
        fp4_format=model_config.fp4_format,
        fp8_recipe=model_config.fp8_recipe)
    return seq_align_to if seq_align_to and seq_align_to > 1 else None


def input_processor_kwargs(template, template_config, distributed_config, model_config) -> Dict[str, Any]:
    """Every ``set_processor(InputProcessor, ...)`` option of a model that trains on this process's rows.

    ``seq_align_to`` pads each micro-batch's token columns to the kernel alignment fp8/fp4 and
    sequence parallel require; every local recipe and auxiliary model goes through here so none of
    them misses it.
    """
    kwargs = processor_kwargs(template)
    cp_size = processor_cp_size(distributed_config)
    # Megatron CP rides the packed/cu_seqlens path: a dense mask would be split by twinkle (ids)
    # and again by mcore (full mask), so the two cuts disagree. See builder/remote.py.
    kwargs['padding_free'] = template_config.padding_free or (distributed_config.is_megatron and cp_size > 1)
    # The collator must pad on the same side as the Template (builders/template.py forwards
    # padding_side to it), or a training-time --padding_side left reaches the Template only.
    kwargs['padding_side'] = template_config.padding_side
    kwargs['cp_partition_mode'] = distributed_config.cp_partition_mode
    kwargs['seq_align_to'] = fp8_seq_align_option(model_config, distributed_config)
    return kwargs


class InputProcessor(TwinkleInputProcessor):
    """twinkle's text processor plus the template family's existing media hook.

    twinkle owns padding, padding-free concatenation, packing, CP and backend output layout. The
    template only prepares each row (notably mRoPE positions) and batches the model-specific payload
    through ``_data_collator_mm_data``. Label semantics are never touched here: whoever encodes, shifts.
    """

    # Zero-padded text fields absent from twinkle's CP field lists (not media payloads).
    _EXTRA_SEQUENCE_FIELDS = ('replay_mask', 'token_type_ids')
    _MODEL_CONTROL_FIELDS = (VISION_DUMMY_FLAG, )
    # Token columns twinkle's ``pad_cp`` right-pads to the sequence alignment: its CP field list
    # plus the dev extra zero-padded fields, so one pass pads both.
    _SEQ_ALIGN_FIELDS = TwinkleInputProcessor._SEQ_ALIGN_FIELDS + _EXTRA_SEQUENCE_FIELDS

    def __init__(
        self,
        *,
        template: Any = None,
        pad_token_id: Optional[int] = None,
        collate_fn: Optional[Callable] = None,
        cp_partition_mode: str = 'zigzag',
        task_type: Optional[str] = None,
        multimodal_graph_adapter: Any = None,
        uniform_multimodal_graph: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.template = template
        # Gemma's token types share completion_mask's zero-padding rule. Keep upstream defaults.
        self.padding_map = dict(self.padding_map)
        self.padding_map.setdefault('token_type_ids', self.padding_map['completion_mask'])
        if pad_token_id is not None:
            # Pad input_ids with the tokenizer's pad token (twinkle's default is 0).
            self.padding_map['input_ids'] = pad_token_id
        self._external_collate_fn = collate_fn
        self._cp_partition_mode = cp_partition_mode
        # Group-shaped embedding/reranker rows must be flattened before text or media collation.
        self._task_type = task_type if task_type is not None else (template.task_type if template is not None else None)
        self._multimodal_graph_adapter = multimodal_graph_adapter
        self._uniform_multimodal_graph = uniform_multimodal_graph
        if (uniform_multimodal_graph and template is not None and template.is_multimodal
                and multimodal_graph_adapter is None):
            raise NotImplementedError(
                f'{type(template).__name__} has no model-layer multimodal graph adapter for this distributed strategy.')
        # Run after to_transformers_dict and before padding-free metadata (cu_seqlens / max_length)
        # is derived, so injected dummy tokens are part of every length-dependent field.
        anchor = self.process_pipeline.index(self.to_transformers_dict)
        self.process_pipeline.insert(anchor + 1, self._inject_uniform_multimodal_graph)
        self._reranker_rng = None

    def prepare_inputs(self, inputs, **kwargs):
        """Normalise rows: flatten packed groups, drop bookkeeping, split media off, derive positions.

        Packed batches arrive as ``list[list[dict]]`` and are flattened HERE, not in the dataloader:
        ray's slice_dp splits the batch element-wise across DP ranks, so flattening earlier would
        scatter one packed group over several ranks. Per-row position_ids restart at 0; under
        padding_free the resets become cu_seqlens for BOTH backends. ``None`` values are dropped.
        """
        if isinstance(inputs, dict):
            inputs = [inputs]
        # Packed groups and split encodings can coexist with unsplit dict rows in the same batch.
        inputs = [row for item in inputs for row in (item if isinstance(item, list) else [item])]
        # Embedding / reranker groups then expand into the same single-sequence row layout.
        inputs = self._flatten_group_rows(inputs)
        rows = []
        for feat in inputs:
            metadata = set(feat.get('_trajectory_columns', ()))
            row = {k: v for k, v in feat.items() if v is not None and k not in metadata and not is_bookkeeping_key(k)}
            if self.template is None:
                if row.get('position_ids') is None and row.get('input_ids') is not None:
                    row['position_ids'] = list(range(len(row['input_ids'])))
                media = {}
            else:
                self.template.prepare_row(row)
                media = self.template.pop_media(row)
            row = super().prepare_inputs([row], **kwargs)[0]
            if media:
                row[_MEDIA_SLOT] = media
            rows.append(row)
        self._fill_optional_sequence_fields(rows)
        return rows

    # Embedding/reranker encode yields ONE group-shaped row per example; expand to flat per-sequence
    # rows here. InfoNCE takes a per-ROW anchor mask (1.0 at each group's anchor), not offset labels.
    _EMBEDDING_TASK_TYPES = frozenset({'embedding'})
    _RERANKER_TASK_TYPES = frozenset({'reranker', 'generative_reranker'})

    def _flatten_group_rows(self, inputs: List[InputFeature]) -> List[InputFeature]:
        """Expand embedding / reranker group rows into flat per-sequence rows; pass others through."""
        if self._task_type in self._EMBEDDING_TASK_TYPES:
            return self._flatten_embedding_rows(inputs)
        if self._task_type in self._RERANKER_TASK_TYPES:
            return self._flatten_reranker_rows(inputs)
        return inputs

    def _flatten_embedding_rows(self, rows: List[InputFeature]) -> List[InputFeature]:
        """Flatten the ``anchor_* / positive_* / negative_*`` embedding encode into per-sequence rows.

        Negatives arrive as LIST-valued ``negative_<field>`` (one entry per negative). Flat order is
        anchor, positive, then each negative -- the group layout InfonceLoss expects (element 0 is
        the query). Each flat row gets a scalar mask label: 1.0 on the anchor, 0.0 elsewhere.
        """
        flat: List[InputFeature] = []
        for row in rows:
            metadata = set(row.get('_trajectory_columns', ()))
            row = {key: value for key, value in row.items() if key not in metadata}
            # negative_<field> holds a list over negatives; split into negative{i}_<field> scalars so
            # every candidate is addressable by a single prefix.
            num_negatives = 0
            for key in [k for k in row if k.startswith('negative_')]:
                values = row.pop(key)
                suffix = key[len('negative_'):]
                num_negatives = len(values)
                for i, value in enumerate(values):
                    row[f'negative{i}_{suffix}'] = value
            prefixes = ['anchor_', 'positive_'] + [f'negative{i}_' for i in range(num_negatives)]
            group = []
            for prefix in prefixes:
                stripped = {k[len(prefix):]: v for k, v in row.items() if k.startswith(prefix)}
                if stripped:
                    group.append(stripped)
            for i, seq in enumerate(group):
                seq['labels'] = 1.0 if i == 0 else 0.0
                flat.append(seq)
        return flat

    def _flatten_reranker_rows(self, rows: List[InputFeature]) -> List[InputFeature]:
        """Flatten the list-valued reranker encode into per-candidate rows.

        Every field is a LIST over candidates (positives first, then negatives) with
        ``labels = [1]*P + [0]*N``. Each query keeps at most MAX_POSITIVE_SAMPLES positives and, per
        positive, MAX_NEGATIVE_SAMPLES negatives, drawn from a persistent ``RandomState(42)``.
        Each selected candidate becomes a flat row with its scalar relevance label.
        """
        import numpy as np
        import os

        if self._reranker_rng is None:
            self._reranker_rng = np.random.RandomState(42)
        max_positive = int(os.environ.get('MAX_POSITIVE_SAMPLES', 1))
        max_negative = int(os.environ.get('MAX_NEGATIVE_SAMPLES', 7))
        flat: List[InputFeature] = []
        for row in rows:
            # The marker is a list of column names and must drop out with them: left in, it is indexed
            # by candidate index below and overruns on queries with more candidates than marker entries.
            metadata = set(row.get('_trajectory_columns', ())) | {'_trajectory_columns'}
            row = {key: value for key, value in row.items() if key not in metadata}
            labels = list(row.pop('labels', []))
            positive_num = int(sum(labels))
            negative_num = len(labels) - positive_num
            keep_positive = min(positive_num, max_positive)
            keep_negative = min(negative_num, max_negative)
            list_keys = [k for k, v in row.items() if isinstance(v, list)]

            def candidate(index, label, row=row, list_keys=list_keys):
                seq = {k: row[k][index] for k in list_keys if row[k][index] is not None}
                seq['labels'] = label
                return seq

            for i in self._reranker_rng.choice(positive_num, keep_positive, replace=False):
                flat.append(candidate(i, 1))
                for j in self._reranker_rng.choice(negative_num, keep_negative, replace=False):
                    flat.append(candidate(j + positive_num, 0))
        return flat

    def collate_fn(self,
                   inputs: List[InputFeature],
                   micro_batch_size: Optional[int] = None,
                   variable_seq_lengths=False,
                   to_device: bool = True,
                   **kwargs) -> List[InputFeature]:
        """twinkle's text collate plus each micro-batch's payload batched by the template family."""
        if self._external_collate_fn is not None:
            result = self._external_collate_fn(inputs)
            return [result] if isinstance(result, dict) else result
        media = [row.pop(_MEDIA_SLOT, None) or {} for row in inputs]
        groups = self._collate_micro_batch_groups(inputs, micro_batch_size, kwargs)
        outputs = super().collate_fn(
            inputs, micro_batch_size=micro_batch_size, variable_seq_lengths=variable_seq_lengths, **kwargs)
        if len(groups) != len(outputs):
            raise RuntimeError(f'collate produced {len(outputs)} micro-batches for {len(groups)} media groups; the '
                               "grouping below no longer mirrors twinkle's collate_fn.")
        if self.template is None:
            return outputs
        device = Platform.get_local_device() if to_device else None
        # Media may be a list of per-item tensors (e.g. nemotron_h_omni pixel_values);
        # nested tensors must move too, or the tower gets CPU inputs against CUDA weights.
        from twinkle.utils.torch_utils import to_device as _move_to_device

        for output, indices in zip(outputs, groups):
            batched = self.template.collate_media([media[i] for i in indices])
            for key, value in batched.items():
                output[key] = _move_to_device(value, device) if to_device else value
            finalize_batch = getattr(self.template, 'finalize_batch', None)
            if finalize_batch is not None:
                finalized = finalize_batch(output)
                if finalized is not output:
                    output.clear()
                    output.update(finalized)
            if self._uniform_multimodal_graph and self._multimodal_graph_adapter is not None:
                self._inject_uniform_multimodal_graph(output)
        return outputs

    def _inject_uniform_multimodal_graph(self, outputs, **kwargs):
        """Keep every FSDP rank's vision tower alive, including in the precollated actor tail."""
        if not self._uniform_multimodal_graph or self._multimodal_graph_adapter is None:
            return outputs
        if self.device_mesh is not None and getattr(self.device_mesh, 'cp_world_size', 1) > 1:
            raise NotImplementedError('Multimodal graph protection must run before CP partitioning.')
        items = outputs if isinstance(outputs, list) else [outputs]
        for output in items:
            self._multimodal_graph_adapter.inject_missing_paths(output)
        return outputs

    def _micro_batch_groups(self, n: int, micro_batch_size: Optional[int]) -> List[List[int]]:
        """Row indices of each collated output, mirroring twinkle's ``collate_fn`` branches."""
        if n == 1 and self.framework != 'megatron':
            return [[0]]
        if micro_batch_size is None:
            return [list(range(n))]
        return [list(range(i, min(i + micro_batch_size, n))) for i in range(0, n, micro_batch_size)]

    def _collate_micro_batch_groups(self, inputs: List[InputFeature], micro_batch_size: Optional[int],
                                    kwargs: Dict[str, Any]) -> List[List[int]]:
        """Row-index groups mirroring twinkle's collate split, with the embedding group-intact override.

        Contrastive groups must stay inside one micro-batch: for embedding ``micro_batch_size``
        counts GROUPS, and splitting mid-group breaks InfoNCE's ``nonzero(labels)`` parse. An
        externally supplied ``micro_batch_plan`` is used verbatim so the media grouping below
        matches the collated outputs.
        """
        plan = kwargs.get('micro_batch_plan')
        if plan is not None:
            return plan
        if self._task_type in self._EMBEDDING_TASK_TYPES and micro_batch_size is not None:
            groups = self._embedding_micro_batch_plan(inputs, micro_batch_size)
            kwargs['micro_batch_plan'] = groups
            return groups
        return self._micro_batch_groups(len(inputs), micro_batch_size)

    def _embedding_micro_batch_plan(self, inputs: List[InputFeature], micro_batch_size: int) -> List[List[int]]:
        """Group-intact micro-batch plan: ``micro_batch_size`` counts anchor-led contrastive groups.

        Each flat row carries the scalar anchor mask (1.0 on the anchor, 0.0 on positive/negatives);
        an anchor starts a group that runs until the next anchor. Whole groups are packed into
        micro-batches so InfoNCE never sees a torn group.
        """
        starts = [i for i, row in enumerate(inputs) if self._is_anchor_label(row.get('labels'))]
        if not starts:
            return self._micro_batch_groups(len(inputs), micro_batch_size)
        if starts[0] != 0:
            starts = [0] + starts
        bounds = starts + [len(inputs)]
        groups = [list(range(bounds[k], bounds[k + 1])) for k in range(len(starts))]
        return [sum(groups[i:i + micro_batch_size], []) for i in range(0, len(groups), micro_batch_size)]

    @staticmethod
    def _is_anchor_label(label: Any) -> bool:
        if label is None:
            return False
        if torch.is_tensor(label):
            label = label.view(-1)
            return label.numel() > 0 and float(label[0]) == 1.0
        if isinstance(label, (list, tuple)):
            return len(label) > 0 and float(label[0]) == 1.0
        return float(label) == 1.0

    def to_transformers_dict(self, inputs: List[InputFeature], **kwargs) -> List[InputFeature]:
        """twinkle's text whitelist plus extra sequence fields and the family's media payload."""
        payloads = ([{
            key: inp[key]
            for key in model_payload_keys(inp)
        } for inp in inputs] if self.template is not None else [{} for _ in inputs])
        # Family payloads may be ragged nested tensors (MiniCPM); twinkle's text conversion
        # must not coerce them into numpy arrays before we restore the family's batched result.
        text_inputs = [{
            key: value
            for key, value in source.items() if key not in payload
        } for source, payload in zip(inputs, payloads)]
        results = super().to_transformers_dict(text_inputs, **kwargs)
        for source, result, payload in zip(inputs, results, payloads):
            for key in self._MODEL_CONTROL_FIELDS:
                if key in source:
                    result[key] = source[key]
            for key in self._EXTRA_SEQUENCE_FIELDS:
                if key in source:
                    result.setdefault(key, source[key])
            result.update(payload)
        return results

    def _process_extra_sequence_fields(self, inputs, process, **kwargs):
        """Reuse completion-mask CP splitting for identically aligned zero-padded fields."""
        slots = [(i, key) for i, row in enumerate(inputs) for key in self._EXTRA_SEQUENCE_FIELDS
                 if row.get(key) is not None]
        masks = [{
            'completion_mask': inputs[i].pop(key),
            'position_ids': inputs[i].get('position_ids'),
            'packed_seq_params': inputs[i].get('packed_seq_params'),
        } for i, key in slots]
        # Capture original positions/cu_seqlens before the full transform replaces them. Pop the
        # extra fields so each is transformed exactly once, even if upstream later handles it too.
        transformed = process(masks, **kwargs) if masks else []
        results = process(inputs, **kwargs)
        for (index, key), mask in zip(slots, transformed):
            results[index][key] = mask['completion_mask']
        return results

    def split_cp(self, inputs, **kwargs):
        return self._process_extra_sequence_fields(inputs, super().split_cp, **kwargs)

    def postprocess_tensor_gather(self, tensor: torch.Tensor, dim: int = 1) -> torch.Tensor:
        if self.device_mesh is None:
            return tensor
        sp_size = getattr(self.device_mesh, 'sp_world_size', 1)
        if sp_size > 1 and self.framework == 'transformers':
            raise NotImplementedError(f'transformers-backend sequence parallelism (sp_world_size={sp_size}) is not '
                                      'implemented in this phase: the output all-gather here has never been validated '
                                      'against a single-device reference, and a wrong gather would corrupt logits '
                                      'silently. It will be enabled together with the SP dataloader path.')
        return tensor

    def _pool_last_valid_token(self, features, inputs, reduce_fn=None):
        """twinkle's last-valid-token pooling with the endpoint moved back by the pooling offset.

        twinkle's :meth:`_pool_last_valid_token` has no offset, so the gather is reproduced here
        with ``end_idx - offset``. Frame selection, packing detection, the SP layout gather and the
        reduce callback stay identical to twinkle's implementation; a zero offset delegates to it.
        """
        # The template states the trailing end-token run in `num_eos_tokens`; read it here so the
        # value is never frozen before the template has read `sparse_info.json`.
        offset = int(getattr(self.template, 'num_eos_tokens', 0) or 0)
        if offset <= 0:
            return super()._pool_last_valid_token(features, inputs, reduce_fn=reduce_fn)

        layout = inputs.get('_sequence_layout')
        if layout is not None:
            ref_pos = layout['position_ids']
        elif inputs.get('position_ids') is not None:
            ref_pos = inputs['position_ids']
        else:
            # Standard padded batch: HF omits position_ids, so rebuild the reference twinkle's
            # pooling keys off (valid token -> its index, padding -> -1).
            T = features.shape[1]
            arange = torch.arange(T, device=features.device)
            attention_mask = inputs.get('attention_mask')
            if attention_mask is None:
                ref_pos = arange.expand(features.shape[0], T)
            else:
                if attention_mask.dim() >= 3:
                    attention_mask = attention_mask.reshape(attention_mask.shape[0], -1)[:, :T]
                ref_pos = torch.where(attention_mask.bool(), arange, arange.new_tensor(-1))
        if ref_pos.dim() == 3:
            ref_pos = ref_pos[0]
        attention_mask = inputs.get('attention_mask')
        if torch.is_tensor(attention_mask) and attention_mask.shape == ref_pos.shape:
            ref_pos = ref_pos.masked_fill(~attention_mask.bool(), -1)
        # Accept both flash-attn (cu_seq_lens_q) and Megatron (cu_seqlens_q) conventions.
        cu_seq_lens_q = inputs.get('cu_seq_lens_q', inputs.get('cu_seqlens_q'))

        is_packed = features.shape[0] == 1 and (cu_seq_lens_q is not None or int((ref_pos.reshape(-1) == 0).sum()) > 1)

        device, dtype = features.device, features.dtype
        T_real = ref_pos.shape[-1]

        if is_packed:
            if torch.is_tensor(cu_seq_lens_q) and cu_seq_lens_q.numel() >= 2:
                end_idx = (cu_seq_lens_q[1:].long() - 1).to(device)
                seg_start = cu_seq_lens_q[:-1].long().to(device)
            else:
                end_idx = self._packed_last_indices(ref_pos, T_real).to(device)
                seg_start = (ref_pos.reshape(-1) == 0).nonzero(as_tuple=False).squeeze(-1).to(device)
            # A segment shorter than the offset must still read its own first token, never the
            # tail of the segment packed in front of it.
            end_idx = torch.maximum(end_idx - offset, seg_start)
            n_seqs = end_idx.shape[0]
            batch_idx = torch.zeros_like(end_idx)
            target_idx = torch.arange(n_seqs, device=device)
            B_mask, n_targets = 1, n_seqs
        else:
            n_seqs = ref_pos.shape[0]
            # clamp_min(0) prevents negative indexing when a row is fully padded (sum == 0).
            indices = torch.arange(T_real, device=ref_pos.device).expand_as(ref_pos)
            end_idx = indices.masked_fill(ref_pos < 0, -1).amax(-1).clamp_min(0)
            end_idx = (end_idx - offset).clamp_min(0)
            batch_idx = torch.arange(n_seqs, device=device)
            target_idx = torch.zeros(n_seqs, dtype=torch.long, device=device)
            B_mask, n_targets = n_seqs, 1

        mask = torch.zeros(B_mask, T_real, n_targets, dtype=dtype, device=device)
        mask[batch_idx, end_idx, target_idx] = 1.0

        if layout is not None:
            indices = layout['indices']
            mask = mask.gather(1, indices.clamp_min(0).unsqueeze(-1).expand(-1, -1, n_targets))
            mask = mask * (indices >= 0).unsqueeze(-1)

        assert mask.shape[1] == features.shape[1], (
            f'mask seq-dim {mask.shape[1]} != features seq-dim {features.shape[1]}; '
            'sequence layout does not match local features.')

        pooled = torch.einsum('bth,btn->bnh', features, mask)
        pooled = pooled.squeeze(0) if is_packed else pooled.squeeze(1)

        if reduce_fn is not None:
            pooled = reduce_fn(pooled, torch.distributed.ReduceOp.SUM)

        return pooled, is_packed
