# Copyright (c) ModelScope Contributors. All rights reserved.
"""Shared Template/Head/Loss/Trainer data contract: a batch flattens all questions into ``total_q``
rows; ``ScoringOutput`` carries padded per-option ``logits``/``option_mask`` ``[total_q, max_opt]``,
``kinds`` and per-record ``counts``; meta carries the per-question locating/calibration fields and
labels carry the padded ``target_probs`` ``[total_q, max_opt]`` (pad columns are 0).

``meta`` fields, written by ``Template._post_encode`` and read by ``ScoringHead.forward``:
    n_options:       List[int]                 per-question option count (len == total_q)
    question_spans:  List[Tuple[int, int]]     per-question token span (Clef/OmniJev pool)
    option_spans:    List[List[Tuple[int,int]]] per-question per-option token span
    verbalizer_ids:  List[List[int]]           per-option lm_head column to read (JEV)
    decide_idx:      List[int]                 per-question <decide> token position (Kev)
    opt_idx:         List[List[int]]           per-question </opt> token positions (Kev)
    bias / temperatures: calibration buffers (JEV/OmniJev), kept on the head
"""

import json
import math
import os
import shutil
import string
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from transformers.modeling_outputs import ModelOutput
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

QUESTION_TYPES = {'noul': 0, 'choice': 1, 'score': 2}
KIND_NAMES = ('noul', 'choice', 'score')

#: The subdirectory under a MERGED / exported model dir that carries the head artifacts, so
#: the merged root stays a pure base checkpoint while loaders still find the head.
HEAD_EXPORT_SUBDIR = 'scoring_head'

#: Fixed size of the D3 answer-code vocabulary; the release readout is [D3_NUM_CODES, hidden].
D3_NUM_CODES = 255


@dataclass(frozen=True)
class RecordLayout:
    """Stateless view over packed, left-padded, or right-padded decision batch coordinates."""

    is_packed: bool
    batch_size: int
    total_len: int
    seq_lens: Tuple[int, ...]
    offsets: Tuple[int, ...]
    left_padding: bool
    device: torch.device

    @property
    def num_records(self) -> int:
        return len(self.seq_lens)

    @classmethod
    def from_meta(
        cls,
        meta: Dict[str, Any],
        batch_size: int,
        seq_len: int,
        device: torch.device,
    ) -> 'RecordLayout':
        batch_size = int(batch_size)
        seq_len = int(seq_len)
        if batch_size <= 0 or seq_len <= 0:
            raise ValueError(f'RecordLayout requires positive batch_size and seq_len, got ({batch_size}, {seq_len}).')
        packed = meta.get('packed_lengths')
        if packed is not None:
            if batch_size != 1:
                raise ValueError(f'Packed decision layout requires batch_size=1, got {batch_size}.')
            if meta.get('left_padding') is True:
                raise ValueError('Packed decision layout is incompatible with left_padding=True.')
            lengths = tuple(int(length) for length in packed)
            if not lengths or any(length <= 0 for length in lengths):
                raise ValueError(f'packed_lengths must be non-empty positive integers, got {list(lengths)!r}.')
            if sum(lengths) > seq_len:
                raise ValueError(f'sum(packed_lengths)={sum(lengths)} exceeds tensor seq_len={seq_len}.')
            offsets: List[int] = []
            cursor = 0
            for length in lengths:
                offsets.append(cursor)
                cursor += length
            return cls(
                is_packed=True,
                batch_size=1,
                total_len=seq_len,
                seq_lens=lengths,
                offsets=tuple(offsets),
                left_padding=False,
                device=device,
            )

        left_padding = bool(meta.get('left_padding', False))
        raw_seq_lens = meta.get('seq_lens')
        if raw_seq_lens is None:
            lengths = (seq_len, ) * batch_size
        else:
            lengths = tuple(int(s) for s in raw_seq_lens)
            if len(lengths) != batch_size:
                raise ValueError(f'seq_lens length ({len(lengths)}) does not match batch_size ({batch_size}).')
            if any(length <= 0 or length > seq_len for length in lengths):
                raise ValueError(f'seq_lens values must satisfy 0 < s <= {seq_len}, got {list(lengths)!r}.')
        offsets_t = tuple((seq_len - length) if left_padding else 0 for length in lengths)
        return cls(
            is_packed=False,
            batch_size=batch_size,
            total_len=seq_len,
            seq_lens=lengths,
            offsets=offsets_t,
            left_padding=left_padding,
            device=device,
        )

    def _validate_record(self, rec: int) -> int:
        ri = int(rec)
        if not 0 <= ri < self.num_records:
            raise ValueError(f'record_index {ri} out of range for {self.num_records} records.')
        return ri

    def last_positions(self, record_index: Sequence[int]) -> Tuple[torch.Tensor, torch.Tensor]:
        rows: List[int] = []
        cols: List[int] = []
        for rec in record_index:
            ri = self._validate_record(rec)
            rows.append(0 if self.is_packed else ri)
            cols.append(self.offsets[ri] + self.seq_lens[ri] - 1)
        return (
            torch.as_tensor(rows, dtype=torch.long, device=self.device),
            torch.as_tensor(cols, dtype=torch.long, device=self.device),
        )

    def relative_positions(
        self,
        record_index: Sequence[int],
        rel_positions: Sequence[int],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if len(record_index) != len(rel_positions):
            raise ValueError(
                f'record_index ({len(record_index)}) and rel_positions ({len(rel_positions)}) length mismatch.')
        rows: List[int] = []
        cols: List[int] = []
        for rec, pos in zip(record_index, rel_positions):
            ri = self._validate_record(rec)
            rel = int(pos)
            if not 0 <= rel < self.seq_lens[ri]:
                raise ValueError(f'relative position {rel} out of range for record {ri} (seq_len={self.seq_lens[ri]}).')
            rows.append(0 if self.is_packed else ri)
            cols.append(self.offsets[ri] + rel)
        return (
            torch.as_tensor(rows, dtype=torch.long, device=self.device),
            torch.as_tensor(cols, dtype=torch.long, device=self.device),
        )

    def flat_relative_indices(
        self,
        record_index: Sequence[int],
        rel_positions: Sequence[int],
    ) -> torch.Tensor:
        rows, cols = self.relative_positions(record_index, rel_positions)
        return rows * self.total_len + cols

    def iter_record_slices(self, tensor: torch.Tensor) -> Iterator[Tuple[int, torch.Tensor]]:
        if tensor.ndim < 2 or int(tensor.shape[0]) != self.batch_size or int(tensor.shape[1]) != self.total_len:
            raise ValueError(f'tensor leading shape {tuple(tensor.shape[:2])} does not match layout '
                             f'({self.batch_size}, {self.total_len}).')
        for rec in range(self.num_records):
            row = 0 if self.is_packed else rec
            start = self.offsets[rec]
            yield rec, tensor[row, start:start + self.seq_lens[rec]]


@dataclass
class ScoringOutput(ModelOutput):
    logits: Optional[torch.FloatTensor] = None
    option_mask: Optional[torch.BoolTensor] = None
    kinds: Optional[torch.LongTensor] = None
    counts: Optional[torch.LongTensor] = None


def pad_option_logits(per_question: List[torch.Tensor],
                      width: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    total_q = len(per_question)
    if width is None:
        width = max((int(t.shape[0]) for t in per_question), default=0)
    if total_q == 0 or width == 0:
        empty = torch.zeros((total_q, width))
        return empty, torch.zeros((total_q, width), dtype=torch.bool)
    device = per_question[0].device
    dtype = per_question[0].dtype
    logits = torch.full((total_q, width), float('-inf'), device=device, dtype=dtype)
    mask = torch.zeros((total_q, width), device=device, dtype=torch.bool)
    for i, t in enumerate(per_question):
        n = min(int(t.shape[0]), width)
        if n == 0:
            raise ValueError(f'question {i} carries zero options; the decision contract requires '
                             '>= 1 real option per question (an all-masked row would silently '
                             'zero out in masked_softmax and train/eval on nothing).')
        logits[i, :n] = t[:n].to(dtype)
        mask[i, :n] = True
    return logits, mask


def masked_softmax(logits: torch.Tensor, option_mask: torch.Tensor, dim: int = -1) -> torch.Tensor:
    logits = logits.float().masked_fill(~option_mask, float('-inf'))
    probs = torch.softmax(logits, dim=dim)
    return torch.nan_to_num(probs, nan=0.0)


def masked_argmax(logits: torch.Tensor, option_mask: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Argmax restricted to real option slots (pad slots never win)."""
    return logits.float().masked_fill(~option_mask, float('-inf')).argmax(dim=dim)


def get_scoring_head(model: nn.Module) -> Optional[nn.Module]:
    # The head is registered under dual names task_head / scoring_head but named_modules dedups by
    # identity (first name wins); match either alias or callbacks silently find no head.
    for name, module in model.named_modules():
        if name == 'scoring_head' or name.endswith('.scoring_head') or name == 'task_head' or name.endswith(
                '.task_head'):
            return module
    return None


def maybe_load_trained_scoring_head(model: nn.Module, adapter_dir: Optional[str]) -> bool:
    """After an adapter/checkpoint is applied, overlay a TRAINED head if that dir carries one"""
    if not adapter_dir:
        return False
    head = get_scoring_head(model)
    if head is None:
        return False
    loaded = head.load_pretrained(adapter_dir)
    if loaded:
        from swift.dev.utils import get_logger

        get_logger().info(f'decision: loaded trained scoring_head from {adapter_dir}.')
    return loaded


def _rebuild_head_via_loader(head_cls, model, base_model_dir: str, adapters, config) -> Optional[nn.Module]:
    """Rebuild a head the way the training/infer loader does when no artifact survives.

    A remote-trained checkpoint carries only the slot export (``task_head.safetensors``), so
    ``from_pretrained`` cannot rebuild it; replay the family's tokenizer-based build here and
    overlay the trained slot state afterwards. Returns None when the family cannot rebuild.
    """
    info = getattr(model, 'model_info', None) or getattr(model, 'model_meta', None)
    model_type = getattr(info, 'model_type', None)
    if model_type is None:
        return None
    from swift.dev.model.loader import get_model_loader

    try:
        loader_cls = get_model_loader(model_type)
    except ValueError:
        return None
    if getattr(loader_cls, 'head_cls', None) is not head_cls:
        return None
    from transformers import AutoTokenizer

    # The adapter dirs ship the tokenizer they trained with; the base dir is the fallback.
    for source in (*adapters, base_model_dir):
        try:
            tokenizer = AutoTokenizer.from_pretrained(source)
        except (OSError, ValueError):
            continue
        try:
            return loader_cls.build_task_head(source, config, tokenizer)
        except (FileNotFoundError, NotImplementedError):
            # No artifact here, or a family whose head cannot be built worker-side.
            continue
    return None


def export_merged_scoring_head(model, base_model_dir: str, adapters, output_dir: str) -> bool:
    """Export the scoring head a decision-model MERGE must carry into the merged dir"""
    head = get_scoring_head(model)
    head_cls = type(head) if head is not None else None
    if head_cls is None:
        info = getattr(model, 'model_info', None) or getattr(model, 'model_meta', None)
        if info is None or getattr(info, 'task_type', None) != 'decision':
            return False
        from swift.dev.model.loader import get_model_loader

        head_cls = get_model_loader(info.model_type).head_cls
    config = getattr(model, 'config', None)
    built = None
    for source in (base_model_dir, *adapters):
        try:
            built = head_cls.from_pretrained(source, model=model, config=config)
        except FileNotFoundError:
            continue
        break
    if built is None:
        built = _rebuild_head_via_loader(head_cls, model, base_model_dir, adapters, config)
    if built is None:
        raise FileNotFoundError(
            f'cannot rebuild the {head_cls.__name__} for the merged export: no factory artifacts under '
            f'{base_model_dir!r} and no saved head meta under any of {list(adapters)!r}.')
    for adapter in adapters:
        built.load_pretrained(adapter)
    built.save_export(output_dir, source_model_dir=base_model_dir)
    return True


def clef_option_ids(kind: str, criteria: Any) -> List[str]:
    if kind == 'noul':
        return ['true', 'false']
    if kind == 'choice':
        return [str(key) for key, _ in sorted((str(k), v) for k, v in (criteria or {}).items())]
    return [str(index) for index in range(len(criteria or []))]


def omnijev_column_keys(kind: str, keys: Sequence[Any]) -> List[str]:
    if kind == 'noul':
        return ['yes', 'no']
    if kind == 'choice':
        return [str(k) for k in keys] + ['abstain']
    return [str(k) for k in keys]


def thx02_option_ids(kind: str, criteria: Any) -> List[str]:
    """THX-02 answer keys in prompt order: `choice` keeps the criteria order, `noul` is false/true,
    `score` is the level index."""
    if kind == 'noul':
        return ['false', 'true']
    if kind == 'choice':
        return [str(key) for key in (criteria or {})]
    return [str(index) for index in range(len(criteria or []))]


class ScoringHead(nn.Module):
    """Abstract base"""

    # Set by subclasses that need the base model's output embeddings
    needs_output_embeddings: bool = False
    # Set by subclasses that read lm_head logits (JEV verbalizer columns). When False the loader
    # skips passing lm_logits
    needs_lm_logits: bool = False
    keep_fp32: bool = False
    # Set by subclasses over an encoder-style backbone: the forward already returns
    # `last_hidden_state` and no lm logits, so the loader's wrapper reads it directly.
    encoder_backbone: bool = False
    # Set by subclasses whose reference implementation reads the backbone's FINAL-NORM hidden
    # states (e.g. clef's joint schema head). The wrapper then normalizes `hidden_states[-1]`
    # (pre-norm, the only form a CausalLM forward exposes) before feeding the head.
    final_norm_hidden: bool = False
    head_type: Optional[str] = None
    # (filename, environment override, optional subdirectory). Any factory artifact takes
    # precedence over saved metadata, including incomplete factories, which must still fail.
    factory_artifacts: Tuple[Tuple[str, str, Optional[str]], ...] = ()

    def set_output_embeddings(self, output_embeddings: nn.Module) -> None:
        object.__setattr__(self, '_output_embeddings', output_embeddings)

    def has_kind_temperatures(self) -> bool:
        return hasattr(self, 'temperatures') or hasattr(self, 'temps')

    def get_temperature(self, kind: int) -> float:
        buf = getattr(self, 'temperatures', None)
        if buf is None:
            buf = getattr(self, 'temps', None)
        return float(buf[int(kind)])

    def set_temperature(self, kind: int, value: float) -> None:
        buf = getattr(self, 'temperatures', None)
        if buf is None:
            buf = getattr(self, 'temps', None)
        buf[int(kind)] = float(value)

    @staticmethod
    def _locate(model_dir: str, filename: str, env_var: str, subdir: Optional[str] = None) -> Optional[str]:
        """Locate a head artifact file"""
        env = os.environ.get(env_var)
        if env and os.path.exists(env):
            return env
        candidates = [os.path.join(model_dir, filename)]
        if subdir:
            candidates.append(os.path.join(model_dir, subdir, filename))
        # merged / exported layout: the family artifacts ride under HEAD_EXPORT_SUBDIR
        candidates.append(os.path.join(model_dir, HEAD_EXPORT_SUBDIR, filename))
        for candidate in candidates:
            if os.path.exists(candidate):
                return candidate
        return None

    def forward(self, hidden_states: torch.Tensor, lm_logits: Optional[torch.Tensor], meta: Dict[str,
                                                                                                 Any]) -> ScoringOutput:
        """Compute per-option logits.

        Args:
            hidden_states: `[batch, seq_len, hidden]` last-hidden-state of the base model.
            lm_logits: `[batch, seq_len, vocab]` lm_head logits (JEV verbalizer columns);
                may be None for heads that only use hidden_states.
            meta: the per-question locating/calibration dict described in the module contract
                (n_options / spans / verbalizer_ids / kinds ...), already moved to device.

        Returns:
            ScoringOutput with padded `logits` `[total_q, max_opt]` + `option_mask`.
        """
        raise NotImplementedError

    def extra_state_for_save(self) -> Dict[str, Any]:
        """JSON-serializable constructor arguments: ``type(self)(**meta)`` rebuilds the head.

        Include architecture and non-parameter state; trained parameters are restored separately.
        """
        return {}

    @classmethod
    def from_pretrained(cls, model_dir: str, model=None, config=None, **kwargs) -> 'ScoringHead':
        """Prefer factory artifacts, otherwise rebuild from checkpoint constructor metadata."""
        if not any(cls._locate(model_dir, *artifact) for artifact in cls.factory_artifacts):
            meta = cls._read_saved_meta(model_dir)
            if meta is not None:
                head = cls._from_saved_meta(meta, model_dir=model_dir, model=model, config=config, **kwargs)
                head._needs_checkpoint_weights = any(not name.startswith('_output_embeddings.')
                                                     for name, _ in head.named_parameters())
                return head
        return cls._from_factory(model_dir, model=model, config=config, **kwargs)

    @classmethod
    def _from_factory(cls, model_dir: str, model=None, config=None, **kwargs) -> 'ScoringHead':
        raise NotImplementedError

    @classmethod
    def _read_saved_meta(cls, model_dir: str) -> Optional[Dict[str, Any]]:
        meta_file = os.path.join(model_dir, cls.HEAD_META_NAME)
        if not os.path.isfile(meta_file):
            # merged / exported layout: the meta rides under HEAD_EXPORT_SUBDIR
            meta_file = os.path.join(model_dir, HEAD_EXPORT_SUBDIR, cls.HEAD_META_NAME)
        if not os.path.isfile(meta_file):
            return None
        with open(meta_file, 'r', encoding='utf-8') as f:
            meta = json.load(f)
        if not isinstance(meta, dict):
            raise ValueError(f'{meta_file!r} must contain a head metadata object.')
        head_type = meta.pop('head_type', None)
        if head_type is not None and head_type != cls.head_type:
            raise ValueError(f'{meta_file!r} has head_type={head_type!r}, expected {cls.head_type!r}.')
        return meta

    @classmethod
    def _from_saved_meta(cls, meta: Dict[str, Any], **kwargs) -> 'ScoringHead':
        return cls(**meta)

    HEAD_WEIGHTS_NAME = 'scoring_head.safetensors'
    HEAD_META_NAME = 'scoring_head.json'
    #: The serving host's attached-head slot export; a remote-trained adapter carries ONLY this
    #: file, so the reload path must recognize it as a trained-head source too.
    TASK_HEAD_WEIGHTS_NAME = 'task_head.safetensors'

    def head_state_dict(self) -> Dict[str, torch.Tensor]:
        return {k: v.detach().cpu() for k, v in self.state_dict().items() if not k.startswith('_output_embeddings')}

    def save_pretrained(self, save_directory: str, save_weights: bool = True) -> None:
        """Persist the head beside the adapter"""
        from safetensors.torch import save_file

        os.makedirs(save_directory, exist_ok=True)
        if save_weights:
            save_file(self.head_state_dict(), os.path.join(save_directory, self.HEAD_WEIGHTS_NAME))
        with open(os.path.join(save_directory, self.HEAD_META_NAME), 'w', encoding='utf-8') as f:
            json.dump({**self.extra_state_for_save(), 'head_type': self.head_type}, f, indent=2, ensure_ascii=False)

    def save_export(self, output_dir: str, source_model_dir: Optional[str] = None) -> None:
        """Export this head for deployment under ``output_dir / HEAD_EXPORT_SUBDIR``"""
        export_dir = os.path.join(output_dir, HEAD_EXPORT_SUBDIR)
        os.makedirs(export_dir, exist_ok=True)
        self.save_pretrained(export_dir)
        if source_model_dir is None:
            return
        for filename, env_var, subdir in self.factory_artifacts:
            src = self._locate(source_model_dir, filename, env_var, subdir)
            if src is None or not os.path.isfile(src):
                continue
            dst = os.path.join(export_dir, filename)
            if os.path.exists(dst):
                # Laya ships two same-named factory variants; the FIRST artifact wins, matching
                # `_from_factory`'s resolution order.
                continue
            shutil.copy(src, dst)

    def load_pretrained(self, load_directory: str) -> bool:
        """Three scenarios:
        - Adapter checkpoint (LoRA): ``TASK_HEAD_WEIGHTS_NAME`` exists -> load the trained adapter
          head and buffers from it (authoritative over any sidecar ``HEAD_WEIGHTS_NAME`` /
          ``HEAD_META_NAME`` calibration values).
        - Canonical / exported sidecar: only ``HEAD_WEIGHTS_NAME`` exists -> load weights from it.
        - Full-finetune checkpoint: neither file present -> extract the head's parameters from the
          model weight files (the backbone loader has not restored them).

        ``HEAD_META_NAME`` calibration state is applied in all cases (for slot checkpoints, before
        restoring the slot's trained buffers so non-buffer metadata survives without shadowing
        trained calibration buffers). Both files are looked up in ``load_directory`` first, then
        under its ``HEAD_EXPORT_SUBDIR`` subdirectory.
        """
        from safetensors.torch import load_file

        weights_file, slot_file = self._resolve_head_weights(load_directory)
        meta_file = self._first_existing(load_directory, self.HEAD_META_NAME)
        adapter_state = self._adapter_head_state(load_directory)
        has_weights = weights_file is not None
        has_meta = meta_file is not None
        if not has_weights and not has_meta and adapter_state is None:
            return False
        meta = self._read_saved_meta(load_directory) if has_meta else None
        if has_weights:
            state = load_file(weights_file)
            if slot_file is not None:
                own, slot_buffers = self._split_task_head_slot(state, weights_file)
                self._validate_head_state(own, weights_file)
                if meta is not None:
                    self._apply_calibration_meta(meta)
                self._validate_and_load(own, weights_file)
                self._copy_task_head_buffers(slot_buffers)
                return True
            self._validate_and_load(state, weights_file)
        elif adapter_state is not None:
            # Unified format: the head rides the adapter's modules_to_save keys (no weight sidecar).
            own = self._restore_head_state(adapter_state, 'adapter_model.safetensors')
            self._validate_and_load(own, 'adapter_model.safetensors')
        elif has_meta:
            state = self._extract_head_state_from_model_dir(load_directory)
            if state is not None:
                self._validate_and_load(state, 'model weights')
            elif getattr(self, '_needs_checkpoint_weights', False):
                raise FileNotFoundError(f'No trained scoring_head weights found under {load_directory!r}; '
                                        'metadata alone cannot restore the trained head parameters.')
        if meta is not None:
            self._apply_calibration_meta(meta)
        return True

    @staticmethod
    def _first_existing(load_directory: str, filename: str) -> Optional[str]:
        """Locate a head artifact in ``load_directory`` first, then under its export subdirectory."""
        for candidate in (os.path.join(load_directory,
                                       filename), os.path.join(load_directory, HEAD_EXPORT_SUBDIR, filename)):
            if os.path.exists(candidate):
                return candidate
        return None

    def _resolve_head_weights(self, load_directory: str) -> Tuple[Optional[str], Optional[str]]:
        """``(weights_file, slot_file)`` for the trained head weights.

        The attached-head slot export (``task_head.safetensors``) wins when present so a stale
        sidecar ``scoring_head.safetensors`` from the inner base head cannot shadow a trained
        adapter head; ``scoring_head.safetensors`` is the fallback for canonical / merged exports.
        """
        slot_file = self._first_existing(load_directory, self.TASK_HEAD_WEIGHTS_NAME)
        if slot_file is not None:
            return slot_file, slot_file
        weights_file = self._first_existing(load_directory, self.HEAD_WEIGHTS_NAME)
        return weights_file, None

    def _split_head_state(
            self, state: Dict[str, torch.Tensor],
            source: str) -> Tuple[Dict[str, torch.Tensor], List[Tuple[str, torch.Tensor]]]:
        """Validate and split head-relative keys into persistent state and non-persistent buffers
        (``(name, tensor)`` pairs)."""
        buffers = dict(self.named_buffers())
        persistent = set(self.state_dict())
        own: Dict[str, torch.Tensor] = {}
        slot_buffers: List[Tuple[str, torch.Tensor]] = []
        for name, value in state.items():
            if name in persistent:
                own[name] = value
                continue
            buf = buffers.get(name)
            if buf is None:
                raise ValueError(f'{source}: carries {name!r}, which head {type(self).__name__} does not have; '
                                 'the adapter was trained against a different task head.')
            if tuple(buf.shape) != tuple(value.shape):
                raise ValueError(f'{source}: {name!r} has shape {tuple(value.shape)}, the head buffer has '
                                 f'{tuple(buf.shape)}; the adapter was trained against a different head layout.')
            slot_buffers.append((name, value))
        return own, slot_buffers

    def _split_task_head_slot(self, state: Dict[str, torch.Tensor],
                              source: str) -> Tuple[Dict[str, torch.Tensor], List[Tuple[str, torch.Tensor]]]:
        """Validate and split a ``task_head.safetensors`` slot export into persistent state and
        non-persistent buffers (``(name, tensor)`` pairs)."""
        prefix = 'task_head.'
        stripped: Dict[str, torch.Tensor] = {}
        for key, value in state.items():
            if not key.startswith(prefix):
                raise ValueError(f'{source}: slot key {key!r} lacks the {prefix!r} prefix.')
            stripped[key[len(prefix):]] = value
        return self._split_head_state(stripped, source)

    def _copy_task_head_buffers(self, slot_buffers: List[Tuple[str, torch.Tensor]]) -> None:
        """Copy validated non-persistent slot buffers onto the live buffers of ``self``."""
        buffers = dict(self.named_buffers())
        for name, value in slot_buffers:
            buf = buffers[name]
            buf.copy_(value.to(buf.dtype))

    def _restore_head_state(self, state: Dict[str, torch.Tensor], source: str) -> Dict[str, torch.Tensor]:
        """Restore head-relative keys (params AND non-persistent calibration buffers: verbalizer ids /
        ranges / temperatures, which the head's own ``state_dict`` omits). Buffers are the trained
        architecture/calibration, authoritative over any factory default; return the persistent
        parameter state for the regular strict validation."""
        own, slot_buffers = self._split_head_state(state, source)
        self._copy_task_head_buffers(slot_buffers)
        return own

    def _load_task_head_slot(self, state: Dict[str, torch.Tensor], source: str) -> Dict[str, torch.Tensor]:
        """Normalize the serving host's attached-head slot export (``task_head.safetensors``)."""
        own, slot_buffers = self._split_task_head_slot(state, source)
        self._copy_task_head_buffers(slot_buffers)
        return own

    def _adapter_head_state(self, load_directory: str) -> Optional[Dict[str, torch.Tensor]]:
        """Unified-format head weights carried as PEFT modules_to_save keys inside
        ``adapter_model.safetensors`` (``base_model.model.scoring_head.<rel>``, params + non-persistent
        buffers). None when the adapter carries no scoring_head keys (legacy sidecar checkpoint)."""
        path = self._first_existing(load_directory, 'adapter_model.safetensors')
        if path is None:
            return None
        from twinkle.model.base import read_head_adapter_state

        state = read_head_adapter_state(os.path.dirname(path), ('scoring_head', ))
        return state or None

    def _validate_head_state(self, state: Dict[str, torch.Tensor], source: str) -> None:
        if any(key.startswith('_output_embeddings.') for key in state):
            raise ValueError(f'{source} contains a legacy scoring_head._output_embeddings alias. '
                             'Migrate it to the backbone output-embedding key before loading; ignoring it '
                             'could leave the backbone output embeddings randomly initialized.')
        own_keys = {k for k in self.state_dict() if not k.startswith('_output_embeddings')}
        own_params = {n for n, _ in self.named_parameters() if not n.startswith('_output_embeddings')}
        unexpected = set(state) - own_keys
        missing_params = own_params - set(state)
        if unexpected or missing_params:
            raise ValueError(f'{source} does not match head {type(self).__name__}: '
                             f'unexpected={sorted(unexpected)} missing_params={sorted(missing_params)}')

    def _validate_and_load(self, state: Dict[str, torch.Tensor], source: str) -> None:
        self._validate_head_state(state, source)
        self.load_state_dict(state, strict=False)
        self._needs_checkpoint_weights = False

    def _extract_head_state_from_model_dir(self, model_dir: str) -> Optional[Dict[str, torch.Tensor]]:
        """Used when loading a full-finetune checkpoint: ``from_pretrained`` ignored head keys
        (the submodule was not yet attached); this reads them back from safetensors or PyTorch files.
        Matches any dual-mounted head prefix in ``twinkle.model.tasks.HEAD_MODULE_NAMES`` (e.g.
        ``task_head.`` or ``scoring_head.``). Returns ``None`` when the model dir carries no head
        weights (e.g. a factory model).
        """
        from safetensors.torch import load_file
        from twinkle.model.tasks import HEAD_MODULE_NAMES

        prefixes = tuple(f'{name}.' for name in HEAD_MODULE_NAMES)

        def strip_head_prefix(key: str) -> Optional[str]:
            for prefix in prefixes:
                if key.startswith(prefix):
                    return key[len(prefix):]
                nested = f'.{prefix}'
                if nested in key:
                    return key.split(nested, 1)[1]
            return None

        def load_bin(path):
            return torch.load(path, map_location='cpu', weights_only=True)

        for filename, load_weights in (('model.safetensors', load_file), ('pytorch_model.bin', load_bin)):
            index_path = os.path.join(model_dir, filename + '.index.json')
            if os.path.exists(index_path):
                with open(index_path, 'r') as f:
                    index = json.load(f)
                weight_map = index.get('weight_map', {})
                head_keys = {k: stripped for k in weight_map if (stripped := strip_head_prefix(k)) is not None}
                if not head_keys:
                    return None
                shards = {weight_map[k] for k in head_keys}
                result: Dict[str, torch.Tensor] = {}
                for shard in shards:
                    data = load_weights(os.path.join(model_dir, shard))
                    for k, v in data.items():
                        stripped = head_keys.get(k)
                        if stripped is not None:
                            result[stripped] = v
                return result if result else None
            single = os.path.join(model_dir, filename)
            if os.path.exists(single):
                data = load_weights(single)
                result = {}
                for k, v in data.items():
                    stripped = strip_head_prefix(k)
                    if stripped is not None:
                        result[stripped] = v
                return result if result else None
        return None

    def _apply_calibration_meta(self, meta: Dict[str, Any]) -> None:
        """Apply non-parameter calibration meta (temperatures, biases, ...) to this head"""
        if 'head_temperature' in meta and hasattr(self, 'head_temperature'):
            self.head_temperature = torch.as_tensor(float(meta['head_temperature']), dtype=torch.float32)
        temps = meta.get('temperatures')
        if temps and self.has_kind_temperatures():
            for k, name in enumerate(KIND_NAMES):
                if name in temps:
                    self.set_temperature(k, float(temps[name]))


class JevVerbalizerHead(ScoringHead):
    needs_lm_logits = True
    keep_fp32 = True
    head_type = 'jev'
    factory_artifacts = (('decision_head.json', 'JEV_DECISION_HEAD', 'adapter_vllm'), )

    DEFAULT_RANGES = {'noul': (0, 2), 'choice': (8, 24), 'score': (2, 8)}
    DEFAULT_TEMPERATURES = {'noul': 1.0, 'choice': 1.0, 'score': 1.0}

    def __init__(
        self,
        bias: Sequence[float],
        verbalizer_ids: Sequence[int],
        ranges: Dict[str, Sequence[int]],
        temperatures: Dict[str, float],
        head_temperature: float = 1.0,
    ):
        super().__init__()
        self.bias = nn.Parameter(torch.as_tensor(list(bias), dtype=torch.float32))
        self.register_buffer(
            'verbalizer_ids', torch.as_tensor(list(verbalizer_ids), dtype=torch.long), persistent=False)
        self.register_buffer(
            'ranges',
            torch.as_tensor([list(ranges[KIND_NAMES[k]]) for k in range(len(KIND_NAMES))], dtype=torch.long),
            persistent=False,
        )
        # Two-stage temperature: head_temperature (global) × temperatures[kind] (per-kind residual).
        self.register_buffer(
            'head_temperature', torch.as_tensor(float(head_temperature), dtype=torch.float32), persistent=False)
        self.register_buffer(
            'temperatures',
            torch.as_tensor([float(temperatures[KIND_NAMES[k]]) for k in range(len(KIND_NAMES))], dtype=torch.float32),
            persistent=False,
        )

    def forward(self, hidden_states: torch.Tensor, lm_logits: Optional[torch.Tensor], meta: Dict[str,
                                                                                                 Any]) -> ScoringOutput:
        if lm_logits is None:
            raise ValueError('JevVerbalizerHead requires lm_logits (needs_lm_logits must be True).')
        record_index = [int(r) for r in meta['record_index']]
        rows, cols = self._readout_positions(
            record_index, meta, lm_logits.shape[1], lm_logits.device, batch_size=int(lm_logits.shape[0]))
        read_logits = lm_logits[rows, cols, :].float()  # [total_q, vocab]
        return self.forward_readout(read_logits, meta)

    def forward_readout(self, readout_logits: torch.Tensor, meta: Dict[str, Any]) -> ScoringOutput:
        """Score pre-read full-vocab logits: ``[total_q, vocab]`` rows, one per question, each
        already sliced at its readout position by the caller.

        The transformers backend goes through ``forward``; the megatron backend hands pre-read
        rows directly (its forward_step owns the position machinery and vocab-parallel gather).
        """
        kinds = [int(k) for k in meta['kinds']]
        n_options = [int(n) for n in meta['n_options']]
        total_q = len(n_options)
        device = readout_logits.device
        counts = meta.get('counts')
        counts_t = torch.as_tensor([int(c) for c in counts], dtype=torch.long) if counts else None
        if total_q == 0:
            max_opt = int(meta.get('max_opt') or 0)
            empty = torch.zeros((0, max_opt), device=device, dtype=torch.float32)
            return ScoringOutput(
                logits=empty,
                option_mask=torch.zeros((0, max_opt), dtype=torch.bool, device=device),
                kinds=torch.zeros((0, ), dtype=torch.long, device=device),
                counts=counts_t,
            )

        log_probs = torch.log_softmax(readout_logits.float(), dim=-1)  # log P(token), matching vLLM's logprob

        verbalizer_ids = self.verbalizer_ids.to(device)
        bias = self.bias.to(device=device, dtype=torch.float32)
        ranges = self.ranges.to(device)
        temperatures = self.temperatures.to(device=device, dtype=torch.float32)
        head_t = self.head_temperature.to(device=device, dtype=torch.float32)
        per_question: List[torch.Tensor] = []
        for i in range(total_q):
            k = kinds[i]
            n = n_options[i]
            lo = int(ranges[k][0])
            hi = int(ranges[k][1])
            if lo + n > verbalizer_ids.shape[0] or n > hi - lo:
                raise ValueError(
                    f'JEV kind {KIND_NAMES[k]} supports at most {hi - lo} options (verbalizer slots), got {n}.')
            ids = verbalizer_ids[lo:lo + n]  # [n]
            lp = log_probs[i].gather(0, ids)  # [n]
            z = (lp + bias[lo:lo + n]) / (head_t * temperatures[k])
            per_question.append(z)

        max_opt = int(meta.get('max_opt') or max(n_options))
        logits, option_mask = pad_option_logits(per_question, width=max_opt)
        return ScoringOutput(
            logits=logits,
            option_mask=option_mask,
            kinds=torch.as_tensor(kinds, dtype=torch.long, device=device),
            counts=counts_t,
        )

    @staticmethod
    def _readout_positions(record_index: List[int],
                           meta: Dict[str, Any],
                           padded_len: int,
                           device,
                           batch_size: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        if batch_size is None:
            if meta.get('packed_lengths') is not None:
                batch_size = 1
            elif meta.get('seq_lens') is not None:
                batch_size = len(meta['seq_lens'])
            else:
                batch_size = max((int(r) for r in record_index), default=-1) + 1
        layout = RecordLayout.from_meta(meta, batch_size=batch_size, seq_len=padded_len, device=device)
        return layout.last_positions(record_index)

    def extra_state_for_save(self) -> Dict[str, Any]:
        return {
            'bias': self.bias.detach().float().tolist(),
            'verbalizer_ids': self.verbalizer_ids.tolist(),
            'ranges': {
                KIND_NAMES[k]: self.ranges[k].tolist()
                for k in range(len(KIND_NAMES))
            },
            'head_temperature': float(self.head_temperature),
            'temperatures': {
                KIND_NAMES[k]: float(self.temperatures[k])
                for k in range(len(KIND_NAMES))
            },
        }

    @classmethod
    def _from_factory(cls, model_dir: str, model=None, config=None) -> 'JevVerbalizerHead':
        head_file = cls._locate(model_dir, 'decision_head.json', 'JEV_DECISION_HEAD', subdir='adapter_vllm')
        if head_file is None:
            raise FileNotFoundError(
                f'JEV decision_head.json not found under {model_dir!r} (or {model_dir}/adapter_vllm). '
                'Set JEV_DECISION_HEAD to its path.')
        with open(head_file, 'r') as f:
            head = json.load(f)
        for key in ('bias', 'verbalizer_ids'):
            if key not in head:
                raise KeyError(f'decision_head.json missing required key {key!r}: {head_file}')
        ranges = {k: tuple(v) for k, v in head.get('slots', {}).get('ranges', {}).items()}
        for kind, default in cls.DEFAULT_RANGES.items():
            ranges.setdefault(kind, default)

        temperatures = dict(cls.DEFAULT_TEMPERATURES)
        calib_file = os.environ.get('JEV_DECIDE_CALIBRATION')
        if not calib_file or not os.path.exists(calib_file):
            calib_file = cls._locate(
                os.path.dirname(os.path.dirname(os.path.abspath(head_file))),
                'calibration.json',
                'JEV_DECIDE_CALIBRATION',
            )
        if calib_file and os.path.exists(calib_file):
            with open(calib_file, 'r') as f:
                calib = json.load(f)
            per_kind = calib.get('per_kind', {})
            temperatures.update({k: float(v) for k, v in per_kind.items() if k in temperatures})
        head_temperature = (
            float(calib.get('head_temperature', 1.0)) if calib_file and os.path.exists(calib_file) else 1.0)
        return cls(head['bias'], head['verbalizer_ids'], ranges, temperatures, head_temperature=head_temperature)

    @staticmethod
    def _resolve_verbalizer_token_id(tokenizer, text: str) -> int:
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) == 1:
            return ids[0]
        unk = getattr(tokenizer, 'unk_token_id', None)
        if unk is None:
            raise ValueError(f'Tokenizer cannot resolve verbalizer token for {text!r} '
                             f'(encodes to {len(ids)} tokens: {ids}) and has no unk_token_id.')
        from swift.dev.utils import get_logger

        get_logger().warning(f'decision: verbalizer label {text!r} encodes to {len(ids)} tokens ({ids}); '
                             f'falling back to unk_token_id={unk}. The head slot will read this unk column '
                             f'instead of the intended token; a LoRA on lm_head can still learn the correct '
                             f'distribution on that column, but multiple labels collapsing to the same unk '
                             f'id makes them indistinguishable (degenerate). Consider using a tokenizer that '
                             f'encodes the verbalizer labels as single tokens.')
        return unk

    @classmethod
    def from_tokenizer(cls, tokenizer, config=None) -> 'JevVerbalizerHead':
        """Random-init path for training a decision model from scratch on any CausalLM.

        Args:
            tokenizer: the base model's tokenizer (any `PreTrainedTokenizerBase`).
            config: unused (accepted for signature parity with `from_pretrained`).

        Returns:
            A `JevVerbalizerHead` with zero-initialized bias and unit temperatures, ready for
            joint training with a LoRA adapter on the base CausalLM.
        """
        noul_words = ['false', 'true']
        score_words = ['0', '1', '2', '3', '4', '5']
        choice_words = list(string.ascii_uppercase[:16])  # A..P

        verbalizer_ids = [
            cls._resolve_verbalizer_token_id(tokenizer, w) for w in noul_words + score_words + choice_words
        ]
        bias = [0.0] * len(verbalizer_ids)
        ranges = dict(cls.DEFAULT_RANGES)
        temperatures = dict(cls.DEFAULT_TEMPERATURES)
        return cls(bias, verbalizer_ids, ranges, temperatures, head_temperature=1.0)


class StartLuxLetterHead(JevVerbalizerHead):
    DEFAULT_RANGES = {'noul': (0, 2), 'choice': (0, 26), 'score': (0, 10)}
    head_type = 'startlux'
    factory_artifacts = (('decision_config.json', 'STARTLUX_DECISION_CONFIG', None), )

    @classmethod
    def _from_saved_meta(cls, meta: Dict[str, Any], model_dir: str, **kwargs) -> 'StartLuxLetterHead':
        cls._check_prompt_attention(model_dir, os.path.join(model_dir, 'config.json'), {})
        return cls(**meta)

    @staticmethod
    def _check_prompt_attention(model_dir: str, config_file: str, head: Dict[str, Any]) -> None:
        prompt_attention = head.get('prompt_attention')
        if prompt_attention is None and os.path.isfile(config_file):
            with open(config_file, 'r') as f:
                prompt_attention = json.load(f).get('jev_prompt_attention')
        if prompt_attention == 'bidirectional':
            raise ValueError(f'{model_dir!r} uses bidirectional attention. Use --model_type startlux_instant.')

    @classmethod
    def _from_factory(  # noqa: C901
            cls,
            model_dir: str,
            model=None,
            config=None,
            tokenizer=None,
    ) -> 'StartLuxLetterHead':
        """model/config are accepted for signature parity with the other heads' loaders; `tokenizer`
        is used only to resolve `letter_token_ids` when decision_config.json omits them."""
        head_file = cls._locate(model_dir, 'decision_config.json', 'STARTLUX_DECISION_CONFIG')
        if head_file is None:
            raise FileNotFoundError(
                f'StartLux decision_config.json not found under {model_dir!r}. The letter token ids and the '
                'per-kind read-out temperatures ship in the model folder beside the weights; point --model at a '
                'StartLux-Decision checkpoint (or set STARTLUX_DECISION_CONFIG).')
        with open(head_file, 'r') as f:
            head = json.load(f)
        cls._check_prompt_attention(model_dir, os.path.join(os.path.dirname(head_file), 'config.json'), head)
        temperatures = head.get('temperature_by_type') or {}
        if any(k not in KIND_NAMES or not isinstance(v, (int, float)) or v <= 0 for k, v in temperatures.items()):
            raise ValueError(f'{head_file}: temperature_by_type must map noul/choice/score to positive numbers.')
        temperatures = {k: float(temperatures[k]) for k in KIND_NAMES if k in temperatures}
        for kind, default in cls.DEFAULT_TEMPERATURES.items():
            temperatures.setdefault(kind, default)
        letters = head.get('letter_token_ids')
        if letters is None:
            if tokenizer is None:
                raise ValueError(f'{head_file} has no letter_token_ids and no tokenizer was passed to resolve them.')
            from swift.dev.utils import get_logger

            get_logger().warning(f'{head_file}: letter_token_ids missing; resolving A..Z from the tokenizer.')
            letters = []
            for letter in string.ascii_uppercase:
                ids = tokenizer.encode(letter, add_special_tokens=False)
                if len(ids) != 1:
                    raise ValueError(f'The letter {letter!r} is not a single token ({ids}); the letter read-out '
                                     'needs the 26 ids from decision_config.json.')
                letters.append(ids[0])
        if (not isinstance(letters, (list, tuple)) or len(letters) != len(string.ascii_uppercase)
                or not all(isinstance(t, int) for t in letters) or len(set(letters)) != len(letters)):
            raise ValueError(f'{head_file}: letter_token_ids must be 26 distinct token ids (A to Z).')
        bias = head.get('letter_bias')
        if bias is None:
            bias = [0.0] * len(letters)
        elif (not isinstance(bias, (list, tuple)) or len(bias) != len(letters)
              or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in bias)):
            raise ValueError(
                f'{head_file}: letter_bias must be {len(letters)} numbers, one per letter_token_ids entry.')
        bias = [float(v) for v in bias]
        return cls(bias, list(letters), dict(cls.DEFAULT_RANGES), temperatures, head_temperature=1.0)

    def save_export(self, output_dir: str, source_model_dir: Optional[str] = None) -> None:
        """Export ``decision_config.json`` WITH the trained letter bias beside the sidecar pair"""
        super().save_export(output_dir, source_model_dir=source_model_dir)
        export_dir = os.path.join(output_dir, HEAD_EXPORT_SUBDIR)
        os.makedirs(export_dir, exist_ok=True)
        config = {
            'letter_token_ids': [int(token_id) for token_id in self.verbalizer_ids],
            'temperature_by_type': {
                KIND_NAMES[k]: float(self.temperatures[k])
                for k in range(len(KIND_NAMES))
            },
            'letter_bias': self.bias.detach().float().tolist(),
        }
        with open(os.path.join(export_dir, 'decision_config.json'), 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2, ensure_ascii=False)


class StartLuxInstantHead(StartLuxLetterHead):
    head_type = 'startlux_instant'

    def forward(self, hidden_states: Optional[torch.Tensor], lm_logits: Optional[torch.Tensor],
                meta: Dict[str, Any]) -> ScoringOutput:
        if meta.get('packed_lengths') is not None:
            raise ValueError(
                'StartLux Instant uses bidirectional full attention and does not support packing / padding_free yet.')
        return super().forward(hidden_states, lm_logits, meta)

    @staticmethod
    def _check_prompt_attention(model_dir: str, config_file: str, head: Dict[str, Any]) -> None:
        # Exported letter weights can live under scoring_head/, but the backbone config stays at the root.
        backbone_config = os.path.join(model_dir, 'config.json')
        if not os.path.isfile(backbone_config):
            raise ValueError(f'StartLux Instant needs {backbone_config!r} to verify bidirectional prompt attention.')
        with open(backbone_config, encoding='utf-8') as f:
            attention = json.load(f).get('jev_prompt_attention')
        if attention != 'bidirectional' or head.get('prompt_attention', attention) != attention:
            raise ValueError(f'{model_dir!r}: StartLux Instant requires bidirectional prompt attention.')


class EvidenceRoutingLayer(nn.Module):
    """One cross-attention block of Clef's `JointSchemaHead`."""

    def __init__(self, width: int, heads: int, feedforward: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.query_norm = nn.LayerNorm(width)
        self.memory_norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.attention_dropout = nn.Dropout(dropout)
        self.feedforward_norm = nn.LayerNorm(width)
        self.feedforward = nn.Sequential(
            nn.Linear(width, feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feedforward, width),
            nn.Dropout(dropout),
        )

    def forward(self, queries: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        normalized_queries = self.query_norm(queries)
        routed, _ = self.attention(
            normalized_queries, self.memory_norm(memory), self.memory_norm(memory), need_weights=False)
        queries = queries + self.attention_dropout(routed)
        return queries + self.feedforward(self.feedforward_norm(queries))


def _batched_enabled(env_key: str) -> bool:
    """Batched decision heads run by default; setting the head's env var to 0 selects the
    per-record loop (SWIFT_CLEF_BATCHED / SWIFT_KEV_BATCHED)."""
    return os.environ.get(env_key, '1') != '0'


@dataclass
class _ClefBatchLayout:
    """Padded per-record grid the batched Clef forward computes over"""

    packed_starts: torch.Tensor
    packed_ends: torch.Tensor
    types: torch.Tensor
    owner: torch.Tensor
    option_index: torch.Tensor
    option_valid: torch.Tensor
    question_valid: torch.Tensor
    region_positions: torch.Tensor
    lex_positions: torch.Tensor
    lex_segments: torch.Tensor
    seq_lens: torch.Tensor
    output_rows: torch.Tensor

    @property
    def q_max(self) -> int:  # grid widths are readable straight off the shapes
        return int(self.types.shape[1])

    @property
    def p_max(self) -> int:
        return int(self.owner.shape[1])

    @property
    def o_max(self) -> int:
        return int(self.option_index.shape[2])


def _compile_clef_batch_layout(
    record_index: List[int],
    n_options: List[int],
    question_spans: Sequence[Tuple[int, int]],
    option_spans: Sequence[Sequence[Tuple[int, int]]],
    kinds: List[int],
    seq_lens: List[int],
    padded_len: int,
    left_padding: bool,
    device: torch.device,
) -> _ClefBatchLayout:
    """Translate the flattened decision meta into the padded grid the batched forward needs"""
    batch = len(seq_lens)
    groups: List[List[int]] = [[] for _ in range(batch)]
    for qi, rec in enumerate(record_index):
        groups[rec].append(qi)
    q_max = max(len(g) for g in groups)
    p_max = max(sum(n_options[qi] for qi in g) for g in groups)
    o_max = max(n_options)
    spans = q_max + p_max + 1
    starts = [[0] * spans for _ in range(batch)]
    ends = [[0] * spans for _ in range(batch)]
    types = [[0] * q_max for _ in range(batch)]
    owner = [[0] * p_max for _ in range(batch)]
    option_index = [[[0] * o_max for _ in range(q_max)] for _ in range(batch)]
    option_valid = [[[0] * o_max for _ in range(q_max)] for _ in range(batch)]
    question_valid = [[0] * q_max for _ in range(batch)]
    region_positions: List[int] = []
    lex_positions: List[int] = []
    lex_segments: List[int] = []
    output_rows = [0] * len(record_index)
    region_base = 0
    for rec, group in enumerate(groups):
        seq_len = int(seq_lens[rec])
        offset = (padded_len - seq_len) if left_padding else 0
        span_starts = [question_spans[qi][0] for qi in group] + [s for qi in group for s, _ in option_spans[qi]]
        span_ends = [question_spans[qi][1] for qi in group] + [e for qi in group for _, e in option_spans[qi]]
        # spans are unpadded offsets into the record's real tokens; anything crossing that
        # range would silently pool padding (or run off the padded grid), so fail loudly here
        bad_spans = [(int(start), int(end)) for start, end in zip(span_starts, span_ends)
                     if not 0 <= start < end <= seq_len]
        if bad_spans:
            raise ValueError(f'record {rec} carries question/option spans outside its real tokens '
                             f'(seq_len={seq_len}); spans must satisfy 0 <= start < end <= seq_len, '
                             f'got e.g. {bad_spans[:3]}')
        low = min(span_starts)
        high = max(max(span_ends), seq_len)
        region_positions.extend(rec * padded_len + p for p in range(offset + low, offset + high))
        base = region_base - offset - low
        starts[rec][spans - 1], ends[rec][spans - 1] = base + offset + seq_len - 1, base + offset + seq_len
        region_base += high - low
        flat_option = 0
        for local, qi in enumerate(group):
            starts[rec][local] = base + offset + question_spans[qi][0]
            ends[rec][local] = base + offset + question_spans[qi][1]
            types[rec][local] = kinds[qi]
            question_valid[rec][local] = 1
            output_rows[qi] = rec * q_max + local
            for option, (start, end) in enumerate(option_spans[qi]):
                starts[rec][q_max + flat_option] = base + offset + start
                ends[rec][q_max + flat_option] = base + offset + end
                owner[rec][flat_option] = local
                option_index[rec][local][option] = flat_option
                option_valid[rec][local][option] = 1
                lex_positions.extend(rec * padded_len + p for p in range(offset + start, offset + end))
                lex_segments.extend([rec * p_max + flat_option] * (end - start))
                flat_option += 1

    def _moved(values, dtype=torch.long) -> torch.Tensor:
        return torch.as_tensor(values, dtype=dtype, device=device)

    return _ClefBatchLayout(
        packed_starts=_moved(starts),
        packed_ends=_moved(ends),
        types=_moved(types),
        owner=_moved(owner),
        option_index=_moved(option_index),
        option_valid=_moved(option_valid, dtype=torch.bool),
        question_valid=_moved(question_valid, dtype=torch.bool),
        region_positions=_moved(region_positions),
        lex_positions=_moved(lex_positions),
        lex_segments=_moved(lex_segments),
        seq_lens=_moved([int(s) for s in seq_lens]),
        output_rows=_moved(output_rows),
    )


def _route_evidence_padded(layer: EvidenceRoutingLayer, queries: torch.Tensor, memory: torch.Tensor,
                           padding: torch.Tensor) -> torch.Tensor:
    """EvidenceRoutingLayer.forward over a padded batch, memory keys masked by ``padding``."""
    normalized_memory = layer.memory_norm(memory)
    routed, _ = layer.attention(
        layer.query_norm(queries),
        normalized_memory,
        normalized_memory,
        key_padding_mask=padding,
        need_weights=False,
    )
    queries = queries + layer.attention_dropout(routed)
    return queries + layer.feedforward(layer.feedforward_norm(queries))


def _decode_fields_padded(
    layer: nn.TransformerDecoderLayer,
    fields: torch.Tensor,
    memory: torch.Tensor,
    field_padding: torch.Tensor,
    padding: torch.Tensor,
) -> torch.Tensor:
    """One TransformerDecoderLayer over the padded question grid and the padded memory."""
    return layer(
        fields,
        memory,
        tgt_key_padding_mask=field_padding,
        memory_key_padding_mask=padding,
    )


class ClefJointSchemaHead(ScoringHead):
    """Clef's joint schema head: a real parameterised decoder over span-pooled hidden states."""

    needs_output_embeddings = True
    needs_lm_logits = False
    keep_fp32 = False
    # This head's readout is defined against post-final-norm hidden states; the wrapper
    # applies the backbone's final norm before feeding the head.
    final_norm_hidden = True
    head_type = 'clef'
    factory_artifacts = (
        ('joint_head_config.json', 'CLEF_JOINT_HEAD_CONFIG', None),
        ('joint_head.safetensors', 'CLEF_JOINT_HEAD_WEIGHTS', None),
    )

    def __init__(
        self,
        hidden_size: int,
        width: int,
        routing_layers: int,
        layers: int,
        heads: int,
        feedforward: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self._head_config = dict(
            hidden_size=hidden_size,
            width=width,
            routing_layers=routing_layers,
            layers=layers,
            heads=heads,
            feedforward=feedforward,
            dropout=dropout,
        )
        self.hidden_norm = nn.LayerNorm(hidden_size)
        self.memory_projection = nn.Linear(hidden_size, width, bias=False)
        self.question_projection = nn.Linear(hidden_size, width, bias=False)
        self.option_question_projection = nn.Linear(hidden_size, width, bias=False)
        self.global_projection = nn.Linear(hidden_size, width, bias=False)
        self.option_context_projection = nn.Linear(hidden_size, width, bias=False)
        self.option_lexical_projection = nn.Linear(hidden_size, width, bias=False)
        self.type_embedding = nn.Embedding(3, width)
        self.evidence_layers = nn.ModuleList([
            EvidenceRoutingLayer(width=width, heads=heads, feedforward=feedforward, dropout=dropout)
            for _ in range(routing_layers)
        ])
        self.option_summary_norm = nn.LayerNorm(width)
        self.layers = nn.ModuleList([
            nn.TransformerDecoderLayer(
                d_model=width,
                nhead=heads,
                dim_feedforward=feedforward,
                dropout=dropout,
                activation='gelu',
                batch_first=True,
                norm_first=True,
            ) for _ in range(layers)
        ])
        self.field_norm = nn.LayerNorm(width)
        self.option_norm = nn.LayerNorm(width)
        self.residual_scorer = nn.Sequential(
            nn.Linear(width * 4, width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width, 1),
        )
        self.prior_logit_scale = nn.Parameter(torch.zeros(()))
        self.joint_logit_scale = nn.Parameter(torch.zeros(()))
        self.residual_gate = nn.Parameter(torch.zeros(()))

    @staticmethod
    def _mean_span(values: torch.Tensor, span: Tuple[int, int]) -> torch.Tensor:
        start, end = span
        return values[start:end].mean(dim=0)

    def forward(self, hidden_states: torch.Tensor, lm_logits: Optional[torch.Tensor], meta: Dict[str,
                                                                                                 Any]) -> ScoringOutput:
        input_ids = meta.get('input_ids')
        if input_ids is None:
            raise ValueError('ClefJointSchemaHead requires meta["input_ids"] (the collated token ids the '
                             'model forward carries alongside decision_meta).')
        if getattr(self, '_output_embeddings', None) is None:
            raise RuntimeError('ClefJointSchemaHead needs output embeddings; the loader must call '
                               'set_output_embeddings (needs_output_embeddings=True).')
        device = hidden_states.device
        n_options = [int(n) for n in meta['n_options']]
        kinds = [int(k) for k in meta['kinds']]
        total_q = len(n_options)
        counts = meta.get('counts')
        counts_t = torch.as_tensor([int(c) for c in counts], dtype=torch.long, device=device) if counts else None
        if total_q == 0:
            max_opt = int(meta.get('max_opt') or 0)
            empty = torch.zeros((0, max_opt), device=device, dtype=hidden_states.dtype)
            return ScoringOutput(
                logits=empty,
                option_mask=torch.zeros((0, max_opt), dtype=torch.bool, device=device),
                kinds=torch.zeros((0, ), dtype=torch.long, device=device),
                counts=counts_t,
            )

        question_spans = meta['question_spans']
        option_spans = meta['option_spans']
        record_index = [int(r) for r in meta['record_index']]
        layout = RecordLayout.from_meta(
            meta,
            batch_size=int(hidden_states.shape[0]),
            seq_len=int(hidden_states.shape[1]),
            device=device,
        )
        output_embedding_weight = self._output_embeddings.weight

        if (not layout.is_packed and _batched_enabled('SWIFT_CLEF_BATCHED') and torch.is_tensor(input_ids)
                and set(record_index) == set(range(layout.num_records)) and record_index == sorted(record_index)
                and min(n_options) >= 1):
            return self._forward_batched(hidden_states, meta, input_ids, output_embedding_weight)

        by_record: List[List[int]] = [[] for _ in range(layout.num_records)]
        for qi in range(total_q):
            rec = record_index[qi]
            if not 0 <= rec < layout.num_records:
                raise ValueError(f'Clef record_index {rec} out of range for {layout.num_records} records.')
            by_record[rec].append(qi)

        normalized_hidden = self.hidden_norm(hidden_states)
        if torch.is_tensor(input_ids):
            input_ids = input_ids.to(device=device)
            if layout.is_packed and input_ids.ndim == 1:
                input_ids = input_ids.unsqueeze(0)
            if (input_ids.ndim != 2 or int(input_ids.shape[0]) != layout.batch_size
                    or int(input_ids.shape[1]) != layout.total_len):
                raise ValueError(f'Clef input_ids shape {tuple(input_ids.shape)} does not match layout '
                                 f'({layout.batch_size}, {layout.total_len}).')
        per_question: List[torch.Tensor] = []
        per_kind: List[int] = []
        for rec, sequence_hidden in layout.iter_record_slices(normalized_hidden):
            qidxs = by_record[rec]
            if not qidxs:
                continue
            start = layout.offsets[rec]
            end = start + layout.seq_lens[rec]
            if torch.is_tensor(input_ids):
                input_ids_slice = input_ids[0 if layout.is_packed else rec, start:end]
            elif layout.is_packed:
                row_ids = input_ids[0] if len(input_ids) == 1 and isinstance(input_ids[0], (list, tuple)) else input_ids
                input_ids_slice = torch.as_tensor(row_ids[start:end], dtype=torch.long, device=device)
            else:
                input_ids_slice = torch.as_tensor(input_ids[rec][start:end], dtype=torch.long, device=device)
            record_logits = self._score_record(
                sequence_hidden,
                input_ids_slice,
                0,
                qidxs,
                question_spans,
                option_spans,
                kinds,
                output_embedding_weight,
            )
            per_question.extend(record_logits)
            per_kind.extend(kinds[qi] for qi in qidxs)

        max_opt = int(meta.get('max_opt') or max(n_options))
        logits, option_mask = pad_option_logits(per_question, width=max_opt)
        return ScoringOutput(
            logits=logits,
            option_mask=option_mask,
            kinds=torch.as_tensor(per_kind, dtype=torch.long, device=device),
            counts=counts_t,
        )

    def _score_record(
        self,
        sequence_hidden: torch.Tensor,
        input_ids_row: torch.Tensor,
        pad_offset: int,
        qidxs: List[int],
        question_spans: List[Any],
        option_spans: List[Any],
        kinds: List[int],
        output_embedding_weight: torch.Tensor,
    ) -> List[torch.Tensor]:
        """Per-record scoring body for the joint schema head."""
        seq_len = int(sequence_hidden.shape[0])
        if len(input_ids_row) < pad_offset + seq_len:
            raise ValueError(
                f'Clef input_ids_row length ({len(input_ids_row)}) is shorter than required {pad_offset + seq_len}.')
        for qi in qidxs:
            q_start, q_end = int(question_spans[qi][0]), int(question_spans[qi][1])
            if not 0 <= q_start < q_end <= seq_len:
                raise ValueError(f'Clef question span {(q_start, q_end)} out of range for seq_len={seq_len}.')
            for o_start, o_end in option_spans[qi]:
                if not 0 <= int(o_start) < int(o_end) <= seq_len:
                    raise ValueError(
                        f'Clef option span {(int(o_start), int(o_end))} out of range for seq_len={seq_len}.')
        memory = self.memory_projection(sequence_hidden).unsqueeze(0)  # [1, seq_len, width]
        global_vector = sequence_hidden[-1]  # [H]
        question_vectors = torch.stack([self._mean_span(sequence_hidden, question_spans[qi]) for qi in qidxs])
        type_ids = torch.as_tensor([kinds[qi] for qi in qidxs], device=sequence_hidden.device, dtype=torch.long)

        option_contexts: List[torch.Tensor] = []
        lexical_options: List[torch.Tensor] = []
        option_counts: List[int] = []
        for qi in qidxs:
            spans = option_spans[qi]
            context_vectors = torch.stack([self._mean_span(sequence_hidden, span) for span in spans])
            lexical_vectors = []
            for start, end in spans:
                token_ids = input_ids_row[pad_offset + int(start):pad_offset + int(end)]
                lexical_vectors.append(output_embedding_weight[token_ids].mean(dim=0))
            lexical_options.append(torch.stack(lexical_vectors))
            option_contexts.append(context_vectors)
            option_counts.append(len(spans))

        option_queries = []
        for question_index, (context_vectors, lexical) in enumerate(zip(option_contexts, lexical_options)):
            option_queries.append(
                self.option_context_projection(context_vectors) + self.option_lexical_projection(lexical)
                + self.option_question_projection(question_vectors[question_index].unsqueeze(0)))
        routed_options = torch.cat(option_queries, dim=0).unsqueeze(0)
        for layer in self.evidence_layers:
            routed_options = layer(routed_options, memory)
        routed_options = routed_options[0]
        split_options = list(torch.split(routed_options, option_counts, dim=0))

        base_fields = self.question_projection(question_vectors)
        option_summaries = []
        for field, options in zip(base_fields, split_options):
            routing_weights = torch.softmax(torch.matmul(options, field) / math.sqrt(options.shape[-1]), dim=0)
            option_summaries.append(torch.sum(routing_weights.unsqueeze(-1) * options, dim=0))
        fields = (
            base_fields + self.option_summary_norm(torch.stack(option_summaries))
            + self.global_projection(global_vector.unsqueeze(0)) + self.type_embedding(type_ids))
        fields = fields.unsqueeze(0)
        for layer in self.layers:
            fields = layer(fields, memory)
        fields = self.field_norm(fields[0])

        record_logits: List[torch.Tensor] = []
        for field, lexical, routed in zip(fields, lexical_options, split_options):
            anchor = F.normalize(question_vectors[len(record_logits)] + global_vector, dim=-1)
            lexical_anchor = F.normalize(lexical, dim=-1)
            prior_scale = self.prior_logit_scale.clamp(max=math.log(100.0)).exp()
            prior = prior_scale * torch.matmul(lexical_anchor, anchor)
            options = self.option_norm(routed)
            repeated_field = field.unsqueeze(0).expand_as(options)
            cosine = F.cosine_similarity(repeated_field, options, dim=-1)
            features = torch.cat(
                [repeated_field, options, repeated_field * options,
                 torch.abs(repeated_field - options)], dim=-1)
            residual = self.residual_scorer(features).squeeze(-1)
            joint_scale = self.joint_logit_scale.clamp(max=math.log(100.0)).exp()
            joint = joint_scale * cosine + residual
            record_logits.append(prior + torch.sigmoid(self.residual_gate) * joint)
        return record_logits

    def _forward_batched(
        self,
        hidden_states: torch.Tensor,
        meta: Dict[str, Any],
        input_ids: torch.Tensor,
        output_embedding_weight: torch.Tensor,
    ) -> ScoringOutput:
        """Whole-batch scoring pass, numerically equivalent to the per-record loop above"""
        device = hidden_states.device
        n_options = [int(n) for n in meta['n_options']]
        kinds = [int(k) for k in meta['kinds']]
        padded_len = int(hidden_states.shape[1])
        batch = int(hidden_states.shape[0])
        seq_lens = [int(s) for s in (meta.get('seq_lens') or [padded_len] * batch)]
        left_padding = bool(meta.get('left_padding', False))
        counts = meta.get('counts')
        counts_t = (torch.as_tensor([int(c) for c in counts], dtype=torch.long, device=device) if counts else None)
        layout = _compile_clef_batch_layout(
            [int(r) for r in meta['record_index']],
            n_options,
            meta['question_spans'],
            meta['option_spans'],
            kinds,
            seq_lens,
            padded_len,
            left_padding,
            device,
        )
        input_ids = input_ids.to(device=device)
        compute_dtype = hidden_states.dtype

        normalized = self.hidden_norm(hidden_states)
        memory = self.memory_projection(normalized)

        region_rows = normalized.reshape(-1, normalized.shape[-1])[layout.region_positions].to(torch.float32)
        prefix = torch.cumsum(torch.cat([region_rows.new_zeros(1, region_rows.shape[-1]), region_rows]), dim=0)
        span_counts = (layout.packed_ends - layout.packed_starts).clamp(min=1).unsqueeze(-1)
        pooled = ((prefix[layout.packed_ends] - prefix[layout.packed_starts]) / span_counts).to(compute_dtype)
        question_vectors = pooled[:, :layout.q_max]
        contexts = pooled[:, layout.q_max:layout.q_max + layout.p_max]
        global_vector = pooled[:, -1]

        emb_dtype = output_embedding_weight.dtype
        option_token_ids = input_ids.reshape(-1)[layout.lex_positions]
        lex_rows = output_embedding_weight[option_token_ids].to(torch.float32)
        lex_sums = lex_rows.new_zeros(batch * layout.p_max, lex_rows.shape[-1])
        lex_sums.index_add_(0, layout.lex_segments, lex_rows)
        option_counts = (layout.packed_ends[:, layout.q_max:layout.q_max + layout.p_max]
                         - layout.packed_starts[:, layout.q_max:layout.q_max + layout.p_max]).clamp(min=1)
        lexical = (lex_sums / option_counts.reshape(-1, 1)).view(batch, layout.p_max, -1).to(emb_dtype)

        positions = torch.arange(padded_len, device=device)
        pad_offsets = (padded_len - layout.seq_lens) if left_padding else torch.zeros_like(layout.seq_lens)
        padding = (positions.unsqueeze(0) < pad_offsets.unsqueeze(-1)) | (
            positions.unsqueeze(0) >= (pad_offsets + layout.seq_lens).unsqueeze(-1))

        hidden_size = question_vectors.shape[-1]
        owner_questions = question_vectors.gather(1, layout.owner.unsqueeze(-1).expand(-1, -1, hidden_size))
        routed = (
            self.option_context_projection(contexts) + self.option_lexical_projection(lexical)
            + self.option_question_projection(owner_questions))
        for layer in self.evidence_layers:
            routed = _route_evidence_padded(layer, routed, memory, padding)

        width = routed.shape[-1]
        options_grid = routed.gather(1,
                                     layout.option_index.view(batch, -1, 1).expand(-1, -1, width)).view(
                                         batch, layout.q_max, layout.o_max, width)
        base_fields = self.question_projection(question_vectors)
        scores = torch.matmul(options_grid, base_fields.unsqueeze(-1)).squeeze(-1) / math.sqrt(width)
        scores = scores.masked_fill(~layout.option_valid & layout.question_valid.unsqueeze(-1), float('-inf'))
        weights = torch.softmax(scores, dim=-1)
        summaries = (weights.unsqueeze(-1) * options_grid).sum(dim=2)
        fields = (
            base_fields + self.option_summary_norm(summaries) + self.global_projection(global_vector).unsqueeze(1)
            + self.type_embedding(layout.types))
        field_padding = ~layout.question_valid
        for layer in self.layers:
            fields = _decode_fields_padded(layer, fields, memory, field_padding, padding)
        fields = self.field_norm(fields)

        anchors = F.normalize(question_vectors + global_vector.unsqueeze(1), dim=-1)
        owner_anchors = anchors.gather(1, layout.owner.unsqueeze(-1).expand(-1, -1, hidden_size))
        prior_scale = self.prior_logit_scale.clamp(max=math.log(100.0)).exp()
        prior = prior_scale * (F.normalize(lexical, dim=-1) * owner_anchors.to(lexical.dtype)).sum(-1)
        prior = prior.to(compute_dtype)
        owner_fields = fields.gather(1, layout.owner.unsqueeze(-1).expand(-1, -1, width))
        normed = self.option_norm(routed)
        cosine = F.cosine_similarity(owner_fields, normed, dim=-1)
        features = torch.cat([owner_fields, normed, owner_fields * normed, (owner_fields - normed).abs()], dim=-1)
        residual = self.residual_scorer(features).squeeze(-1)
        joint_scale = self.joint_logit_scale.clamp(max=math.log(100.0)).exp()
        per_option = prior + torch.sigmoid(self.residual_gate) * (joint_scale * cosine + residual)

        logits_grid = per_option.gather(1, layout.option_index.view(batch, -1)).view(batch, layout.q_max, layout.o_max)
        logits_grid = logits_grid.masked_fill(~layout.option_valid, float('-inf'))
        logits = logits_grid.view(batch * layout.q_max, layout.o_max).index_select(0, layout.output_rows)
        option_mask = layout.option_valid.view(batch * layout.q_max, layout.o_max).index_select(0, layout.output_rows)
        max_opt = int(meta.get('max_opt') or layout.o_max)
        if max_opt > layout.o_max:
            extra = max_opt - layout.o_max
            logits = F.pad(logits, (0, extra), value=float('-inf'))
            option_mask = F.pad(option_mask, (0, extra))
        elif max_opt < layout.o_max:
            logits, option_mask = logits[:, :max_opt], option_mask[:, :max_opt]
        return ScoringOutput(
            logits=logits,
            option_mask=option_mask,
            kinds=torch.as_tensor(kinds, dtype=torch.long, device=device),
            counts=counts_t,
        )

    def extra_state_for_save(self) -> Dict[str, Any]:
        return dict(self._head_config)

    @classmethod
    def _from_factory(cls, model_dir: str, model=None, config=None) -> 'ClefJointSchemaHead':
        from safetensors.torch import load_file

        config_file = cls._locate(model_dir, 'joint_head_config.json', 'CLEF_JOINT_HEAD_CONFIG')
        weights_file = cls._locate(model_dir, 'joint_head.safetensors', 'CLEF_JOINT_HEAD_WEIGHTS')
        if config_file is None:
            raise FileNotFoundError(
                f'Clef joint_head_config.json not found under {model_dir!r}. Set CLEF_JOINT_HEAD_CONFIG to its path.')
        if weights_file is None:
            raise FileNotFoundError(
                f'Clef joint_head.safetensors not found under {model_dir!r}. Set CLEF_JOINT_HEAD_WEIGHTS to its path.')
        with open(config_file, 'r') as f:
            head_config = json.load(f)
        head = cls(**head_config)
        state = load_file(weights_file)
        missing, unexpected = head.load_state_dict(state, strict=False)
        if missing or unexpected:
            raise RuntimeError(f'Clef joint head strict load failed: missing={missing}, unexpected={unexpected}')
        return head


THX02_DECISION_CONFIG_KEYS = ('attention_mode', 'codes', 'temperature')


def load_thx02_decision_config(model_dir: str) -> Dict[str, Any]:
    """Read and validate THX-02's `decision_config.json` (answer codes, temperature, attention mode, image
    pixel bound). `THX02_DECISION_CONFIG` overrides the path; trained checkpoints can instead carry
    the same configuration under `config.json`'s `thx02_decision_config` key."""
    config_file = ScoringHead._locate(model_dir, 'decision_config.json', 'THX02_DECISION_CONFIG')
    if config_file is None:
        config_file = os.path.join(model_dir, 'config.json')
        decision_config = None
        if os.path.isfile(config_file):
            with open(config_file, 'r') as f:
                decision_config = json.load(f).get('thx02_decision_config')
        if decision_config is None:
            raise FileNotFoundError(f'THX-02 decision_config.json not found under {model_dir!r}.')
    else:
        with open(config_file, 'r') as f:
            decision_config = json.load(f)
    if not isinstance(decision_config, dict):
        raise ValueError(f'THX-02 decision configuration in {config_file!r} must be an object.')
    missing = [key for key in THX02_DECISION_CONFIG_KEYS if key not in decision_config]
    if missing:
        raise ValueError(
            f'THX-02 {config_file!r} is missing required keys {missing}; expected {list(THX02_DECISION_CONFIG_KEYS)}.')
    if decision_config['attention_mode'] != 'noncausal_full_attention':
        raise ValueError(f'THX-02 expects attention_mode=noncausal_full_attention in {config_file!r}, got '
                         f"{decision_config['attention_mode']!r}.")
    if not decision_config['codes']:
        raise ValueError(f'THX-02 {config_file!r} lists no answer codes.')
    return decision_config


class Thx02ReadoutHead(ScoringHead):
    """THX-02 inline readout"""

    needs_output_embeddings = False
    needs_lm_logits = False
    keep_fp32 = False
    head_type = 'thx02'
    factory_artifacts = (
        ('readout.safetensors', 'THX02_READOUT', None),
        ('decision_config.json', 'THX02_DECISION_CONFIG', None),
    )

    def __init__(
        self,
        hidden_size: int,
        num_codes: int = 255,
        temperature: float = 1.0,
        head_temperature: float = 1.0,
        temperatures: Optional[Dict[str, float]] = None,
    ) -> None:
        super().__init__()
        self.readout = nn.Linear(hidden_size, num_codes, bias=False)
        self.temperature = float(temperature)
        temps = temperatures or {}
        self.register_buffer(
            'head_temperature', torch.as_tensor(float(head_temperature), dtype=torch.float32), persistent=False)
        self.register_buffer(
            'temperatures',
            torch.as_tensor([float(temps.get(KIND_NAMES[k], 1.0)) for k in range(len(KIND_NAMES))],
                            dtype=torch.float32),
            persistent=False,
        )

    def forward(self, hidden_states: torch.Tensor, lm_logits: Optional[torch.Tensor], meta: Dict[str,
                                                                                                 Any]) -> ScoringOutput:
        device = hidden_states.device
        n_options = [int(n) for n in meta['n_options']]
        counts = meta.get('counts')
        counts_t = torch.as_tensor([int(c) for c in counts], dtype=torch.long, device=device) if counts else None
        max_opt = int(meta.get('max_opt') or max(n_options, default=0))
        if not n_options:
            return ScoringOutput(
                logits=torch.zeros((0, max_opt), device=device, dtype=hidden_states.dtype),
                option_mask=torch.zeros((0, max_opt), dtype=torch.bool, device=device),
                kinds=torch.zeros((0, ), dtype=torch.long, device=device),
                counts=counts_t,
            )
        padded_len = int(hidden_states.shape[1])
        seq_lens = meta.get('seq_lens') or [padded_len] * int(hidden_states.shape[0])
        left_padding = bool(meta.get('left_padding', False))
        rows, cols = [], []
        for record, position in zip(meta['record_index'], meta['readout_positions']):
            offset = padded_len - int(seq_lens[int(record)]) if left_padding else 0
            rows.append(int(record))
            cols.append(offset + int(position))
        rows_t = torch.as_tensor(rows, dtype=torch.long, device=device)
        cols_t = torch.as_tensor(cols, dtype=torch.long, device=device)
        kinds_t = torch.as_tensor([int(k) for k in meta['kinds']], dtype=torch.long, device=device)
        calibration = (
            self.head_temperature.to(device=device, dtype=torch.float32)
            * self.temperatures.to(device=device, dtype=torch.float32)[kinds_t])
        code_logits = self.readout(hidden_states[rows_t, cols_t]).float() / self.temperature / calibration[:, None]
        per_question = [code_logits[i, :n] for i, n in enumerate(n_options)]
        logits, option_mask = pad_option_logits(per_question, width=max_opt)
        return ScoringOutput(logits=logits, option_mask=option_mask, kinds=kinds_t, counts=counts_t)

    def extra_state_for_save(self) -> Dict[str, Any]:
        return {
            'hidden_size': self.readout.in_features,
            'num_codes': self.readout.out_features,
            'temperature': self.temperature,
            'head_temperature': float(self.head_temperature),
            'temperatures': {
                KIND_NAMES[k]: float(self.temperatures[k])
                for k in range(len(KIND_NAMES))
            },
        }

    @classmethod
    def _from_factory(cls, model_dir: str, model=None, config=None) -> 'Thx02ReadoutHead':
        from safetensors.torch import load_file

        weights_file = cls._locate(model_dir, 'readout.safetensors', 'THX02_READOUT')
        if weights_file is None:
            raise FileNotFoundError(f'THX-02 readout.safetensors not found under {model_dir!r}.')
        decision_config = load_thx02_decision_config(model_dir)
        state = load_file(weights_file)
        num_codes, hidden_size = state['weight'].shape
        if num_codes != len(decision_config['codes']):
            raise ValueError(
                f"THX-02 readout has {num_codes} codes, decision_config.json lists {len(decision_config['codes'])}.")
        head = cls(hidden_size=hidden_size, num_codes=num_codes, temperature=float(decision_config['temperature']))
        missing, unexpected = head.readout.load_state_dict(state, strict=False)
        if missing or unexpected:
            raise RuntimeError(f'THX-02 readout strict load failed: missing={missing}, unexpected={unexpected}')
        return head


def load_h2o_serve_config(model_dir: str) -> Dict[str, Any]:
    config_file = os.path.join(model_dir, 'serve_config.json')
    if not os.path.isfile(config_file):
        return {}
    with open(config_file, encoding='utf-8') as f:
        return json.load(f) or {}


def load_h2o_labels(model_dir: str) -> List[str]:
    """The 255 option labels the released readout was trained with.

    The label order IS the readout's row order (`label_rows`), so they must come from the checkpoint
    itself rather than a local copy.
    """
    labels = load_h2o_serve_config(model_dir).get('labels')
    if not labels:
        raise FileNotFoundError(f'H2O needs serve_config.json with a `labels` list under {model_dir!r} '
                                '(the released h2o-lightning-4b checkpoint ships one).')
    return list(labels)


H2O_TWO_WAY_ENV = 'H2O_TWO_WAY'
_H2O_TWO_WAY_VALUES = {'1', 'true', 'yes', 'on', 'bidirectional', 'two_way', 'two-way'}
_H2O_ONE_WAY_VALUES = {'0', 'false', 'no', 'off', 'unidirectional', 'causal', 'one_way', 'one-way'}


def _parse_h2o_two_way(value: Any) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in _H2O_TWO_WAY_VALUES:
        return True
    if text in _H2O_ONE_WAY_VALUES:
        return False
    return None


def load_h2o_two_way_default(model_dir: str) -> bool:
    """`serve_config.json` declares `two_way.default = bidirectional`, so the checkpoint's own default is
    followable; a config without a `two_way` block (older layouts, test fixtures) means one-way.
    """
    block = load_h2o_serve_config(model_dir).get('two_way') or {}
    if not isinstance(block, dict):
        return False
    return bool(_parse_h2o_two_way(block.get('default')))


def resolve_h2o_two_way(model_dir: str) -> bool:
    """`H2O_TWO_WAY` (1/0, true/false, ...) overrides the checkpoint's default."""
    override = _parse_h2o_two_way(os.environ.get(H2O_TWO_WAY_ENV, ''))
    if override is not None:
        return override
    return load_h2o_two_way_default(model_dir)


def load_h2o_serve_temperatures(model_dir: str, two_way: Optional[bool] = None) -> Dict[str, float]:
    """Per-kind readout temperatures for the active mode (choice/noul/score)"""
    config = load_h2o_serve_config(model_dir)
    if two_way is None:
        two_way = resolve_h2o_two_way(model_dir)
    temps = (config.get('two_way') or {}).get('temperature') if two_way else None
    temps = temps or config.get('temperature') or {}
    return {str(k): float(v) for k, v in temps.items() if isinstance(v, (int, float))}


class H2OReadoutHead(ScoringHead):
    """H2O inline readout: a FIXED 255 x hidden label matrix dotted with the last hidden state"""

    needs_output_embeddings = False
    needs_lm_logits = False
    keep_fp32 = True
    head_type = 'h2o'
    factory_artifacts = (('label_rows.safetensors', 'H2O_LABEL_ROWS', None), )

    def __init__(
        self,
        hidden_size: int,
        num_codes: int = 255,
        temperature: float = 1.0,
        head_temperature: float = 1.0,
        temperatures: Optional[Dict[str, float]] = None,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_codes = int(num_codes)
        self.temperature = float(temperature)
        self.register_buffer('label_rows', torch.zeros(self.num_codes, self.hidden_size, dtype=torch.float32))
        self.register_buffer('label_token_ids', torch.zeros(self.num_codes, dtype=torch.long))
        self.register_buffer(
            'head_temperature', torch.as_tensor(float(head_temperature), dtype=torch.float32), persistent=False)
        temps = temperatures or {}
        self.register_buffer(
            'temperatures',
            torch.as_tensor([float(temps.get(KIND_NAMES[k], 1.0)) for k in range(len(KIND_NAMES))],
                            dtype=torch.float32),
            persistent=False,
        )

    @classmethod
    def _from_factory(cls, model_dir: str, model=None, config=None, **kwargs) -> 'H2OReadoutHead':
        from safetensors.torch import load_file

        weights_file = cls._locate(model_dir, 'label_rows.safetensors', 'H2O_LABEL_ROWS')
        if weights_file is None:
            raise FileNotFoundError(f'H2O needs label_rows.safetensors under {model_dir!r} (or set H2O_LABEL_ROWS).')
        state = load_file(weights_file)
        if 'W' not in state or 'token_ids' not in state:
            raise ValueError(f'{weights_file} must contain W and token_ids, got {list(state)}')
        label_rows = state['W'].float()
        token_ids = state['token_ids'].long()
        hidden_size = int(label_rows.shape[1])
        if config is not None:
            expected = getattr(config, 'hidden_size', None)
            if expected is None:
                expected = getattr(getattr(config, 'text_config', None), 'hidden_size', None)
            if expected is not None and int(expected) != hidden_size:
                raise ValueError(f'label_rows hidden_size={hidden_size} != config hidden_size={expected}')
        # `label_rows.safetensors` may come from H2O_LABEL_ROWS while the run reads a fine-tuned output dir;
        # serve_config.json then lives next to the weights rather than in model_dir.
        config_dir = model_dir
        for candidate in (model_dir, os.path.dirname(os.path.abspath(weights_file))):
            if os.path.isfile(os.path.join(candidate, 'serve_config.json')):
                config_dir = candidate
                break
        head = cls(
            hidden_size=hidden_size,
            num_codes=int(label_rows.shape[0]),
            temperatures=load_h2o_serve_temperatures(config_dir),
        )
        head.label_rows.copy_(label_rows)
        head.label_token_ids.copy_(token_ids)
        return head

    def forward(self, hidden_states: torch.Tensor, lm_logits: Optional[torch.Tensor], meta: Dict[str,
                                                                                                 Any]) -> ScoringOutput:
        device = hidden_states.device
        n_options = [int(n) for n in meta['n_options']]
        counts = meta.get('counts')
        counts_t = torch.as_tensor([int(c) for c in counts], dtype=torch.long, device=device) if counts else None
        max_opt = int(meta.get('max_opt') or max(n_options, default=0))
        if not n_options:
            return ScoringOutput(
                logits=torch.zeros((0, max_opt), device=device, dtype=torch.float32),
                option_mask=torch.zeros((0, max_opt), dtype=torch.bool, device=device),
                kinds=torch.zeros((0, ), dtype=torch.long, device=device),
                counts=counts_t,
            )
        padded_len = int(hidden_states.shape[1])
        seq_lens = meta.get('seq_lens') or [padded_len] * int(hidden_states.shape[0])
        left_padding = bool(meta.get('left_padding', False))
        rows, cols = [], []
        for record, position in zip(meta['record_index'], meta['readout_positions']):
            offset = padded_len - int(seq_lens[int(record)]) if left_padding else 0
            rows.append(int(record))
            cols.append(offset + int(position))
        rows_t = torch.as_tensor(rows, dtype=torch.long, device=device)
        cols_t = torch.as_tensor(cols, dtype=torch.long, device=device)
        kinds_t = torch.as_tensor([int(k) for k in meta['kinds']], dtype=torch.long, device=device)
        calibration = (
            self.head_temperature.to(device=device, dtype=torch.float32)
            * self.temperatures.to(device=device, dtype=torch.float32)[kinds_t])
        # label_rows is fp32 and fixed; cast the hidden state instead of the label rows.
        code_logits = F.linear(hidden_states[rows_t, cols_t].float(), self.label_rows)
        code_logits = code_logits / self.temperature / calibration[:, None]
        per_question = [code_logits[i, :n] for i, n in enumerate(n_options)]
        logits, option_mask = pad_option_logits(per_question, width=max_opt)
        return ScoringOutput(logits=logits, option_mask=option_mask, kinds=kinds_t, counts=counts_t)

    def extra_state_for_save(self) -> Dict[str, Any]:
        return {
            'hidden_size': self.hidden_size,
            'num_codes': self.num_codes,
            'temperature': self.temperature,
            'head_temperature': float(self.head_temperature),
            'temperatures': {
                KIND_NAMES[k]: float(self.temperatures[k])
                for k in range(len(KIND_NAMES))
            },
        }


class OmniOptionScorer(nn.Module):
    """OmniJev's decision head"""

    def __init__(self, d_model: int, d_hidden: int = 1024, n_types: int = 3, norm: str = 'sigmoid') -> None:
        super().__init__()
        self.opt = nn.Sequential(nn.Linear(d_model, d_hidden), nn.GELU(), nn.Linear(d_hidden, d_hidden))
        self.que = nn.Sequential(nn.Linear(d_model, d_hidden), nn.GELU(), nn.Linear(d_hidden, d_hidden))
        self.score = nn.Linear(d_hidden, 1)
        self.log_tau = nn.Parameter(torch.zeros(n_types))
        self.norm = norm
        self.abstain = nn.Linear(d_hidden, 1)
        self.feat = nn.Linear(6, d_hidden)
        self.feat_lin = nn.Linear(6, 1)

    def logits(self, u_opts: torch.Tensor, z_q: torch.Tensor, type_id: int = 0, feats=None) -> torch.Tensor:
        """The vector the probabilities come from, abstain last"""
        g = torch.tanh(self.que(z_q))
        h = self.opt(u_opts) * g[None, :]  # FiLM-style gating
        if feats is not None:
            h = h + self.feat(feats)
        tau = torch.exp(self.log_tau[type_id])
        logit = self.score(h).squeeze(-1)
        if feats is not None:
            logit = logit + self.feat_lin(feats).squeeze(-1)
        logit = logit / tau
        if self.norm == 'softmax' and type_id != 0:
            a = self.abstain(g).squeeze(-1) / tau
            return torch.cat([logit, a[None]])
        return torch.cat([logit, torch.zeros_like(logit[:1])])


class OmniOrdinalHead(nn.Module):
    """OmniJev's ordinal (score) head. Strict-loads"""

    def __init__(self, d_model: int, d_hidden: int = 512) -> None:
        super().__init__()
        self.z = nn.Sequential(nn.Linear(d_model, d_hidden), nn.GELU(), nn.Linear(d_hidden, 1))
        self.cut = nn.Sequential(nn.Linear(d_model, d_hidden), nn.GELU(), nn.Linear(d_hidden, 1))

    def forward(self, z_q: torch.Tensor, u_levels: torch.Tensor) -> torch.Tensor:
        """z_q [D], u_levels [L, D] (levels in the caller's order) -> probs [L] (sum ~ 1)."""
        z = self.z(z_q).squeeze(-1)
        raw = self.cut(u_levels).squeeze(-1)
        theta = raw[0] + torch.cat([torch.zeros(1, device=raw.device), torch.cumsum(F.softplus(raw[1:]), 0)])
        cdf = torch.sigmoid(theta - z)
        cdf = torch.cat([cdf[:-1], torch.ones(1, device=cdf.device)])
        return torch.cat([cdf[:1], cdf[1:] - cdf[:-1]]).clamp(min=1e-8)


class OmniJevHead(ScoringHead):
    """OmniJev System-1 head (branch-only: the loader's branch forward supplies the per-question
    (u, zq, feats) features; scoring happens in ``forward_features`` / ``score_features``)."""

    needs_lm_logits = False
    keep_fp32 = True
    head_type = 'omnijev'
    factory_artifacts = (
        ('head_meta.json', 'OMNIJEV_HEAD_META', None),
        ('head.pt', 'OMNIJEV_HEAD', None),
        ('ord.pt', 'OMNIJEV_ORD', None),
    )

    def __init__(
        self,
        hidden_size: int,
        head_hidden: int = 1024,
        ord_hidden: int = 512,
        n_types: int = 3,
        norm: str = 'softmax',
        ordinal: bool = True,
        temperatures: Optional[Dict[str, float]] = None,
        noul_bias: float = 0.0,
        head_temperature: float = 1.0,
    ) -> None:
        super().__init__()
        self.head = OmniOptionScorer(hidden_size, head_hidden, n_types, norm)
        self.ord = OmniOrdinalHead(hidden_size, ord_hidden)
        self.ordinal = bool(ordinal)
        temps = temperatures or {}
        self.register_buffer(
            'head_temperature', torch.as_tensor(float(head_temperature), dtype=torch.float32), persistent=False)
        self.register_buffer(
            'temps',
            torch.as_tensor([float(temps.get(KIND_NAMES[k], 1.0)) for k in range(n_types)], dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer('noul_bias', torch.as_tensor(float(noul_bias), dtype=torch.float32), persistent=False)

    def forward_features(
        self,
        per_question_features: Sequence[Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]],
        meta: Dict[str, Any],
    ) -> ScoringOutput:
        """Branch entry point: the loader runs the two-stage cached branch forward."""
        kinds = [int(k) for k in meta['kinds']]
        n_options = [int(n) for n in meta['n_options']]
        counts = meta.get('counts')
        if not n_options:
            return self._assemble([], kinds, counts, int(meta.get('max_opt') or 0), torch.device('cpu'))
        device = per_question_features[0][0].device
        per_question = [
            self.score_features(u, zq, feats, kinds[qi]) for qi, (u, zq, feats) in enumerate(per_question_features)
        ]
        max_opt = int(meta.get('max_opt') or max(n_options))
        return self._assemble(per_question, kinds, counts, max_opt, device)

    def _assemble(
        self,
        per_question: List[torch.Tensor],
        kinds: List[int],
        counts: Optional[Any],
        max_opt: int,
        device: torch.device,
    ) -> ScoringOutput:
        counts_t = torch.as_tensor([int(c) for c in counts], dtype=torch.long, device=device) if counts else None
        if not per_question:
            return ScoringOutput(
                logits=torch.zeros((0, max_opt), device=device, dtype=torch.float32),
                option_mask=torch.zeros((0, max_opt), dtype=torch.bool, device=device),
                kinds=torch.zeros((0, ), dtype=torch.long, device=device),
                counts=counts_t,
            )
        logits, option_mask = pad_option_logits(per_question, width=max_opt)
        return ScoringOutput(
            logits=logits,
            option_mask=option_mask,
            kinds=torch.as_tensor(kinds, dtype=torch.long, device=device),
            counts=counts_t,
        )

    def score_features(self, u: torch.Tensor, zq: torch.Tensor, feats: Optional[torch.Tensor],
                       kind: int) -> torch.Tensor:
        if self.ordinal and kind == 2:
            probs = self.ord(zq, u)
            cols = torch.log(probs.clamp(min=1e-8))
        else:
            cols = self.head.logits(u, zq, kind, feats)  # noul -> [yes,0]; choice -> [opts..., abstain]
        if not self.training:  # serving-time post-hoc calibration (temperature + noul log-odds bias)
            head_t = self.head_temperature.to(cols.device)
            tau = (head_t * self.temps[kind]).to(cols.device)
            if kind == 0:
                bias = self.noul_bias.to(cols.device)
                cols = torch.cat([(cols[0:1] + bias) / tau, cols[1:] / tau])
            else:
                cols = cols / tau
        return cols

    def extra_state_for_save(self) -> Dict[str, Any]:
        """Persist the calibration + flags so a reloaded checkpoint rebuilds the head without head_meta.json."""
        return {
            'hidden_size': self.head.opt[0].in_features,
            'head_hidden': self.head.opt[0].out_features,
            'ord_hidden': self.ord.z[0].out_features,
            'n_types': self.head.log_tau.numel(),
            'norm': self.head.norm,
            'ordinal': self.ordinal,
            'head_temperature': float(self.head_temperature),
            'temperatures': {
                KIND_NAMES[k]: float(self.temps[k])
                for k in range(len(KIND_NAMES))
            },
            'noul_bias': float(self.noul_bias),
        }

    def _apply_calibration_meta(self, meta: Dict[str, Any]) -> None:
        """Restore fitted temperatures (shared base form, via the ``temps`` alias) + noul_bias."""
        super()._apply_calibration_meta(meta)
        if 'noul_bias' in meta:
            self.noul_bias = torch.as_tensor(float(meta['noul_bias']), dtype=torch.float32)

    @classmethod
    def _from_factory(cls, model_dir: str, model=None, config=None) -> 'OmniJevHead':
        meta_file = cls._locate(model_dir, 'head_meta.json', 'OMNIJEV_HEAD_META')
        head_meta: Dict[str, Any] = {}
        if meta_file is not None:
            with open(meta_file, 'r') as f:
                head_meta = json.load(f)
        norm = head_meta.get('norm', 'sigmoid')
        ordinal = bool(head_meta.get('ordinal'))
        temps = head_meta.get('temperatures') or {}
        biases = head_meta.get('biases') or {}
        stray = [k for k in biases if k != 'noul']
        if stray:
            raise ValueError(f'head_meta.json has biases for {sorted(stray)}, but only noul has a boundary a '
                             'bias can move (a renormalised softmax over several options is unchanged by a '
                             'constant).')
        head_file = cls._locate(model_dir, 'head.pt', 'OMNIJEV_HEAD')
        if head_file is None:
            raise FileNotFoundError(f'OmniJev head.pt not found under {model_dir!r}. Set OMNIJEV_HEAD to its path.')
        head_sd = torch.load(head_file, map_location='cpu')
        opt0 = head_sd.get('opt.0.weight')
        hidden_size = int(opt0.shape[1]) if opt0 is not None else cls._resolve_hidden_size(model_dir, model, config)
        head = cls(
            hidden_size,
            head_hidden=min(1024, 2 * hidden_size),
            ord_hidden=min(512, hidden_size),
            norm=norm,
            ordinal=ordinal,
            temperatures={
                k: float(v)
                for k, v in temps.items()
            },
            noul_bias=float(biases.get('noul', 0.0)),
            head_temperature=float(head_meta.get('head_temperature', 1.0)),
        )
        missing, unexpected = head.head.load_state_dict(head_sd, strict=False)
        if missing or unexpected:
            raise RuntimeError(f'OmniJev head.pt strict load failed: missing={missing}, unexpected={unexpected}')
        if ordinal:
            ord_file = cls._locate(model_dir, 'ord.pt', 'OMNIJEV_ORD')
            if ord_file is None:
                raise FileNotFoundError(
                    f'OmniJev ord.pt not found under {model_dir!r} (ordinal=True). Set OMNIJEV_ORD to its path.')
            o_missing, o_unexpected = head.ord.load_state_dict(torch.load(ord_file, map_location='cpu'), strict=False)
            if o_missing or o_unexpected:
                raise RuntimeError(f'OmniJev ord.pt strict load failed: missing={o_missing}, unexpected={o_unexpected}')
        return head

    @staticmethod
    def _resolve_hidden_size(model_dir: str, model, config) -> int:
        """The backbone text hidden size (== head.pt's `opt.0.weight` in-features). Prefer the live
        model/config, else read the checkpoint's `config.json` text_config."""
        for cfg in (config, getattr(model, 'config', None)):
            text_cfg = getattr(cfg, 'text_config', None) if cfg is not None else None
            hidden = getattr(text_cfg, 'hidden_size', None) or getattr(cfg, 'hidden_size', None)
            if hidden:
                return int(hidden)
        cfg_path = os.path.join(model_dir, 'config.json')
        if os.path.exists(cfg_path):
            with open(cfg_path, 'r') as f:
                raw = json.load(f)
            hidden = (raw.get('text_config') or {}).get('hidden_size') or raw.get('hidden_size')
            if hidden:
                return int(hidden)
        raise ValueError(f'OmniJevHead cannot resolve the backbone hidden_size from {model_dir!r} / model / config.')


def _compile_kev_batch_layout(
    record_index: List[int],
    n_options: List[int],
    decide_idx: Sequence[int],
    opt_idx: Sequence[Sequence[int]],
    layout: RecordLayout,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Flat ``</decide>`` row per question + padded [total_q, o_max] ``</opt>`` row grid"""
    total_q = len(n_options)
    o_max = max(n_options)
    for qi in range(total_q):
        if len(opt_idx[qi]) != n_options[qi]:
            raise ValueError(f'Kev meta mismatch: question {qi} has {n_options[qi]} options but '
                             f'{len(opt_idx[qi])} </opt> positions.')
    decide_rows = layout.flat_relative_indices(record_index, [int(pos) for pos in decide_idx])
    opt_records: List[int] = []
    opt_rel_pos: List[int] = []
    for qi in range(total_q):
        rec = record_index[qi]
        positions = [int(pos) for pos in opt_idx[qi]]
        opt_records.extend([rec] * len(positions))
        opt_rel_pos.extend(positions)
        pad_count = o_max - len(positions)
        if pad_count > 0:
            # Reuse the first valid option for unused pad columns (sliced away after scoring).
            opt_records.extend([rec] * pad_count)
            opt_rel_pos.extend([positions[0]] * pad_count)
    opt_rows = layout.flat_relative_indices(opt_records, opt_rel_pos).view(total_q, o_max)
    return decide_rows, opt_rows


class KevPointerHead(ScoringHead):
    needs_lm_logits = False
    keep_fp32 = True
    DEFAULT_POINTER_DIM = 256
    head_type = 'kev'
    factory_artifacts = (('head.pt', 'KEV_HEAD', None), )

    def __init__(self, hidden_size: int, pointer_dim: int = DEFAULT_POINTER_DIM, temperature: float = 1.0) -> None:
        super().__init__()
        # Attribute names q/k match head.pt['head'] keys exactly (strict load, 0 missing / 0 unexpected).
        self.q = nn.Linear(hidden_size, pointer_dim)
        self.k = nn.Linear(hidden_size, pointer_dim)
        self.register_buffer('temperature', torch.tensor(float(temperature)), persistent=False)
        self.scale = float(pointer_dim)**-0.5

    def _pointer_logits(self, h_decide: torch.Tensor, h_opts: torch.Tensor) -> torch.Tensor:
        """The pointer score: q(decide) · k(option) scaled; temperature (eval-time only) applied."""
        z = (self.k(h_opts) * self.q(h_decide)).sum(-1) * self.scale
        if not self.training:
            z = z / self.temperature
        return z

    def _assemble(self, per_question: List[torch.Tensor], kinds: List[int], counts, max_opt: int,
                  device) -> ScoringOutput:
        counts_t = torch.as_tensor([int(c) for c in counts], dtype=torch.long, device=device) if counts else None
        logits, option_mask = pad_option_logits(per_question, width=max_opt)
        return ScoringOutput(
            logits=logits,
            option_mask=option_mask,
            kinds=torch.as_tensor(kinds, dtype=torch.long, device=device),
            counts=counts_t,
        )

    def forward_pointer(self, features: Sequence[Tuple[torch.Tensor, torch.Tensor]], meta: Dict[str,
                                                                                                Any]) -> ScoringOutput:
        n_options = [int(n) for n in meta['n_options']]
        kinds = [int(k) for k in meta.get('kinds') or []]
        total_q = len(n_options)
        max_opt = int(meta.get('max_opt') or (max(n_options) if n_options else 0))
        if total_q == 0 or len(features) != total_q:
            raise ValueError(f'Kev branch features ({len(features)}) do not match total_q ({total_q}).')
        for qi, (_, h_opts) in enumerate(features):
            if h_opts.shape[0] != n_options[qi]:
                raise ValueError(f'Kev meta mismatch: question {qi} has {n_options[qi]} options but '
                                 f'{h_opts.shape[0]} </opt> hidden vectors.')
        per_question = [self._pointer_logits(h_decide, h_opts) for h_decide, h_opts in features]
        return self._assemble(per_question, kinds, meta.get('counts'), max_opt, features[0][0].device)

    def forward(self, hidden_states: torch.Tensor, lm_logits: Optional[torch.Tensor], meta: Dict[str,
                                                                                                 Any]) -> ScoringOutput:
        n_options = [int(n) for n in meta['n_options']]
        kinds = [int(k) for k in meta.get('kinds') or []]
        counts = meta.get('counts')
        device = hidden_states.device
        total_q = len(n_options)
        max_opt = int(meta.get('max_opt') or (max(n_options) if n_options else 0))
        if total_q == 0:
            empty = torch.zeros((0, max_opt), device=device, dtype=torch.float32)
            return ScoringOutput(
                logits=empty,
                option_mask=torch.zeros((0, max_opt), dtype=torch.bool, device=device),
                kinds=torch.zeros((0, ), dtype=torch.long, device=device),
                counts=torch.as_tensor([int(c) for c in counts], dtype=torch.long, device=device) if counts else None,
            )

        record_index = [int(r) for r in meta['record_index']]
        decide_idx = meta['decide_idx']
        opt_idx = meta['opt_idx']
        layout = RecordLayout.from_meta(
            meta,
            batch_size=int(hidden_states.shape[0]),
            seq_len=int(hidden_states.shape[1]),
            device=device,
        )
        if _batched_enabled('SWIFT_KEV_BATCHED') and min(n_options) >= 1:
            return self._forward_batched(hidden_states, meta, layout=layout)

        flat_hidden = hidden_states.float().reshape(-1, hidden_states.shape[-1])
        decide_flat = layout.flat_relative_indices(record_index, [int(d) for d in decide_idx])
        decide_hidden = flat_hidden.index_select(0, decide_flat)

        per_question: List[torch.Tensor] = []
        for qi in range(total_q):
            if len(opt_idx[qi]) != n_options[qi]:
                raise ValueError(f'Kev meta mismatch: question {qi} has {n_options[qi]} options but '
                                 f'{len(opt_idx[qi])} </opt> positions.')
            opt_flat = layout.flat_relative_indices([record_index[qi]] * n_options[qi], [int(o) for o in opt_idx[qi]])
            h_opts = flat_hidden[opt_flat]  # [K, d]
            per_question.append(self._pointer_logits(decide_hidden[qi], h_opts))

        return self._assemble(per_question, kinds, counts, max_opt, device)

    def _forward_batched(
        self,
        hidden_states: torch.Tensor,
        meta: Dict[str, Any],
        layout: Optional[RecordLayout] = None,
    ) -> ScoringOutput:
        """Whole-batch pointer scoring, numerically equivalent to the per-question loop above"""
        device = hidden_states.device
        n_options = [int(n) for n in meta['n_options']]
        if layout is None:
            layout = RecordLayout.from_meta(
                meta,
                batch_size=int(hidden_states.shape[0]),
                seq_len=int(hidden_states.shape[1]),
                device=device,
            )
        decide_rows, opt_rows = _compile_kev_batch_layout(
            [int(r) for r in meta['record_index']],
            n_options,
            meta['decide_idx'],
            meta['opt_idx'],
            layout,
        )
        flat = hidden_states.float().reshape(-1, hidden_states.shape[-1])
        queries = self.q(flat[decide_rows])  # [total_q, P]
        keys = self.k(flat[opt_rows])  # [total_q, o_max, P]
        scores = (keys * queries.unsqueeze(1)).sum(-1) * self.scale
        if not self.training:
            scores = scores / self.temperature
        per_question = [scores[qi, :n] for qi, n in enumerate(n_options)]
        return self._assemble(
            per_question,
            [int(k) for k in meta.get('kinds') or []],
            meta.get('counts'),
            int(meta.get('max_opt') or max(n_options)),
            device,
        )

    def extra_state_for_save(self) -> Dict[str, Any]:
        return {
            'hidden_size': self.q.in_features,
            'pointer_dim': self.q.out_features,
            'temperature': float(self.temperature),
        }

    def _apply_calibration_meta(self, meta: Dict[str, Any]) -> None:
        if 'temperature' in meta:
            self.temperature = torch.tensor(float(meta['temperature']))

    @classmethod
    def _from_factory(cls, model_dir: str, model=None, config=None) -> 'KevPointerHead':
        head_file = cls._locate(model_dir, 'head.pt', 'KEV_HEAD')
        if head_file is None:
            raise FileNotFoundError(
                f'Kev head.pt not found under {model_dir!r}. The pointer head ships beside the LoRA '
                'adapter in the jaredpalmer/kev-{0.8b,4b,9b} repo, NOT in the base repo; set KEV_HEAD to '
                'its path (see examples/train/decision/kev.sh).')
        state = torch.load(head_file, map_location='cpu')
        head_sd = state.get('head') if isinstance(state, dict) else None
        if not head_sd or 'q.weight' not in head_sd or 'k.weight' not in head_sd:
            raise ValueError(f'Kev head.pt {head_file!r} has no head state dict under the "head" key '
                             f'(expected q.weight / q.bias / k.weight / k.bias); '
                             f'got keys={list(state) if isinstance(state, dict) else type(state)}.')
        head = cls(hidden_size=int(head_sd['q.weight'].shape[1]), pointer_dim=int(head_sd['q.weight'].shape[0]))
        missing, unexpected = head.load_state_dict(head_sd, strict=False)
        if missing or unexpected:
            raise RuntimeError(f'Kev head.pt strict load failed: missing={missing}, unexpected={unexpected}')
        head.temperature = torch.tensor(float(state.get('temperature', 1.0)))
        return head


class LayaHead(ScoringHead):
    needs_lm_logits = False
    keep_fp32 = True
    # ModernBERT encoder backbone: the loader's forward wrapper feeds us last_hidden_state directly.
    encoder_backbone = True
    head_type = 'laya'
    factory_artifacts = (
        ('rl_agent_config.json', 'LAYA_CONFIG', 'typed-decisions'),
        ('rl_agent_config.json', 'LAYA_CONFIG', 'multilingual'),
    )

    # swift kind id -> Laya question-type id
    LAYA_QTYPE_OF_KIND = {0: 2, 1: 0, 2: 1}

    def __init__(
        self,
        hidden_size: int,
        head_layers: int = 2,
        dropout: float = 0.1,
        temperatures: Optional[Sequence[float]] = None,
        temperature_by_options: Optional[Dict[str, float]] = None,
    ) -> None:
        super().__init__()
        self.dropout = float(dropout)
        d = hidden_size
        nhead = max(1, d // 64)
        layer = nn.TransformerEncoderLayer(d, nhead, 4 * d, dropout, batch_first=True, norm_first=True)
        self.head = nn.TransformerEncoder(layer, head_layers, enable_nested_tensor=False) if head_layers > 0 else None
        self.type_emb = nn.Embedding(3, d)
        self.scorer = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.register_buffer(
            'temperature', torch.as_tensor([float(t) for t in (temperatures or (1.0, 1.0, 1.0))], dtype=torch.float32))
        self.temperature_by_options: Dict[str, float] = {
            str(k): float(v)
            for k, v in (temperature_by_options or {}).items()
        }

    def has_kind_temperatures(self) -> bool:
        return True

    def get_temperature(self, kind: int) -> float:
        """Per-kind temperature in swift kind order (noul/choice/score)"""
        return float(self.temperature[self.LAYA_QTYPE_OF_KIND[int(kind)]])

    def set_temperature(self, kind: int, value: float) -> None:
        """Overwrite one kind's temperature (swift kind order) and drop its stale option-count
        buckets, so the refit value wins over any loaded ``temperature_by_options`` entry."""
        kind = int(kind)
        self.temperature[self.LAYA_QTYPE_OF_KIND[kind]] = float(value)
        self._clear_buckets_for_kind(kind)

    def _clear_buckets_for_kind(self, kind: int) -> None:
        prefix = f'{KIND_NAMES[kind]}:'
        self.temperature_by_options = {k: v for k, v in self.temperature_by_options.items() if not k.startswith(prefix)}

    @staticmethod
    def _temp_bucket(n_options: int) -> str:
        if n_options <= 2:
            return '2'
        if n_options <= 5:
            return '3-5'
        if n_options <= 10:
            return '6-10'
        return '11+'

    def forward(  # noqa: C901
            self, hidden_states: torch.Tensor, lm_logits: Optional[torch.Tensor], meta: Dict[str,
                                                                                             Any]) -> ScoringOutput:
        n_options = [int(n) for n in meta['n_options']]
        kinds = [int(k) for k in meta.get('kinds') or []]
        counts = meta.get('counts')
        device = hidden_states.device
        counts_t = torch.as_tensor([int(c) for c in counts], dtype=torch.long, device=device) if counts else None
        total_q = len(n_options)
        batch, padded_len, _ = hidden_states.shape
        if total_q == 0:
            max_opt = int(meta.get('max_opt') or 0)
            return ScoringOutput(
                logits=torch.zeros((0, max_opt), device=device, dtype=torch.float32),
                option_mask=torch.zeros((0, max_opt), dtype=torch.bool, device=device),
                kinds=torch.zeros((0, ), dtype=torch.long, device=device),
                counts=counts_t,
            )
        if batch != total_q:
            raise ValueError(f'LayaHead requires one question per row (batch={batch}, total_q={total_q}); '
                             'LayaTemplate fans records out into one row per question.')
        record_index = [int(r) for r in meta['record_index']]
        if record_index != list(range(total_q)):
            raise ValueError(f'LayaHead got record_index={record_index}, expected identity '
                             f'{list(range(total_q))} (one question per row).')
        markers = meta['laya_markers']  # per question, real-token-relative <mask> positions
        if len(markers) != total_q or any(len(m) != n for m, n in zip(markers, n_options)):
            raise ValueError(
                f'Laya meta mismatch: {len(markers)} marker lists vs {total_q} questions (n_options={n_options}).')

        left_padding = bool(meta.get('left_padding', False))
        seq_lens = [int(s) for s in (meta.get('seq_lens') or [padded_len] * batch)]

        h = hidden_states.float()
        qtype_ids = torch.as_tensor([self.LAYA_QTYPE_OF_KIND.get(k, 0) for k in kinds], device=device)
        h = h + self.type_emb(qtype_ids)[:, None, :]
        if self.head is not None:
            pad = torch.zeros((batch, padded_len), dtype=torch.bool, device=device)  # True = masked
            for b in range(batch):
                sl = min(seq_lens[b], padded_len)
                if left_padding:
                    pad[b, :padded_len - sl] = True
                else:
                    pad[b, sl:] = True
            for layer in self.head.layers:
                h = layer(h, src_key_padding_mask=pad)

        kmax = max(1, max(n_options))
        marker_pos = torch.zeros((total_q, kmax), dtype=torch.long, device=device)
        marker_mask = torch.zeros((total_q, kmax), dtype=torch.bool, device=device)
        for qi in range(total_q):
            offset = (padded_len - seq_lens[qi]) if left_padding else 0
            for j, m in enumerate(markers[qi]):
                pos = offset + int(m)
                if pos >= padded_len:
                    raise ValueError(f'Laya marker {m} (padded pos {pos}) out of range '
                                     f'(padded_len={padded_len}, left_padding={left_padding}).')
                marker_pos[qi, j] = pos
                marker_mask[qi, j] = True
        idx = marker_pos[:, :, None].expand(-1, -1, h.size(-1))
        m = torch.gather(h, 1, idx)
        logits = self.scorer(m).squeeze(-1).float()
        logits = logits.masked_fill(~marker_mask, -1e4)
        if not self.training:
            logits = self._calibrate(logits, kinds, n_options)
        return ScoringOutput(
            logits=logits,
            option_mask=marker_mask,
            kinds=torch.as_tensor(kinds, dtype=torch.long, device=device),
            counts=counts_t,
        )

    def _calibrate(self, logits: torch.Tensor, kinds: List[int], n_options: List[int]) -> torch.Tensor:
        temps = []
        for kind, n in zip(kinds, n_options):
            key = f'{KIND_NAMES[kind]}:{self._temp_bucket(n)}'
            fitted = self.temperature_by_options.get(key)
            if fitted is None:
                fitted = float(self.temperature[self.LAYA_QTYPE_OF_KIND[kind]])
            temps.append(float(fitted))
        t = torch.as_tensor(temps, device=logits.device, dtype=torch.float32)[:, None]
        return logits / t.clamp(min=1e-6)

    def extra_state_for_save(self) -> Dict[str, Any]:
        return {
            'hidden_size': int(self.scorer[0].normalized_shape[0]),
            'head_layers': 0 if self.head is None else len(self.head.layers),
            'dropout': self.dropout,
            'temperatures': self.temperature.detach().float().tolist(),
            'temperature_by_options': dict(self.temperature_by_options),
        }

    def _apply_calibration_meta(self, meta: Dict[str, Any]) -> None:
        temps = meta.get('temperatures', meta.get('temperature'))
        if isinstance(temps, (list, tuple)) and len(temps) == 3:
            self.temperature = torch.as_tensor([float(t) for t in temps], dtype=torch.float32)
        buckets = meta.get('temperature_by_options')
        if isinstance(buckets, dict):
            self.temperature_by_options = {str(k): float(v) for k, v in buckets.items()}

    @classmethod
    def _from_saved_meta(cls, meta: Dict[str, Any], model_dir: str, model=None, config=None, **kwargs) -> 'LayaHead':
        # Older checkpoints used the buffer name instead of the constructor argument.
        meta = dict(meta)
        if 'temperature' in meta:
            meta.setdefault('temperatures', meta.pop('temperature'))
        if not meta.get('hidden_size'):
            meta['hidden_size'] = int(
                getattr(config, 'hidden_size', 0) or getattr(getattr(model, 'config', None), 'hidden_size', 0))
        if not meta['hidden_size']:
            raise ValueError(f'LayaHead cannot resolve hidden_size from {model_dir!r} / config / model.')
        return cls(**meta)

    @classmethod
    def _from_factory(cls, model_dir: str, model=None, config=None) -> 'LayaHead':
        head_config: Dict[str, Any] = {}
        config_file = cls._locate(model_dir, 'rl_agent_config.json', 'LAYA_CONFIG')
        if config_file is None:
            for subdir in ('typed-decisions', 'multilingual'):
                candidate = os.path.join(model_dir, subdir, 'rl_agent_config.json')
                if os.path.exists(candidate):
                    config_file = candidate
                    break
        if config_file is None:
            raise FileNotFoundError(
                f'Laya rl_agent_config.json not found under {model_dir!r} (or its typed-decisions / '
                'multilingual subfolders). Set LAYA_CONFIG to its path.')
        with open(config_file, 'r') as f:
            head_config = json.load(f)
        hidden_size = int(
            getattr(config, 'hidden_size', None) or getattr(getattr(model, 'config', None), 'hidden_size', 0))
        if not hidden_size:
            raise ValueError(f'LayaHead cannot resolve hidden_size from config {config!r} / model {model!r}.')
        return cls(
            hidden_size=hidden_size,
            head_layers=int(head_config.get('head_layers', 2)),
            temperatures=head_config.get('temperature') or (1.0, 1.0, 1.0),
            temperature_by_options=head_config.get('temperature_by_options') or {},
        )


def _positive(value, field):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f'D3 {field} must be a positive finite number.')
    return float(value)


def validate_d3_config(config, tokenizer=None):
    expected = {
        'format_version': 1,
        'format_id': 'd3-code-readout-v1',
        'prompt': 'd3',
        'attention_mode': 'noncausal_full_attention',
        'pooling': 'last',
        'readout_dtype': 'float32',
    }
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f'D3 decision_config.{key}: expected {value!r}, got {config.get(key)!r}.')
    codes, ids = config.get('codes'), config.get('token_ids')
    if not isinstance(codes, list) or len(codes) != D3_NUM_CODES or any(not isinstance(c, str) or not c for c in codes):
        raise ValueError(f'D3 decision_config.codes must contain {D3_NUM_CODES} nonempty strings.')
    if len(set(codes)) != D3_NUM_CODES:
        raise ValueError('D3 answer codes must be unique.')
    if not isinstance(ids, list) or len(ids) != D3_NUM_CODES or any(type(i) is not int or i < 0 for i in ids):
        raise ValueError(f'D3 token_ids must contain {D3_NUM_CODES} nonnegative integers.')
    if len(set(ids)) != D3_NUM_CODES:
        raise ValueError('D3 answer token IDs must be unique.')
    _positive(config.get('temperature'), 'temperature')
    maximum = config.get('max_length')
    if maximum is not None and (type(maximum) is not int or maximum <= 0):
        raise ValueError('D3 max_length must be null or a positive integer.')
    if tokenizer is not None:
        prefix = tokenizer.apply_chat_template([{
            'role': 'user',
            'content': 'Choose an option.'
        }],
                                               tokenize=False,
                                               add_generation_prompt=True,
                                               enable_thinking=False)
        prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
        for code, token_id in zip(codes, ids):
            if (tokenizer.encode(code, add_special_tokens=False) != [token_id]
                    or tokenizer.encode(prefix + code, add_special_tokens=False) != prefix_ids + [token_id]):
                raise ValueError(f'D3 tokenizer does not match answer code {code!r} / token {token_id}.')
    return config


def load_d3_config(model_dir, tokenizer=None):
    path = os.path.join(model_dir, 'decision_config.json')
    with open(path, encoding='utf-8') as handle:
        config = json.load(handle)
    if not isinstance(config, dict):
        raise ValueError(f'{path} must contain a D3 configuration object.')
    return validate_d3_config(config, tokenizer)


def validate_d3_weights(model_dir, hidden_size):
    """Inspect headers before the backbone is allocated; never allow a missing random readout."""
    from safetensors import safe_open
    with safe_open(os.path.join(model_dir, 'readout.safetensors'), framework='pt', device='cpu') as handle:
        if list(handle.keys()) != ['weight']:
            raise ValueError('D3 readout.safetensors must contain only weight.')
        tensor = handle.get_slice('weight')
        if tensor.get_shape() != [D3_NUM_CODES, hidden_size] or tensor.get_dtype() != 'F32':
            raise ValueError(f'D3 readout must be FP32 [{D3_NUM_CODES}, {hidden_size}].')
    index = os.path.join(model_dir, 'model.safetensors.index.json')
    if os.path.isfile(index):
        with open(index, encoding='utf-8') as handle:
            weight_map = json.load(handle)['weight_map']
        if not weight_map or not any(k.startswith('language_model.') for k in weight_map):
            raise ValueError('D3 backbone index lacks language_model weights.')
        if any(not k.startswith(('language_model.', 'visual.')) for k in weight_map):
            raise ValueError('D3 backbone must use native language_model/visual keys without lm_head.')
        filenames = set(weight_map.values())
        for filename in filenames:
            if os.path.basename(filename) != filename or not os.path.isfile(os.path.join(model_dir, filename)):
                raise FileNotFoundError(f'D3 missing or invalid backbone shard: {filename!r}.')
    else:
        weight_map = None
        filenames = {'model.safetensors'}
    shapes = {}
    for filename in filenames:
        with safe_open(os.path.join(model_dir, filename), framework='pt', device='cpu') as handle:
            for key in handle.keys():
                if key in shapes or not key.startswith(('language_model.', 'visual.')):
                    raise ValueError(f'D3 unexpected or duplicate backbone tensor: {key}.')
                if weight_map is not None and weight_map.get(key) != filename:
                    raise ValueError(f'D3 backbone index does not match shard tensor {key}.')
                shapes[key] = handle.get_slice(key).get_shape()
    if weight_map is not None and set(weight_map) != set(shapes):
        raise ValueError('D3 backbone index references missing tensors.')
    if not any(key.startswith('language_model.') for key in shapes):
        raise ValueError('D3 backbone lacks language_model tensors.')
    return shapes


class D3ReadoutHead(ScoringHead):
    """D3 inline readout: a FIXED 255 x hidden FP32 matrix projected from the last hidden state
    of the native Qwen3_5 release backbone (left padding; one question per sequence)."""

    needs_output_embeddings = False
    needs_lm_logits = False
    keep_fp32 = True
    head_type = 'd3'
    factory_artifacts = (('readout.safetensors', '', None), ('decision_config.json', '', None))

    def __init__(self,
                 hidden_size: int,
                 decision_config: Dict[str, Any],
                 head_temperature: float = 1.,
                 temperatures: Optional[Dict[str, float]] = None) -> None:
        super().__init__()
        self.decision_config = validate_d3_config(dict(decision_config))
        self.readout = nn.Linear(hidden_size, D3_NUM_CODES, bias=False, dtype=torch.float32)
        self.temperature = _positive(decision_config['temperature'], 'temperature')
        self.register_buffer('head_temperature', torch.tensor(1., dtype=torch.float32), persistent=False)
        self.register_buffer('temperatures', torch.ones(3, dtype=torch.float32), persistent=False)
        self._apply_calibration_meta({
            'head_temperature': head_temperature,
            'temperatures': temperatures or dict.fromkeys(KIND_NAMES, 1.),
        })

    def forward(self, hidden_states: torch.Tensor, lm_logits: Optional[torch.Tensor], meta: Dict[str,
                                                                                                 Any]) -> ScoringOutput:
        if not meta.get('left_padding', False):
            raise ValueError('D3 readout requires left padding metadata.')
        n_options = meta['n_options']
        batch, width = hidden_states.shape[:2]
        if (len(n_options) != batch or meta['record_index'] != list(range(batch)) or meta['counts'] != [1] * batch):
            raise ValueError('D3 requires exactly one question per sequence.')
        lengths = meta['seq_lens']
        if (len(lengths) != batch or any(not 0 < n <= width for n in lengths)
                or any(not 1 <= n <= D3_NUM_CODES for n in n_options)):
            raise ValueError('D3 invalid sequence length or option count.')
        if self.readout.weight.dtype != torch.float32:
            raise ValueError('D3 readout weights must remain FP32; do not cast the entire model.')
        kinds = torch.as_tensor(meta['kinds'], dtype=torch.long, device=hidden_states.device)
        # keep_fp32 only protects storage; autocast must also be disabled for the projection.
        with torch.autocast(device_type=hidden_states.device.type, enabled=False):
            code_logits = self.readout(hidden_states[:, -1].float())
            global_temperature = self.head_temperature.to(hidden_states.device)
            calibration = global_temperature * self.temperatures.to(hidden_states.device)[kinds]
            code_logits = code_logits / self.temperature / calibration[:, None]
        logits, mask = pad_option_logits([row[:n] for row, n in zip(code_logits, n_options)])
        return ScoringOutput(
            logits=logits,
            option_mask=mask,
            kinds=kinds,
            counts=torch.ones(batch, dtype=torch.long, device=hidden_states.device))

    def extra_state_for_save(self) -> Dict[str, Any]:
        return {
            'hidden_size': self.readout.in_features,
            'decision_config': self.decision_config,
            'head_temperature': float(self.head_temperature),
            'temperatures': {
                kind: float(self.temperatures[i])
                for i, kind in enumerate(KIND_NAMES)
            },
        }

    def _apply_calibration_meta(self, meta: Dict[str, Any]) -> None:
        temperature = _positive(meta['head_temperature'], 'head_temperature')
        temps = meta['temperatures']
        if set(temps) != set(KIND_NAMES):
            raise ValueError('D3 checkpoint requires temperatures for noul, choice and score.')
        values = [_positive(temps[k], f'temperatures.{k}') for k in KIND_NAMES]
        self.head_temperature.fill_(temperature)
        self.temperatures.copy_(self.temperatures.new_tensor(values))

    @classmethod
    def _from_factory(cls, model_dir: str, model=None, config=None, **kwargs) -> 'D3ReadoutHead':
        from safetensors.torch import load_file

        # The factory artifacts ride at the top level of the release directory and under
        # HEAD_EXPORT_SUBDIR in a deployment export; _locate resolves both layouts.
        weights_file = cls._locate(model_dir, 'readout.safetensors', '')
        config_file = cls._locate(model_dir, 'decision_config.json', '')
        if weights_file is None:
            raise FileNotFoundError(f'D3 readout.safetensors not found under {model_dir!r}.')
        if config_file is None:
            raise FileNotFoundError(f'D3 decision_config.json not found under {model_dir!r}.')
        hidden_size = config.text_config.hidden_size
        head = cls(hidden_size, load_d3_config(os.path.dirname(config_file)))
        head.readout.load_state_dict(load_file(weights_file), strict=True)
        return head
