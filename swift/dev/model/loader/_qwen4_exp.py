# Copyright (c) ModelScope Contributors. All rights reserved.
import inspect
import json
import os
import re
import torch
from contextvars import ContextVar
from functools import wraps
from importlib import import_module
from torch import nn
from transformers import PreTrainedModel
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from twinkle.model.host_embedding import HostEmbedding as _HostEmbeddingProxy
from types import MethodType
from typing import Dict, List, Optional, Tuple

from swift.dev.utils import get_env_args, get_logger

logger = get_logger()
_QWEN4_EXP_PLE_INPUT_IDS = ContextVar('qwen4_exp_ple_input_ids', default=None)
_SAFETENSORS_DTYPES = {torch.bfloat16: 'BF16', torch.float16: 'F16', torch.float32: 'F32', torch.float64: 'F64'}


class _ShardedHostEmbeddingProxy(_HostEmbeddingProxy):
    """Zero-copy mmap-backed sharded host embedding for Qwen4 PLE (`ngram_embedding.shard_{0..K-1}.weight`)."""

    def __init__(self, shards: List[torch.Tensor]):
        if not shards:
            raise ValueError('shards must be non-empty.')
        if any(s.ndim != 2 or s.is_meta for s in shards):
            raise ValueError('shards must be materialized 2D tensors.')
        embed_dim, dtype = int(shards[0].shape[1]), shards[0].dtype
        if any(int(s.shape[1]) != embed_dim or s.dtype != dtype for s in shards):
            raise ValueError('all shards must share the same embedding dim and dtype.')
        super().__init__(nn.Embedding(1, embed_dim, dtype=dtype, device='cpu').requires_grad_(False))
        rows = [int(s.shape[0]) for s in shards]
        cum = [0]
        for r in rows:
            cum.append(cum[-1] + r)
        object.__setattr__(self, '_shards', tuple(shards))
        object.__setattr__(self, '_num_embeddings', cum[-1])
        object.__setattr__(self, '_embed_dim', embed_dim)
        object.__setattr__(self, '_dtype', dtype)
        object.__setattr__(self, '_uniform_rows', rows[0] if all(r == rows[0] for r in rows) else None)
        object.__setattr__(self, '_cum_rows_t', torch.tensor(cum, dtype=torch.long, device='cpu'))
        object.__setattr__(self, '_cum_rows', tuple(cum))
        object.__setattr__(self, '_sharded_staging', None)

    @property
    def weight(self) -> torch.Tensor:
        return self.materialize_full_weight()

    def materialize_full_weight(self) -> torch.Tensor:
        return self._shards[0] if len(self._shards) == 1 else torch.cat(self._shards, dim=0)

    def _staging_slice(self, n: int):
        buf, ev = self._sharded_staging or (None, None)
        if buf is None or buf.shape[0] < n:
            if ev is not None:
                ev.synchronize()
            buf = torch.empty(n, self._embed_dim, dtype=self._dtype, pin_memory=torch.cuda.is_available())
            ev = torch.cuda.Event() if buf.is_pinned() else None
            object.__setattr__(self, '_sharded_staging', (buf, ev))
        return buf[:n], ev

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        flat = input_ids.detach().to('cpu', copy=False).reshape(-1).long()
        n = flat.numel()
        if n == 0:
            return torch.empty((*input_ids.shape, self._embed_dim), dtype=self._dtype, device=input_ids.device)
        use_cuda = input_ids.device.type == 'cuda'
        out_buf, ev = self._staging_slice(n) if use_cuda else (torch.empty(
            (n, self._embed_dim), dtype=self._dtype, device='cpu'), None)
        if ev is not None:
            ev.synchronize()

        if len(self._shards) == 1:
            torch.index_select(self._shards[0], 0, flat, out=out_buf)
        else:
            sh_id = (
                torch.div(flat, self._uniform_rows, rounding_mode='floor')
                if self._uniform_rows is not None else torch.searchsorted(self._cum_rows_t[1:], flat, right=True))
            order = torch.argsort(sh_id)
            counts = torch.bincount(sh_id.index_select(0, order), minlength=len(self._shards)).tolist()
            cur = 0
            for idx, count in enumerate(counts):
                if count:
                    pos = order[cur:cur + count]
                    out_buf.index_copy_(
                        0, pos, self._shards[idx].index_select(0,
                                                               flat.index_select(0, pos) - self._cum_rows[idx]))
                    cur += count

        if use_cuda:
            rows = out_buf.to(input_ids.device, non_blocking=ev is not None)
            if ev is not None:
                ev.record()
            return rows.view(*input_ids.shape, self._embed_dim)
        return out_buf.view(*input_ids.shape, self._embed_dim)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys,
                              error_msgs):
        key = prefix + 'weight'
        if key in state_dict:
            weight = state_dict.pop(key)
            if tuple(weight.shape) != (self._num_embeddings, self._embed_dim) or weight.dtype != self._dtype:
                error_msgs.append(f'{key}: host embedding checkpoint shape or dtype does not match.')
            else:
                full_w = weight.detach().to('cpu').contiguous()
                n_rows = int(full_w.shape[0])
                object.__setattr__(self, '_shards', (full_w, ))
                object.__setattr__(self, '_num_embeddings', n_rows)
                object.__setattr__(self, '_uniform_rows', n_rows)
                object.__setattr__(self, '_cum_rows_t', torch.tensor([0, n_rows], dtype=torch.long, device='cpu'))
                object.__setattr__(self, '_cum_rows', (0, n_rows))
        nn.Module._load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys,
                                        error_msgs)


def _open_qwen4_exp_ple_shards_from_checkpoint(
    model_dir: Optional[str],
    module_prefix: str,
    expected_shape: Tuple[int, int],
    expected_dtype: torch.dtype,
) -> Optional[List[torch.Tensor]]:
    """Map `ngram_embedding` shards directly from `model_dir` safetensors without exporting a duplicate cache."""
    expected_st = _SAFETENSORS_DTYPES.get(expected_dtype)
    if not model_dir or not os.path.isdir(model_dir) or expected_st is None:
        return None
    from safetensors import safe_open

    real_dir = os.path.realpath(model_dir)
    index_path = os.path.join(model_dir, 'model.safetensors.index.json')
    single_path = os.path.join(model_dir, 'model.safetensors')
    direct_key = f'{module_prefix}.weight'
    shard_re = re.compile(rf'^{re.escape(module_prefix)}\.shard_(\d+)\.weight$')
    try:
        if os.path.isfile(index_path):
            with open(index_path, encoding='utf-8') as f:
                wmap = json.load(f).get('weight_map', {})
            key_to_file = {k: v for k, v in wmap.items() if k == direct_key or shard_re.match(k)}
        elif os.path.isfile(single_path):
            with safe_open(single_path, framework='pt', device='cpu') as f:
                key_to_file = {k: 'model.safetensors' for k in f.keys() if k == direct_key or shard_re.match(k)}
        else:
            return None
        if not key_to_file:
            return None

        if direct_key in key_to_file:
            ordered = [direct_key]
        else:
            indexed = {int(m.group(1)): k for k in key_to_file if (m := shard_re.match(k)) is not None}
            if sorted(indexed) != list(range(len(indexed))):
                return None
            ordered = [indexed[i] for i in range(len(indexed))]

        by_file: Dict[str, List[Tuple[int, str]]] = {}
        for pos, key in enumerate(ordered):
            full_path = os.path.realpath(os.path.join(model_dir, key_to_file[key]))
            if os.path.commonpath([real_dir, full_path]) != real_dir or not os.path.isfile(full_path):
                return None
            by_file.setdefault(full_path, []).append((pos, key))

        shards: List[Optional[torch.Tensor]] = [None] * len(ordered)
        total_rows = 0
        for full_path, entries in by_file.items():
            with safe_open(full_path, framework='pt', device='cpu') as f:
                for pos, key in entries:
                    sl = f.get_slice(key)
                    shape = tuple(sl.get_shape())
                    if len(shape) != 2 or shape[1] != expected_shape[1] or sl.get_dtype() != expected_st:
                        return None
                    total_rows += shape[0]
                    shards[pos] = f.get_tensor(key)
        return [s for s in shards
                if s is not None] if total_rows == expected_shape[0] and all(s is not None for s in shards) else None
    except Exception as exc:
        logger.debug(f'Direct Qwen4 PLE shard mmap unavailable in {model_dir}: {exc}')
        return None


def _qwen4_exp_ple_ngram_cache_path(model_dir: str) -> str:
    import hashlib
    from modelscope.hub.utils.utils import get_cache_dir

    model_key = hashlib.sha256(os.path.realpath(model_dir).encode()).hexdigest()
    return os.path.join(get_cache_dir(), 'ms_swift', 'ple', model_key, 'ple_ngram_embedding.safetensors')


def _iter_qwen4_exp_ple_ngram_modules(model: PreTrainedModel):
    language_model = getattr(getattr(model, 'model', None), 'language_model', None)
    if language_model is None or not hasattr(language_model, 'layers'):
        return
    for layer in language_model.layers:
        ple = getattr(layer, 'ple', None)
        if ple is None:
            continue
        ngram_mod = getattr(getattr(ple, 'ple_embedding', None), 'ngram_embedding', None)
        if isinstance(ngram_mod, nn.Embedding):
            yield ple, ngram_mod


def _qwen4_exp_ple_ngram_source_fingerprint(model_dir: str) -> str:
    import hashlib
    import json

    # The cache is derived from this checkpoint; track source metadata without
    # rereading the full (~96 GiB) PLE shards on every launch.
    manifest = {}
    index_path = os.path.join(model_dir, 'model.safetensors.index.json')
    for name in ('config.json', 'model.safetensors.index.json'):
        path = os.path.join(model_dir, name)
        if os.path.isfile(path):
            with open(path, 'rb') as f:
                manifest[name] = hashlib.sha256(f.read()).hexdigest()
    if os.path.isfile(index_path):
        with open(index_path) as f:
            weight_map = json.load(f)['weight_map']
        shards = {filename for name, filename in weight_map.items() if '.ngram_embedding.' in name}
    else:
        shards = {'model.safetensors'}
    for name in sorted(shards):
        stat = os.stat(os.path.join(model_dir, name))
        manifest[name] = (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def _qwen4_exp_single_ngram_module(model: PreTrainedModel):
    pairs = list(_iter_qwen4_exp_ple_ngram_modules(model))
    if len(pairs) > 1:
        raise ValueError('Qwen4Exp currently supports at most one PLE n-gram embedding table.')
    return pairs[0][1] if pairs else None


def _check_qwen4_exp_ple_ngram_cache(cache_path: str, fingerprint: str, expected_weight: torch.Tensor) -> None:
    """Validate from the safetensors header alone; the payload is not read."""
    from safetensors import safe_open

    with safe_open(cache_path, framework='pt', device='cpu') as f:
        if (f.metadata() or {}).get('source_fingerprint') != fingerprint:
            raise ValueError('Qwen4Exp PLE cache does not match the source checkpoint.')
        weight_slice = f.get_slice('weight')
        shape = tuple(weight_slice.get_shape())
        dtype = weight_slice.get_dtype()
    expected_dtype = {
        torch.bfloat16: 'BF16',
        torch.float16: 'F16',
        torch.float32: 'F32',
        torch.float64: 'F64',
    }.get(expected_weight.dtype)
    if shape != tuple(expected_weight.shape) or (expected_dtype is not None and dtype != expected_dtype):
        raise ValueError('Qwen4Exp PLE cache shape or dtype does not match the model.')


def _export_qwen4_exp_ple_ngram_cache(model: PreTrainedModel, cache_path: str, model_dir: str) -> None:
    import tempfile
    from safetensors import SafetensorError
    from safetensors.torch import save_file

    module = _qwen4_exp_single_ngram_module(model)
    if module is None:
        return
    weight = module.weight
    if weight.is_meta:
        raise ValueError('Cannot export a Qwen4Exp PLE cache from a meta tensor.')
    fingerprint = _qwen4_exp_ple_ngram_source_fingerprint(model_dir)
    if os.path.isfile(cache_path):
        try:
            _check_qwen4_exp_ple_ngram_cache(cache_path, fingerprint, weight)
            return
        except (OSError, ValueError, SafetensorError) as exc:
            logger.warning(f'Rebuilding invalid Qwen4Exp PLE cache: {exc}')
    cache_dir = os.path.dirname(os.path.abspath(cache_path))
    os.makedirs(cache_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix='.ple_ngram_', suffix='.safetensors', dir=cache_dir)
    os.close(fd)
    try:
        save_file({'weight': weight.detach().cpu().contiguous()},
                  tmp_path,
                  metadata={'source_fingerprint': fingerprint})
        _check_qwen4_exp_ple_ngram_cache(tmp_path, fingerprint, weight)
        os.replace(tmp_path, cache_path)
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
    logger.info(f'Exported Qwen4Exp PLE n-gram cache to {cache_path}')


def _load_qwen4_exp_ple_ngram_from_cache(model: PreTrainedModel, cache_path: str, model_dir: str) -> None:
    from safetensors import safe_open

    module = _qwen4_exp_single_ngram_module(model)
    if module is None:
        return
    fingerprint = _qwen4_exp_ple_ngram_source_fingerprint(model_dir)
    _check_qwen4_exp_ple_ngram_cache(cache_path, fingerprint, module.weight)
    with safe_open(cache_path, framework='pt', device='cpu') as f:
        weight = f.get_tensor('weight')
    module.weight = nn.Parameter(weight, requires_grad=module.weight.requires_grad)
    logger.info(f'Loaded Qwen4Exp PLE n-gram embedding from cache: {cache_path}')


def _parse_qwen4_exp_ple_cpu_offload() -> bool:
    """Offload the Engram/PLE table to host memory; on by default.

    A host-resident table cannot receive gradients, so offloading freezes it -- including
    under full fine-tuning. Set `NGRAM_EMBEDDING_CPU_OFFLOAD=0` to keep the table trainable.
    """
    if 'NGRAM_EMBEDDING_CPU_OFFLOAD' in os.environ:
        return get_env_args('NGRAM_EMBEDDING_CPU_OFFLOAD', bool, True)
    if 'PLE_CPU_OFFLOAD' in os.environ:
        logger.warning_once('`PLE_CPU_OFFLOAD` is deprecated; use `NGRAM_EMBEDDING_CPU_OFFLOAD`.')
        return get_env_args('PLE_CPU_OFFLOAD', bool, True)
    return True


def _pin_qwen4_exp_ple_ngram_on_host(
    model: PreTrainedModel,
    model_dir: Optional[str] = None,
    allow_meta: bool = False,
    distributed: bool = False,
) -> bool:
    """Move PLE tables to host memory so no sharder splits or all-gathers them.

    On by default; `NGRAM_EMBEDDING_CPU_OFFLOAD=0` keeps the table on the accelerator.
    """
    offload = _parse_qwen4_exp_ple_cpu_offload()

    weight_to_name = {id(p): n for n, p in model.named_parameters()}
    module_to_prefix = {id(m): n for n, m in model.named_modules()}
    candidates = []
    kept = 0
    for ple, ngram_mod in _iter_qwen4_exp_ple_ngram_modules(model):
        weight = ngram_mod.weight
        if not offload:
            kept += 1
            continue
        if weight.device.type == 'meta' and not allow_meta:
            # A structure-only (dummy) model has no storage to move.
            continue
        if weight.dim() != 2:
            # Already flattened by a partitioner (e.g. DeepSpeed zero.Init).
            logger.warning('Skipping PLE host offload: the n-gram table was flattened by the partitioner.')
            continue
        direct = _open_qwen4_exp_ple_shards_from_checkpoint(model_dir, module_to_prefix.get(id(ngram_mod), ''),
                                                            tuple(weight.shape), weight.dtype)
        candidates.append((ple, ngram_mod, direct))

    if allow_meta:
        local_ok = bool(candidates) and all(direct is not None for _, _, direct in candidates)
        if distributed:
            from twinkle.utils import framework_util

            all_ok = all(framework_util.all_gather_object(local_ok))
        else:
            all_ok = local_ok
        if not all_ok:
            # Keep every rank's original nn.Embedding untouched so distributed cache fallback stays in lockstep.
            return False

    offloaded_names = set()
    pinned = 0
    pinned_direct = 0
    for ple, ngram_mod, direct in candidates:
        weight = ngram_mod.weight
        if weight.device.type == 'meta' and direct is None:
            continue
        name = weight_to_name.get(id(weight))
        if name is not None:
            offloaded_names.add(name)
        if weight.requires_grad:
            weight.requires_grad_(False)
            logger.warning('NGRAM_EMBEDDING_CPU_OFFLOAD: the PLE n-gram table is offloaded to host CPU '
                           'and frozen, so it will not be trained.')
        if direct is not None and len(direct) > 1:
            ple.ple_embedding.ngram_embedding = _ShardedHostEmbeddingProxy(direct)
            pinned_direct += 1
        elif direct is not None and len(direct) == 1:
            ngram_mod.weight = nn.Parameter(direct[0], requires_grad=False)
            ple.ple_embedding.ngram_embedding = _HostEmbeddingProxy(ngram_mod)
            pinned_direct += 1
        else:
            if weight.device.type != 'cpu':
                ngram_mod.to('cpu')
            ple.ple_embedding.ngram_embedding = _HostEmbeddingProxy(ngram_mod)
        pinned += 1

    used_direct_shards = pinned > 0 and pinned_direct == pinned
    if offloaded_names:
        # Record the exact param names removed from the module tree so a later optimizer rebind
        # (full-param GRPO builds the optimizer before this offload runs) drops them instead of failing.
        prev = getattr(model, '_swift_host_offloaded_params', set())
        model._swift_host_offloaded_params = set(prev) | offloaded_names
    if pinned:
        mode = 'zero-copy checkpoint shards' if used_direct_shards else 'host CPU'
        logger.info(f'Pinned Qwen4Exp PLE n-gram embedding(s) on {mode} and excluded them from the '
                    'optimizer/sharding.')
    if kept:
        logger.info('NGRAM_EMBEDDING_CPU_OFFLOAD is disabled: the PLE n-gram table stays on the accelerator.')
    return used_direct_shards


def _is_unpadded_qsa_cumulative_mask(attention_mask: Optional[torch.Tensor], seq_len: int) -> bool:
    if attention_mask is None:
        return True
    if not torch.is_tensor(attention_mask) or attention_mask.ndim != 2 or attention_mask.shape[1] != seq_len + 1:
        return False
    if attention_mask.dtype not in (torch.int32, torch.int64):
        return False
    return bool(((attention_mask[:, 0] == 0) & (attention_mask[:, -1] == seq_len)).all()
                and (attention_mask.diff(dim=1) == 1).all())


def _resolve_sp_context(module: nn.Module):
    try:
        from twinkle.model.transformers.strategy.sequence_parallel import _attention_context
    except ImportError:
        return None
    return _attention_context(module)


def _is_unpadded_contiguous_position_ids(pos_ids: Optional[torch.Tensor], seq_len: int) -> bool:
    if pos_ids is None:
        return True
    if not torch.is_tensor(pos_ids):
        return False
    if pos_ids.ndim == 3:
        pos_ids = pos_ids[0]
    if pos_ids.ndim != 2 or pos_ids.shape[1] != seq_len:
        return False
    expected = torch.arange(seq_len, device=pos_ids.device, dtype=pos_ids.dtype).unsqueeze(0)
    return bool((pos_ids == expected).all())


def _is_unpadded_sp_sequence(sp, global_seq_len: int) -> bool:
    extra = getattr(sp, 'extra_kwargs', None) or {}
    if extra.get('padding_free', False):
        return False
    sp_mask = extra.get('attention_mask')
    pos_ids = getattr(sp, 'real_position_ids', None)
    if sp_mask is None and pos_ids is None:
        return False
    if sp_mask is not None:
        if not torch.is_tensor(sp_mask) or sp_mask.ndim != 2 or sp_mask.shape[1] != global_seq_len:
            return False
        if not bool((sp_mask != 0).all()):
            return False
    if pos_ids is not None and not _is_unpadded_contiguous_position_ids(pos_ids, global_seq_len):
        return False
    return True


def _patch_qwen4_attn_cls(attn_cls: type, rotary_fn) -> None:
    if getattr(attn_cls, '_swift_fast_qsa_patched', False):
        return
    orig_forward = attn_cls.forward

    @wraps(orig_forward)
    def _fast_qsa_forward(self,
                          hidden_states: torch.Tensor,
                          position_embeddings,
                          attention_mask=None,
                          cache=None,
                          **kwargs):
        attn_impl = getattr(self.config, '_attn_implementation', None)
        can_check_fast = (
            get_env_args('SWIFT_QWEN4_FAST_QSA', bool, True)
            and attn_impl in ('sdpa', 'flash_attention_2', 'flash_attention_3') and cache is None
            and kwargs.get('past_key_values') is None and hidden_states.ndim == 3
            and not kwargs.get('output_attentions', False) and kwargs.get('cu_seq_lens_q') is None
            and kwargs.get('cu_seq_lens_k') is None and kwargs.get('seq_idx') is None)
        attn_fn = ALL_ATTENTION_FUNCTIONS.get(attn_impl) if can_check_fast else None
        sp = _resolve_sp_context(self) if attn_fn is not None else None
        sp_size = int(getattr(sp, 'seq_world_size', None) or getattr(sp, 'world_size', 1) or 1) if sp is not None else 1
        global_seq_len = hidden_states.shape[1] * sp_size if can_check_fast else 0
        if (attn_fn is not None and 1 <= global_seq_len <= self.indexer.token_budget
                and (_is_unpadded_sp_sequence(sp, global_seq_len) if sp_size > 1 else
                     (_is_unpadded_qsa_cumulative_mask(attention_mask, hidden_states.shape[1])
                      and _is_unpadded_contiguous_position_ids(kwargs.get('position_ids'), hidden_states.shape[1])))):
            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, self.head_dim)
            q_states, gate = torch.chunk(
                self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2), 2, dim=-1)
            q_states = self.q_norm(q_states.view(hidden_shape)).transpose(1, 2)
            k_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
            v_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            q_states, k_states = rotary_fn(q_states, k_states, *position_embeddings)
            attn_out, attn_weights = attn_fn(
                self,
                q_states,
                k_states,
                v_states,
                None,
                dropout=0.0 if not self.training else self.attention_dropout,
                scaling=self.scaling,
                **kwargs,
            )
            attn_out = attn_out.reshape(*input_shape, -1).contiguous()
            return self.o_proj(attn_out * torch.sigmoid(gate.reshape(*input_shape, -1))), attn_weights
        return orig_forward(
            self,
            hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            cache=cache,
            **kwargs)

    attn_cls.forward = _fast_qsa_forward
    attn_cls._swift_fast_qsa_patched = True


def _patch_qwen4_exp_fast_qsa_attention() -> None:
    """Bypass QSA indexer & 4D mask with causal Flash-GQA SDPA when unpadded `S <= token_budget`."""
    for mod_name, cls_name in (('transformers.models.qwen4_exp.modeling_qwen4_exp', 'Qwen4ExpTextAttention'),
                               ('transformers.models.qwen4_moe.modeling_qwen4_moe', 'Qwen4MoeTextAttention')):
        try:
            mod = import_module(mod_name)
            _patch_qwen4_attn_cls(getattr(mod, cls_name), getattr(mod, 'apply_rotary_pos_emb'))
        except (ImportError, AttributeError):
            continue


def _patch_qwen4_exp_ple_input_ids(model) -> None:
    """Supply PLE ids for precomputed multimodal embeddings without reverse lookup."""
    if not getattr(model.config.text_config, 'ple_layer_ids', None):
        return
    core = model.model
    if getattr(core, '_swift_ple_input_ids_patched', False):
        return
    forward = core.forward
    if 'ple_input_ids' in inspect.signature(forward).parameters:
        return
    language_model = core.language_model
    # Scope the ids to one forward, including nested calls and exception cleanup.
    # Do not store batch tensors on the model or change Transformers globally.

    @wraps(getattr(language_model.reverse_embedding, '__func__', language_model.reverse_embedding))
    def _reverse_embedding(self, inputs_embeds):
        context = _QWEN4_EXP_PLE_INPUT_IDS.get()
        if context is not None and context[0] is self and context[1] is not None:
            return context[1]
        return self._swift_reverse_embedding(inputs_embeds)

    @wraps(getattr(forward, '__func__', forward))
    def _forward(self, *args, ple_input_ids=None, **kwargs):
        inputs_embeds = kwargs.get('inputs_embeds')
        if ple_input_ids is not None and inputs_embeds is not None:
            if ple_input_ids.shape != inputs_embeds.shape[:2]:
                raise ValueError('ple_input_ids must match the batch and sequence dimensions of inputs_embeds.')
        token = _QWEN4_EXP_PLE_INPUT_IDS.set((self.language_model, ple_input_ids))
        try:
            return self._swift_ple_forward(*args, **kwargs)
        finally:
            _QWEN4_EXP_PLE_INPUT_IDS.reset(token)

    language_model._swift_reverse_embedding = language_model.reverse_embedding
    language_model.reverse_embedding = MethodType(_reverse_embedding, language_model)
    core._swift_ple_forward = forward
    core.forward = MethodType(_forward, core)
    core._swift_ple_input_ids_patched = True
