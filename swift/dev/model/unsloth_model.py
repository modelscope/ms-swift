# Copyright (c) ModelScope Contributors. All rights reserved.
"""Unsloth-backed model: single process or DDP only (TP / FSDP rank0-broadcast init are rejected);
beware unsloth's ``for_inference`` resets ``UNSLOTH_RETURN_LOGITS`` to 0, breaking twinkle's Loss objects."""

from __future__ import annotations

import dataclasses
import inspect
import os
from twinkle.model.transformers.transformers import TransformersModel as TwinkleTransformersModel
from twinkle.model.transformers.transformers import _default_adapter_name
from twinkle.patch import apply_context
from twinkle.utils import get_logger
from typing import Any, Dict, Optional
from unittest.mock import patch

from swift.dev.patch import UnslothDistributedFunctionPatch

logger = get_logger()

# Module that owns the ``get_peft_model`` symbol ``_patch_adapter`` calls.
_TWINKLE_TRANSFORMERS_MODULE = 'twinkle.model.transformers.transformers'

# unsloth's get_peft_model installs the adapter under peft's default name; twinkle keys its
# bookkeeping off the requested name, so any other name would leave the two disagreeing.
_PEFT_DEFAULT_ADAPTER_NAME = 'default'

# Set before the first unsloth import (read at import/patch time). UNSLOTH_RETURN_LOGITS is forced:
# unsloth otherwise fuses the CE loss and returns logits=None, which twinkle's Loss objects need.
_UNSLOTH_ENV = {
    'UNSLOTH_RETURN_LOGITS': '1',
    'UNSLOTH_DISABLE_STATISTICS': '1',
    'UNSLOTH_IS_PRESENT': '1',
}

# Load kwargs that mean "the parameters are sharded", which unsloth cannot consume.
_SHARDED_LOAD_KEYS = ('tp_plan', 'tp_size', 'distributed_config', 'device_mesh')

# LoraConfig fields not forwarded to unsloth's get_peft_model: save-time bookkeeping, the live
# runtime_config, inference_mode (would disable training), and unsloth's variant-specific task_type.
_LORA_BOOKKEEPING_FIELDS = frozenset({
    'peft_type',
    'peft_version',
    'base_model_name_or_path',
    'revision',
    'auto_mapping',
    'inference_mode',
    'runtime_config',
    'task_type',
})


def _accepted_params(fn) -> frozenset:
    """The keyword names ``fn`` declares, excluding ``*args`` / ``**kwargs``.

    Only use on entry points with a real signature (the ``from_pretrained`` variants); a
    ``*args, **kwargs`` wrapper reports almost nothing.
    """
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return frozenset()
    return frozenset(name for name, p in params.items() if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY))


def _unsloth_lora_kwargs(config,
                         max_seq_length: int,
                         use_gradient_checkpointing: Any = 'unsloth',
                         extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """peft ``LoraConfig`` -> ``get_peft_model`` kwargs for unsloth.

    Every set LoRA field is forwarded: unsloth filters its ``**kwargs`` through
    ``inspect.signature(LoraConfig)``, so undeclared fields (``use_dora``, ``trainable_token_indices``,
    ``target_parameters``) land correctly. ``target_modules`` passes through untouched --
    ``'all-linear'`` is unsloth's own shorthand with its own MoE detection; expanding it into a leaf
    list here would quietly narrow the run. Only non-LoRA tuner types are rejected.
    """
    peft_type = getattr(config, 'peft_type', None)
    peft_type = str(getattr(peft_type, 'value', peft_type) or '').upper()
    if peft_type != 'LORA':
        raise NotImplementedError(f'unsloth implements plain LoRA only, got peft_type={peft_type or None!r} '
                                  f'(adalora / trainable_tokens / ...). Use tuner_backend="peft" for those.')

    kwargs: Dict[str, Any] = {}
    for field in dataclasses.fields(config):
        if field.name in _LORA_BOOKKEEPING_FIELDS:
            continue
        value = getattr(config, field.name, None)
        if value is not None:
            kwargs[field.name] = value

    if isinstance(kwargs.get('target_modules'), (set, frozenset)):
        # peft's __post_init__ turns a list into a set; sort for a deterministic layer order.
        kwargs['target_modules'] = sorted(kwargs['target_modules'])

    # unsloth's offloaded checkpointing replaces the HF enable done at construction; False keeps
    # checkpointing off for callers that asked for that.
    kwargs['use_gradient_checkpointing'] = use_gradient_checkpointing
    kwargs['max_seq_length'] = max_seq_length
    # unsloth-only LoRA knobs (finetune_vision_layers, finetune_last_n_layers, qat_scheme, ...) have
    # no LoraConfig equivalent, so they arrive separately and win over anything derived above.
    kwargs.update(extra or {})
    return kwargs


class _UnslothLoader:
    """A ``model_cls`` stand-in whose ``from_pretrained`` routes construction through unsloth,
    reusing the entire parent ``__init__`` and swapping just the construction call."""

    def __init__(self, owner: 'UnslothModel') -> None:
        self._owner = owner

    def from_pretrained(self, model_id: str, config=None, **load_kwargs):
        # ``config`` is dropped on purpose: unsloth reads the checkpoint's own config and rebuilds the
        # module graph around it, so an externally built PretrainedConfig has nowhere to go.
        return self._owner._load_unsloth_model(model_id, **load_kwargs)


class UnslothModel(TwinkleTransformersModel):
    """A ``TransformersModel`` whose weights and LoRA come from unsloth.

    Args:
        model_id: Checkpoint id or path. Required -- unsloth has no from-config path.
        max_seq_length: Sequence length unsloth compiles its kernels and RoPE cache for. It is also
            forwarded to ``get_peft_model``; 2048 is unsloth's own default.
        full_finetuning: Train all weights instead of LoRA (unsloth still patches the kernels).
        load_in_4bit / load_in_8bit / load_in_16bit: bnb quantization of the base model. 4bit + LoRA
            == QLoRA.
        variant: unsloth entry class name, e.g. ``'FastModel'``, ``'FastLanguageModel'``,
            ``'FastVisionModel'``, ``'FastTextModel'``. Defaults to the is_multimodal / is_moe
            dispatch below.
        is_multimodal / is_moe: Pick the default variant when ``variant`` is not given.
        use_gradient_checkpointing: ``'unsloth'`` is unsloth's offloaded implementation; ``False``
            turns checkpointing off for callers that asked for that. Passed to both
            ``from_pretrained`` (it matters for full finetuning, where no LoRA call follows) and
            ``get_peft_model``.
        offload_embedding / unsloth_tiled_mlp / float32_mixed_precision / qat_scheme: unsloth's
            memory and quantization-aware-training knobs, forwarded when the chosen variant declares
            them.
        unsloth_kwargs: Forwarded to ``from_pretrained`` after the same signature filter -- the way to
            reach the rest of unsloth's surface (``fast_inference`` + ``gpu_memory_utilization`` +
            ``max_lora_rank`` for its built-in vLLM, ``load_in_fp8``, ``whisper_language``,
            ``fix_tokenizer``, ``random_state``, ...).
        unsloth_lora_kwargs: Forwarded to ``get_peft_model``, for the knobs with no LoraConfig
            equivalent (``finetune_vision_layers`` / ``finetune_language_layers`` /
            ``finetune_attention_modules`` / ``finetune_mlp_modules`` / ``finetune_audio_layers``,
            ``finetune_last_n_layers``, ``ensure_weight_tying``, ``qat_scheme``, ...).
    """

    def __init__(
        self,
        model_id: Optional[str] = None,
        *,
        max_seq_length: int = 2048,
        full_finetuning: bool = False,
        load_in_4bit: bool = False,
        load_in_8bit: bool = False,
        load_in_16bit: bool = False,
        variant: Optional[str] = None,
        is_multimodal: bool = False,
        is_moe: bool = False,
        use_gradient_checkpointing: Any = 'unsloth',
        offload_embedding: bool = False,
        unsloth_tiled_mlp: bool = False,
        float32_mixed_precision: Optional[bool] = None,
        qat_scheme: Optional[str] = None,
        unsloth_kwargs: Optional[Dict[str, Any]] = None,
        unsloth_lora_kwargs: Optional[Dict[str, Any]] = None,
        **kwargs,
    ):
        if model_id is None:
            raise ValueError('UnslothModel requires `model_id`: unsloth loads a checkpoint by name or path '
                             'and cannot build a blank model from a config.')
        if kwargs.get('memory_efficient_init'):
            # That path builds from config on every rank but local rank 0, bypassing this loader --
            # those ranks would run unpatched HF modules while rank 0 runs unsloth's.
            raise NotImplementedError('UnslothModel does not support memory_efficient_init: the rank0-broadcast '
                                      'path skips unsloth on the other ranks.')
        # Construction is owned by unsloth; an explicit model_cls has nothing to act on.
        kwargs.pop('model_cls', None)

        os.environ.update(_UNSLOTH_ENV)
        self._unsloth_variant = variant or ('FastVisionModel'
                                            if is_multimodal else 'FastModel' if is_moe else 'FastLanguageModel')
        # Filtered against the chosen variant's from_pretrained signature before the call, so naming
        # a knob an older/other variant lacks logs a drop instead of raising.
        self._unsloth_options = {
            'max_seq_length': max_seq_length,
            'full_finetuning': full_finetuning,
            'load_in_4bit': load_in_4bit,
            'load_in_8bit': load_in_8bit,
            'load_in_16bit': load_in_16bit,
            'use_gradient_checkpointing': use_gradient_checkpointing,
            'offload_embedding': offload_embedding,
            'unsloth_tiled_mlp': unsloth_tiled_mlp,
            'float32_mixed_precision': float32_mixed_precision,
            'qat_scheme': qat_scheme,
        }
        self._unsloth_kwargs = dict(unsloth_kwargs or {})
        self._unsloth_lora_kwargs = dict(unsloth_lora_kwargs or {})
        self._use_gradient_checkpointing = use_gradient_checkpointing
        # Filled by the loader, which runs inside super().__init__ below.
        self._unsloth_tokenizer = None

        super().__init__(model_cls=_UnslothLoader(self), model_id=model_id, **kwargs)

        # unsloth returns its (fixed-up) tokenizer/processor next to the model. Keep it as the default
        # so save() writes a loadable checkpoint even when the recipe set no template.
        if self._unsloth_tokenizer is not None:
            self._default_tokenizer = self._unsloth_tokenizer

    # --- construction ---------------------------------------------------------

    def _unsloth_cls(self):
        try:
            import unsloth
        except ImportError as e:
            raise ImportError(
                'UnslothModel requires the `unsloth` package. Install it with `pip install unsloth`.') from e
        cls = getattr(unsloth, self._unsloth_variant, None)
        if cls is None:
            available = sorted(n for n in dir(unsloth) if n.startswith('Fast'))
            raise ValueError(f'unsloth has no entry class {self._unsloth_variant!r}; available: {available}')
        return cls

    def _load_unsloth_model(self, model_id: str, **load_kwargs):
        """Build the model with unsloth. Called by ``_UnslothLoader`` from the parent ``__init__``."""
        sharded = [key for key in _SHARDED_LOAD_KEYS if key in load_kwargs]
        if sharded:
            raise NotImplementedError(f'UnslothModel does not support tensor parallelism: unsloth patches '
                                      f'whole modules and cannot consume sharded weights (got {sharded}).')

        # The import is inside the context too: unsloth runs its compiled-kernel setup through
        # distributed_function at import time, not just during from_pretrained.
        with apply_context(None, UnslothDistributedFunctionPatch()):
            unsloth_cls = self._unsloth_cls()
            accepted = _accepted_params(unsloth_cls.from_pretrained)
            # twinkle forwards leftover ctor kwargs to construction; keep what this variant declares
            # and log the rest so an ignored request is visible.
            candidates = {**self._unsloth_options, **load_kwargs}
            forwarded = {k: v for k, v in candidates.items() if k in accepted and v is not None}
            # Only report names that were actually *set* and are not in this variant's signature; an
            # unset knob (None) is not something the caller asked for.
            unsupported = sorted(k for k, v in candidates.items() if v is not None and k not in accepted)
            if unsupported:
                logger.info(f'unsloth.{self._unsloth_variant}.from_pretrained does not take {unsupported}; ignored.')
            # unsloth_kwargs is the explicit escape hatch, so it is not filtered away.
            model, tokenizer = unsloth_cls.from_pretrained(model_name=model_id, **forwarded, **self._unsloth_kwargs)
        self._unsloth_tokenizer = tokenizer
        logger.info(f'Loaded {model_id} through unsloth.{self._unsloth_variant} '
                    f"(4bit={self._unsloth_options['load_in_4bit']}, "
                    f"full_finetuning={self._unsloth_options['full_finetuning']}).")
        return model

    # --- LoRA -----------------------------------------------------------------

    def _patch_adapter(self, adapter_name: str, config_or_dir, **kwargs):
        """Install LoRA through unsloth instead of peft by swapping the ``get_peft_model`` module
        global, keeping the parent's surrounding bookkeeping identical. Loading a saved adapter
        directory stays on peft's ``PeftModel.from_pretrained`` (the format unsloth writes)."""
        if isinstance(config_or_dir, str):
            return super()._patch_adapter(adapter_name, config_or_dir, **kwargs)
        with patch(f'{_TWINKLE_TRANSFORMERS_MODULE}.get_peft_model', self._unsloth_get_peft_model):
            return super()._patch_adapter(adapter_name, config_or_dir, **kwargs)

    def _unsloth_get_peft_model(self, model, config, adapter_name: str = _default_adapter_name, **kwargs):
        if adapter_name != _PEFT_DEFAULT_ADAPTER_NAME:
            raise NotImplementedError(f"unsloth installs a single adapter under peft's default name "
                                      f'{_PEFT_DEFAULT_ADAPTER_NAME!r} and takes no adapter_name, so '
                                      f'adapter_name={adapter_name!r} cannot be honoured; multi-adapter '
                                      f'serving needs tuner_backend="peft".')
        lora_kwargs = _unsloth_lora_kwargs(config, self._unsloth_options['max_seq_length'],
                                           self._use_gradient_checkpointing, self._unsloth_lora_kwargs)
        logger.info(f'unsloth_config: {lora_kwargs}')
        return self._unsloth_cls().get_peft_model(model, **lora_kwargs)
