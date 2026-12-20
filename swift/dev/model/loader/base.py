# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import contextlib
import importlib
import json
import os
import platform
import re
import torch
from dataclasses import dataclass, field
from transformers import AutoConfig, AutoProcessor, AutoTokenizer, PretrainedConfig, PreTrainedModel
from typing import Any, Dict, Iterator, List, Literal, Optional, Sequence, Tuple, Type, Union

from swift.dev.utils import get_logger
from swift.dev.utils.tags import validate_tags

logger = get_logger()

#: Families already warned about trust_remote_code this process: the warning states a
#: per-family fact, so once per family is the right cadence -- not once per checkpoint.
_TRC_WARNED_FAMILIES: set = set()

__all__ = [
    'ModelArch',
    'LoaderModelInfo',
    'ModelLoader',
    'MODEL_MAPPING',
    'get_model_loader',
    'match_model_type',
    'match_model_types_by_architectures',
    'register_model',
    'resolve_loader_cls',
    'resolve_model_info',
    'resolve_template',
]

# Fields that accept a bare string for convenience but always read back as a list.
_PART_FIELDS = ('language_model', 'vision_tower', 'aligner', 'generator')
# Fields normalised to a list of strings on assignment. Beyond the freeze/LR "parts" above, this
# also covers `moe_block`, which is a module-name hint rather than a trainable part.
_LIST_FIELDS = _PART_FIELDS + ('moe_block', )

MODEL_MAPPING: Dict[str, Type['ModelLoader']] = {}
# HuggingFace class name -> model_types, lazily built and invalidated on every registration.
_ARCH_MAPPING: Dict[str, List[str]] = {}


@dataclass
class ModelArch:
    """The module-name prefixes that split a checkpoint into separately-controllable parts.

    Values are *module name prefixes* exactly as they appear in ``named_parameters()`` /
    ``named_modules()`` -- not dotted templates with ``{}`` placeholders. Consumers match with
    ``name.startswith(prefix)`` or resolve them with ``deep_getattr``. A bare string is accepted
    and normalised to a list on assignment; reads always give a list. All-empty is correct for a
    plain LLM: consumers read an empty list as "no such part, treat the whole model uniformly".
    For per-layer access use the runtime accessors (``get_decoder()``, ``get_output_embeddings()``,
    module-type scans), not layer-path strings.

    Args:
        language_model: The LLM, including its output head. Drives freeze_llm, the LLM learning-rate
            group, gradient checkpointing and rollout weight splitting; use :attr:`decoder` to scope
            a quantizer's block walk (it strips the head).
        vision_tower: The encoder (vision, audio, ...). Drives freeze_vit / vit_lr; excluded from
            quantization and from mcore conversion.
        aligner: The connector between encoder and LLM -- projector / merger / resampler. Drives
            freeze_aligner / aligner_lr; excluded from quantization.
        generator: An output generator that is not the LM head (e.g. a speech or image decoder).
            Frozen by default: it is trained by its own recipe, not by text SFT.
        lm_head: Output projection name, needed only when it is not literally ``lm_head``. A leaf
            name is enough; used to keep the head out of ``all-linear`` LoRA targets.
        moe_block: Leaf *class* name(s) of a MoE sparse/expert block, used only to mark the block as
            a DeepSpeed ZeRO-3 leaf (ZeRO-3 must not shard inside it). Stored as class names so
            remote-code blocks with no static import path work; matched on class, not attribute, so
            a dense sibling under the same attribute is not caught. Empty for a dense model.
    """

    language_model: Union[str, List[str]] = field(default_factory=list)
    vision_tower: Union[str, List[str]] = field(default_factory=list)
    aligner: Union[str, List[str]] = field(default_factory=list)
    generator: Union[str, List[str]] = field(default_factory=list)
    lm_head: Optional[str] = None
    moe_block: Union[str, List[str]] = field(default_factory=list)

    def __setattr__(self, key: str, value) -> None:
        # Normalise on every assignment: a bare string must not reach `startswith` loops, which
        # would iterate it character by character.
        if key in _LIST_FIELDS:
            value = [value] if isinstance(value, str) else list(value or [])
        super().__setattr__(key, value)

    @property
    def lm_head_name(self) -> str:
        """Leaf name of the output projection; ``'lm_head'`` when nothing else was registered."""
        return self.lm_head.rsplit('.', 1)[-1] if self.lm_head else 'lm_head'

    @property
    def decoder(self) -> List[str]:
        """:attr:`language_model` without its output head.

        The head belongs to the LLM side for freeze/LR purposes, but decoder-layer consumers
        (quantizer block scoping, mcore conversion) must not receive the head prefix.
        """
        head = self.lm_head_name
        return [name for name in self.language_model if not name.endswith(head)]


@dataclass
class LoaderModelInfo:
    """Everything known about one concrete checkpoint directory.

    Args:
        model_type: Family id, resolved by the registry from the model id or by reverse lookup from
            ``architectures``; ``None`` when nothing matched and the checkpoint loads as a plain LLM.
        model_dir: Local directory holding the resolved snapshot.
        config: The raw ``PretrainedConfig``; an escape hatch, not a substitute for the fields below.
        architectures: ``config.architectures`` as found on disk -- the actual value, not the
            class-name list a family declares for reverse lookup.
        torch_dtype: Resolved compute dtype: the caller's request, else a family default, else the
            checkpoint's own dtype.
        max_model_len: Maximum position count the checkpoint declares.
        quant_method: Quantization already baked into the weights, from ``config.quantization_config``.
        quant_bits: Bit width that goes with :attr:`quant_method`.
        rope_scaling: RoPE scaling config, read out and possibly overridden by the caller.
        is_moe_model: Whether the config exposes expert counts.
        is_multimodal: Whether non-text inputs are supported (family declaration OR config detection).
        is_reward: Whether this family is a reward model, so ``num_labels`` defaults to 1.
        task_type: Training/inference head to build, e.g. ``causal_lm`` / ``seq_cls`` / ``embedding`` /
            ``reranker``. A family may pin it; otherwise it follows from ``num_labels``.
        num_labels: Output count for classification heads.
        problem_type: ``regression`` / ``single_label_classification`` / ``multi_label_classification``.
        template: Chat template id; the registry picks one before this object is built.
        mcore_model_type: Key into the Megatron bridge's own registry, when a conversion exists.
        requires: Version constraints to check and warn about, e.g. ``['transformers>=4.49']``.
        additional_saved_files: Extra files to copy next to the weights on full-parameter save or
            merge-lora, for checkpoints whose code lives beside the config.
        tags: Descriptive labels (``vision`` / ``video`` / ``audio`` / ``coding`` / ...); documentation
            and filtering only, no code branches on them.
    """

    # -- identity ------------------------------------------------------------------------------
    model_type: Optional[str] = None
    model_dir: str = ''
    config: Optional[PretrainedConfig] = None
    architectures: List[str] = field(default_factory=list)

    # -- read off the checkpoint ---------------------------------------------------------------
    torch_dtype: Optional[torch.dtype] = None
    max_model_len: Optional[int] = None
    quant_method: Optional[Literal['gptq', 'awq', 'bnb', 'aqlm', 'hqq', 'fp8']] = None
    quant_bits: Optional[int] = None
    rope_scaling: Optional[Dict[str, Any]] = None
    is_moe_model: bool = False
    is_multimodal: bool = False
    is_reward: bool = False

    # -- task shape ----------------------------------------------------------------------------
    task_type: Optional[str] = None
    num_labels: Optional[int] = None
    problem_type: Optional[str] = None
    #: Loss name the family's training forward computes itself (its model patch publishes
    #: ``outputs['loss']``); the SFT recipe defaults ``--loss`` to it and refuses another choice.
    loss_type: Optional[str] = None

    # -- declared by the family ----------------------------------------------------------------
    template: Optional[str] = None
    mcore_model_type: Optional[str] = None
    requires: List[str] = field(default_factory=list)
    additional_saved_files: List[str] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)

    @property
    def model_name(self) -> str:
        """Human-readable name for API responses, derived from :attr:`model_dir` (a property so it
        cannot drift away from the directory)."""
        model_dir = self.model_dir
        if platform.system().lower() == 'windows':
            model_dir = model_dir.replace('\\', '/')
        model_dir = model_dir.rstrip('/')
        # Hub caches bury the real name inside `.../models--org--name/snapshots/<sha>`.
        match = re.search('/models--(?:.+?--)?(.+?)/snapshots/', model_dir) or re.search(
            '/models/(?:.+?--)?(.+?)/snapshots/', model_dir)
        if match is not None:
            return match.group(1)
        # `___` is how modelscope's snapshot_download escapes a dot in a directory name.
        return model_dir.rsplit('/', 1)[-1].replace('___', '.')


def _basename(model_id: str) -> str:
    """The trailing path component, lower-cased -- how ids and local dirs are compared.

    Handles hub cache layouts so a snapshot directory still matches its id instead of falling
    through to the ambiguous architecture reverse-lookup.
    """
    model_id = model_id.rstrip('/')
    # ModelScope caches as ``.../models/org--name/snapshots/<sha>``, HuggingFace as
    # ``.../models--org--name/snapshots/<sha>``; the ``org--`` part is optional on either side.
    match = re.search(r'/(?:models--(?:.+?--)?|models/(?:.+?--)?)(.+?)/snapshots/', model_id)
    if match is not None:
        return match.group(1).lower()
    if platform.system().lower() == 'windows':
        model_id = model_id.replace('\\', '/')
    return model_id.rsplit('/', 1)[-1].lower()


def _iter_ids(models: Sequence[Union[str, Tuple[str, str]]]) -> Iterator[Tuple[str, str]]:
    """Yield ``(ms_id, hf_id)`` for every entry, expanding the bare-string shorthand.

    A bare string means both hubs agree on the id; a pair is written only when they differ.
    """
    for entry in models:
        if isinstance(entry, str):
            yield entry, entry
        else:
            yield entry[0], entry[1]


def register_model(loader_cls: Type['ModelLoader'] = None, *, exist_ok: bool = False):
    """Register a family, keyed by its ``model_type``. Usable bare or with keywords as a decorator."""

    def _register(cls: Type['ModelLoader']) -> Type['ModelLoader']:
        model_type = cls.model_type
        assert model_type, f'{cls.__name__} must set `model_type`.'
        validate_tags(cls.tags, context=f'model_type `{model_type}`')
        if not exist_ok and model_type in MODEL_MAPPING:
            raise ValueError(
                f'model_type `{model_type}` is already registered by {MODEL_MAPPING[model_type].__name__}.')
        MODEL_MAPPING[model_type] = cls
        _ARCH_MAPPING.clear()  # invalidate the reverse-lookup cache
        return cls

    return _register if loader_cls is None else _register(loader_cls)


def get_model_loader(model_type: str) -> Type['ModelLoader']:
    """Look up a family."""
    if model_type not in MODEL_MAPPING:
        raise ValueError(f'model_type `{model_type}` is not registered. Available: {sorted(MODEL_MAPPING)}')
    return MODEL_MAPPING[model_type]


def match_model_type(model_id_or_path: str) -> Optional[str]:
    """Match a model id or local path against the registered checkpoint ids.

    Compares the trailing path component case-insensitively so local snapshot dirs match too.
    This is the primary resolution path: it runs before download and cannot collide the way
    ``architectures`` can.
    """
    name = _basename(model_id_or_path)
    for model_type, cls in MODEL_MAPPING.items():
        for ms_id, hf_id in _iter_ids(cls.models):
            if name in (_basename(ms_id), _basename(hf_id)):
                return model_type
    return None


def match_model_types_by_architectures(architectures: Optional[Sequence[str]]) -> List[str]:
    """Reverse-lookup families from ``config.architectures``; the fallback when the id is unknown.

    Returns all candidates because the mapping is many-to-many; the caller is expected to ask
    the user when more than one comes back.
    """
    if not architectures:
        return []
    if not _ARCH_MAPPING:
        for model_type, cls in MODEL_MAPPING.items():
            for arch in cls.architectures:
                _ARCH_MAPPING.setdefault(arch, []).append(model_type)
    return list(_ARCH_MAPPING.get(architectures[0], ()))


def resolve_template(model_type: str) -> Optional[str]:
    """The template a family speaks.

    A template variant is its own thin :class:`ModelLoader` subclass: it loads identically to its
    parent but declares a different ``template`` and its own ``models``.
    """
    return get_model_loader(model_type).template


def resolve_loader_cls(model_type: Optional[str], model_id: str) -> Optional[Type['ModelLoader']]:
    """The family loader class for an explicit ``model_type``, else one inferred from ``model_id``.

    ``model_type`` is authoritative when given: a registered family key/alias or an external plugin
    source (a local file/folder or a ``hf://`` / ``ms://`` id). Returns ``None`` when nothing matches,
    so the caller falls back to the generic transformers load path instead of guessing a family.
    """
    from swift.dev.utils.naming import resolve_plugin_class

    if model_type:
        if model_type in MODEL_MAPPING:
            return get_model_loader(model_type)
        return resolve_plugin_class(model_type, ModelLoader, MODEL_MAPPING, kind='model')
    matched = match_model_type(model_id)
    if matched is None and os.path.isdir(model_id):
        # A merged/exported directory is named after its adapter, not its family; its own args.json
        # records the family it was produced from.
        declared = _read_args_json_model_type(model_id)
        if declared in MODEL_MAPPING:
            matched = declared
    return get_model_loader(matched) if matched is not None else None


def build_model_loader(model_id: str, model_type: Optional[str] = None, **kwargs) -> Optional['ModelLoader']:
    """Build the family loader for one checkpoint id; the entry a twinkle server names in its
    ``model_loader`` import spec (``swift.dev.model.loader:build_model_loader``).

    The server has only the checkpoint id (no ``ModelConfig``), so this builds a minimal
    ``LoaderModelInfo``; the construction hooks take ``model_dir`` explicitly and never read the
    other fields. ``model_type`` overrides family inference when given. Returns ``None`` when no
    family matches, leaving the server on the generic AutoConfig/AutoModel path.
    """
    loader_cls = resolve_loader_cls(model_type, model_id)
    if loader_cls is None:
        return None
    model_info = LoaderModelInfo(model_type=loader_cls.model_type or model_type, model_dir=model_id, **kwargs)
    return loader_cls(model_info)


def _read_args_json_model_type(model_dir: str) -> Optional[str]:
    """The ``model_type`` a checkpoint's own args.json declares, if any; trusting it beats the
    ambiguous ``architectures`` reverse lookup."""
    path = os.path.join(model_dir, 'args.json')
    if not os.path.exists(path):
        return None
    with open(path, encoding='utf-8') as file:
        return json.load(file).get('model_type')


def _check_requires(requires: Sequence[str], quant_method: Optional[str]) -> None:
    """Warn (not raise) when a declared version constraint or quant backend is missing; a missing
    dependency degrades one optional feature and the eventual failure names it at its use site.
    A quantized checkpoint adds its dequantization backend to the check."""
    from transformers.utils.versions import require_version

    extra_requires = {'bnb': ['bitsandbytes'], 'awq': ['autoawq'], 'gptq': ['auto_gptq'], 'aqlm': ['aqlm']}
    missing = []
    for require in list(requires) + extra_requires.get(quant_method, []):
        try:
            require_version(require)
        except ImportError:
            missing.append(f'"{require}"')
    if missing:
        logger.warning('Please install the package: `pip install %s -U`.', ' '.join(missing))


def _default_torch_dtype(checkpoint_dtype: Optional[torch.dtype]) -> torch.dtype:
    """The compute dtype when neither the caller nor the checkpoint chose one: bf16 on accelerators
    that support it, else fp16 on accelerators, fp32 on CPU."""
    from twinkle.utils import torch_util

    if checkpoint_dtype is not None:
        return checkpoint_dtype
    try:
        bf16_available = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        if torch_util.is_npu_available():
            bf16_available = bf16_available or torch.npu.is_bf16_supported()
    except Exception:  # noqa: BLE001 -- probing unsupported devices must not fail the load
        bf16_available = False
    if torch.cuda.is_available() or torch_util.is_npu_available():
        return torch.bfloat16 if bf16_available else torch.float16
    return torch.float32


def family_task_type(loader_cls) -> Optional[str]:
    """The task shape a registry family alone pins, without reading the checkpoint.

    A family's declared ``task_type`` wins; a reward family defaults to a ``seq_cls`` head
    (``num_labels`` is 1); anything else depends on the checkpoint's ``num_labels`` and is left
    to the caller.
    """
    pinned = getattr(loader_cls, 'task_type', None)
    if pinned is not None:
        return pinned
    return 'seq_cls' if getattr(loader_cls, 'is_reward', False) else None


def family_task_types(loader_cls) -> Tuple[str, ...]:
    """Every head the family trains with, for catalogs that list a model's capabilities.

    A pinned task (or a reward family's ``seq_cls``) is the whole answer; a family declaring
    :attr:`ModelLoader.task_types` offers exactly those heads; anything else is a general
    ``causal_lm`` family (which may take the other heads through ``--task_type``).
    """
    pinned = family_task_type(loader_cls)
    if pinned is not None:
        return (pinned, )
    return tuple(getattr(loader_cls, 'task_types', None) or ()) or ('causal_lm', )


def resolve_family_task_types(model_id: str, model_type: Optional[str] = None) -> Optional[Tuple[str, ...]]:
    """The heads a checkpoint id may be trained with, or ``None`` when swift has no family for it.

    The catalog-facing entry (the website's model table, services asking what a model can train):
    it reads the registry alone -- no checkpoint download -- and an unknown id is ``None``, never a
    guessed ``causal_lm``. ``model_type`` overrides the id-based family inference.
    """
    loader_cls = resolve_loader_cls(model_type, model_id)
    if loader_cls is None:
        return None
    return family_task_types(loader_cls)


def resolve_model_info(
    model_id_or_path: str,
    *,
    revision: Optional[str] = None,
    download_model: bool = False,
    model_type: Optional[str] = None,
    task_type: Optional[str] = None,
    num_labels: Optional[int] = None,
    problem_type: Optional[str] = None,
    torch_dtype: Optional[torch.dtype] = None,
) -> LoaderModelInfo:
    """Resolve one checkpoint id into a fully-populated :class:`LoaderModelInfo`.

    The family is matched from the id (else the checkpoint's args.json, else ``architectures``),
    the config is read once, and the task shape (task_type / num_labels / problem_type) follows the
    family declaration with the caller's explicit values winning. ``download_model=False`` fetches
    only the auxiliary files (config / tokenizer / args.json), not the weights.

    The returned ``config`` is the raw ``AutoConfig`` read used for matching; a caller that builds a
    real model should overwrite it with the family loader's processed config (see
    ``builders/model.py::load_model_processor``).
    """
    from swift.dev.utils import HfConfigFactory, safe_snapshot_download

    if not isinstance(model_id_or_path, str):
        raise TypeError(f'model_id_or_path must be a str, got {model_id_or_path!r}')
    loader_cls = resolve_loader_cls(model_type, model_id_or_path)
    model_dir = safe_snapshot_download(
        model_id_or_path,
        revision=revision,
        download_model=download_model,
        ignore_patterns=getattr(loader_cls, 'ignore_patterns', None),
    )
    config = HfConfigFactory.load_hf_config(model_dir, trust_remote_code=True, revision=revision)
    if config is None:
        try:
            config = AutoConfig.from_pretrained(model_dir, trust_remote_code=True, revision=revision)
        except Exception:  # noqa: BLE001 -- a remote-code config that only ships a dict still matches
            config = PretrainedConfig.get_config_dict(model_dir, revision=revision)[0]
    if isinstance(config, PretrainedConfig):
        from swift.dev.utils.hf_config import make_remote_code_config_picklable

        config = make_remote_code_config_picklable(config, model_dir, revision=revision)

    if loader_cls is None and model_type is None:
        # No family matched the name. The checkpoint's own args.json comes before the (ambiguous)
        # architectures reverse lookup -- it records the family the checkpoint was trained with.
        from_args = _read_args_json_model_type(model_dir)
        if from_args is not None:
            loader_cls = resolve_loader_cls(from_args, model_id_or_path)
    if loader_cls is None and model_type is None:
        candidates = match_model_types_by_architectures(getattr(config, 'architectures', None))
        if len(candidates) > 1:
            raise ValueError(f'Failed to automatically match `model_type` for `{model_id_or_path}`. '
                             f'Multiple possible types found: {candidates}. '
                             'Please specify `model_type` manually. See documentation: '
                             'https://swift.readthedocs.io/en/latest/Instruction/Supported-models-and-datasets.html')
        if len(candidates) == 1:
            loader_cls = get_model_loader(candidates[0])

    quant_info = HfConfigFactory.get_quant_info(config) or {}
    is_multimodal = bool(HfConfigFactory.is_multimodal(config)) or bool(getattr(loader_cls, 'is_multimodal', False))
    if loader_cls is None and is_multimodal:
        # An unregistered multimodal checkpoint has no family to drive its vision encoding; guessing
        # a plain-LLM load would fail far away from the cause.
        raise ValueError(f'Model "{model_id_or_path}" is not supported because no suitable `model_type` was found. '
                         'Please refer to the documentation and specify an appropriate `model_type` manually: '
                         'https://swift.readthedocs.io/en/latest/Instruction/Supported-models-and-datasets.html')

    resolved_model_type = getattr(loader_cls, 'model_type', None) or model_type
    if model_type is None and resolved_model_type is not None:
        logger.info('Setting model_type: %s', resolved_model_type)
    resolved_torch_dtype = torch_dtype or _default_torch_dtype(HfConfigFactory.get_torch_dtype(config, quant_info))
    if torch_dtype is None:
        logger.info('Setting torch_dtype: %s', resolved_torch_dtype)

    # A reward family defaults num_labels=1 (hence seq_cls); a family-pinned task_type wins over
    # the num_labels-derived one but never over the caller's explicit choice.
    is_reward = bool(getattr(loader_cls, 'is_reward', False))
    if task_type is None:
        if is_reward:
            num_labels = 1
        task_type = 'seq_cls' if num_labels is not None else 'causal_lm'
        pinned = family_task_type(loader_cls)
        if pinned is not None:
            task_type = pinned
    if task_type == 'reranker':
        if num_labels is None:
            num_labels = 1
            logger.info('Setting reranker task with num_labels=%s', num_labels)
    elif task_type == 'generative_reranker':
        num_labels = None
        logger.info('Setting generative_reranker task (no num_labels needed)')
    elif task_type == 'seq_cls':
        if num_labels is None:
            raise ValueError("task_type='seq_cls' requires num_labels (or an is_reward family / a num_labels-bearing "
                             'checkpoint) to size the classification head.')
        if problem_type is None:
            problem_type = 'regression' if num_labels == 1 else 'single_label_classification'

    info = LoaderModelInfo(
        model_type=resolved_model_type,
        model_dir=model_dir,
        config=config,
        architectures=list(getattr(config, 'architectures', None) or []),
        torch_dtype=resolved_torch_dtype,
        max_model_len=HfConfigFactory.get_max_model_len(config),
        quant_method=quant_info.get('quant_method'),
        quant_bits=quant_info.get('quant_bits'),
        rope_scaling=HfConfigFactory.get_config_attr(config, 'rope_scaling'),
        is_moe_model=bool(HfConfigFactory.is_moe_model(config)),
        is_multimodal=is_multimodal,
        is_reward=is_reward,
        task_type=task_type,
        num_labels=num_labels,
        problem_type=problem_type,
        # Direct attribute, not resolve_template(): a plugin-resolved loader may carry no
        # registry key, and the roundtrip through get_model_loader would refuse it.
        template=(loader_cls.template if loader_cls is not None else None),
        mcore_model_type=(getattr(loader_cls, 'mcore_model_type', None) if loader_cls is not None else None),
        requires=list(getattr(loader_cls, 'requires', None) or []),
        additional_saved_files=list(getattr(loader_cls, 'additional_saved_files', None) or []),
        tags=list(getattr(loader_cls, 'tags', None) or []),
    )
    _check_requires(info.requires, info.quant_method)
    return info


def _import_cls(spec: str) -> type:
    """Resolve ``'transformers:Qwen3VLForConditionalGeneration'`` lazily, so a class absent on older
    transformers does not break the whole registry at import time."""
    module_name, _, attr = spec.partition(':')
    module = importlib.import_module(module_name)
    return getattr(module, attr)


ClassSpec = Union[str, Sequence[str]]


def _import_candidates(specs: ClassSpec, owner: type, attr: str) -> type:
    """Resolve a declared class: one ``'module:ClassName'``, or the first of an ordered list that
    imports AND exposes the name on this process.

    An ordered list declares "this class, else that one" without a ``build_*`` override probing the
    environment. A candidate that fails to import is a candidate fact, not a family bug; when none
    resolves, the error names every candidate with its reason.
    """
    specs = specs if isinstance(specs, (tuple, list)) else (specs, )
    refused = []
    for spec in specs:
        try:
            return _import_cls(spec)
        except (ImportError, AttributeError) as error:
            refused.append(f'{spec} ({type(error).__name__}: {error})')
    raise ImportError(f'{owner.__name__}.{attr}: none of the declared candidates can be resolved on this '
                      'process: ' + '; '.join(refused))


# transformers 5 moved these sub-modules under ``model.model``; template hooks read them off the
# top-level model (``model.visual``, ``model.language_model``, ...).
_NESTED_MULTIMODAL_ATTRS = ('language_model', 'vision_tower', 'multi_modal_projector', 'visual', 'vision_model')


def expose_nested_multimodal_attrs(model: Any) -> None:
    """Re-expose ``model.model.<part>`` as ``model.<part>`` where only the nested one exists.

    The template's ``pre_forward_hook`` runs on the top-level model and expects these attributes
    there. The property goes on the class because ``nn.Module`` attribute lookup cannot be
    redirected per instance; it only forwards, and is installed only where the class lacks the name.
    """
    inner = getattr(model, 'model', None)
    if inner is None:
        return
    for key in _NESTED_MULTIMODAL_ATTRS:
        if hasattr(model, key) or not hasattr(inner, key):
            continue
        setattr(type(model), key, property(lambda self, _key=key: getattr(self.model, _key)))


class ModelLoader:
    """The plain transformers path, driven by declarations.

    The happy path lives here so a family declares only what differs: ``build_config`` /
    ``build_processor`` fall back to ``AutoConfig`` / ``AutoProcessor``, and the ``process_*`` hooks
    are no-ops. A family that needs a specific transformers class points ``config_cls`` /
    ``processor_cls`` / ``model_cls`` at it as a ``'module:ClassName'`` string, resolved lazily so an
    absent class costs nothing; anything beyond that overrides a ``build_*`` / ``process_*`` hook.
    ``model_cls`` is the one declaration with no safe default -- see :meth:`build_model`.
    """

    # -- registration ---------------------------------------------------------------------------
    model_type: Optional[str] = None
    # Checkpoint ids this family covers: a bare id, or a (ms_id, hf_id) pair when the two hubs
    # disagree. A template variant is its own subclass with its own `models`, so this stays flat.
    models: Sequence[Union[str, Tuple[str, str]]] = ()
    architectures: Sequence[str] = ()
    template: Optional[str] = None
    requires: Sequence[str] = ()
    tags: Sequence[str] = ()
    # Download-skip globs. ``None`` applies the download layer's default skips; ``[]`` DISABLES them
    # (needed when real weights live in otherwise-skipped files); a list skips exactly those globs.
    ignore_patterns: Optional[List[str]] = None
    mcore_model_type: Optional[str] = None
    is_multimodal: bool = False
    # The model's construction reads ``config.rope_parameters`` as a dict even when its remote code
    # runs (native rotary layers inside the remote model), so the 4.x rope-scaling compat step
    # leaves the injected default in place instead of nulling it.
    keeps_rope_parameters: bool = False
    # The task a family is inherently built for (a bge reranker, a gte embedding); ``None`` for a
    # generic backbone. The user's ``ModelConfig.task_type`` overrides this pin; ``None`` -> causal_lm.
    task_type: Optional[str] = None
    # Heads offered when no single task is pinned (e.g. an encoder backbone: seq_cls/embedding, never
    # generation). ``None`` means the pin (or ``causal_lm``) is the whole answer.
    task_types: Optional[Tuple[str, ...]] = None
    # A reward model is a seq_cls head with ``num_labels=1``; the flag drives that default and
    # reward-specific load handling without pinning ``task_type``.
    is_reward: bool = False
    # Framework constructing this family's model (``None`` = plain twinkle path); declared per family,
    # not inferred from layout. ``'sentence_transformers'`` trains through SentenceTransformerModel.
    model_framework: Optional[str] = None
    # ``(attn_impl, torch_dtype)`` pairs known NOT to train correctly on transformers; config validation
    # refuses a matching run. ``attn_impl=None`` also matches an unset config value; Megatron ignores this.
    unsupported_attn_dtypes: Sequence[Tuple[Optional[str], str]] = ()
    # ``module:attr`` worker-startup hooks (``swift.dev.utils.plugin.publish_worker_setup_hook``): the
    # process-local Auto* registrations a ``build_config`` performs on the driver, which a Ray worker
    # receiving the pickled config skips, so they run once in every worker process before the config is
    # deserialised. ``process_configs`` publishes them before Ray starts.
    worker_setup_hooks: Sequence[str] = ()

    # Resolved lazily; unset config_cls/processor_cls fall back to Auto*, model_cls has no safe default.
    # Each may be an ordered spec sequence: the first that resolves wins (see `_import_candidates`).
    config_cls: Optional[ClassSpec] = None
    processor_cls: Optional[ClassSpec] = None
    model_cls: Optional[ClassSpec] = None
    # True for remote-code checkpoints (a custom ``modeling_*.py``); makes the build_* hooks pass
    # ``trust_remote_code=True`` via ``setdefault``, so an explicit caller kwarg always wins.
    trust_remote_code: bool = False
    #: The caller's explicit --trust_remote_code, forwarded by the ray build path. twinkle's actor
    #: ctor calls build_config(model_id) with no kwargs, so without this the flag resolved on the
    #: driver never reaches the worker's config load and a remote-code checkpoint hits
    #: transformers' interactive confirmation (EOF inside the actor). None leaves the family
    #: declaration in charge.
    _caller_trust_remote_code: Optional[bool] = None
    #: Per-load class override, set by the builder for seq_cls/reranker so the head is the
    #: num_labels-wide SequenceClassification class while every other loader hook still runs.
    #: A class attribute would be shared by every checkpoint of the family; this rides the instance.
    _load_model_cls: Optional[str] = None

    def __init__(self, model_info, **kwargs):
        # `model_info` describes one concrete checkpoint, so it arrives per instance rather than
        # being a per-family constant.
        self._model_info = model_info
        self._kwargs = kwargs

    @property
    def model_arch(self) -> ModelArch:
        """Architecture partition for this family; all-empty for a plain LLM (consumers read an
        empty part as "no such part, treat the whole model uniformly"). Multimodal families override.
        """
        return ModelArch()

    @property
    def model_info(self) -> LoaderModelInfo:
        return self._model_info

    def _apply_trust_remote_code(self, kwargs: Dict[str, Any]) -> None:
        """Default ``trust_remote_code`` on for remote-code families, warning once per family.

        Trusting executes the checkpoint's own Python inside this process, so the warning is never
        silent. An explicit ``trust_remote_code=False`` from the caller is preserved.
        """
        if self._caller_trust_remote_code is not None:
            kwargs.setdefault('trust_remote_code', self._caller_trust_remote_code)
        elif self.trust_remote_code:
            kwargs.setdefault('trust_remote_code', True)
        else:
            return
        if kwargs.get('trust_remote_code') and type(self) not in _TRC_WARNED_FAMILIES:
            _TRC_WARNED_FAMILIES.add(type(self))
            logger.warning(
                "%s loads checkpoints with trust_remote_code=True: the checkpoint's own Python "
                'code will execute inside this process. Only use checkpoints you trust.',
                type(self).__name__,
            )
        if kwargs.get('trust_remote_code'):
            # Auto-fallback hub kernels keep allow_all_kernels=False and verify publisher trust over
            # the network; propagate trust so trusted remote-code families can load them.
            # allow_all_kernels is a transformers>=5 from_pretrained kwarg; on 4.x it is forwarded to
            # the remote-code model __init__, which rejects it (e.g. MiMoV2ForCausalLM). Probe the
            # hub-kernels module (the feature that reads it) instead of the version string.
            from importlib.util import find_spec

            if find_spec('transformers.integrations.hub_kernels') is not None:
                kwargs.setdefault('allow_all_kernels', True)
            self.compat_torch_fx_flag()
            self.compat_tied_weights_keys_read()
            self.compat_all_tied_weights_keys_default()
            self.compat_rope_init_default()

    @classmethod
    def compat_meta_model(cls, config, model_dir) -> None:
        """Compat shims a remote-code family needs before transformers imports any of its modules.

        Runs once on every build path (config, processor, model; the template's meta model calls it
        too). ``config`` is None on the config path, where it does not exist yet. Default: no-op."""
        return None

    @staticmethod
    def compat_rope_init_default() -> None:
        # 4.x remote code does ``ROPE_INIT_FUNCTIONS[rope_type]`` with rope_type='default'; 5.x moved
        # the standard case to a per-model compute_default_rope_parameters and dropped the key, so
        # the lookup raises KeyError('default'). Restore it with the same math 5.x uses there.
        import torch
        from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

        if 'default' in ROPE_INIT_FUNCTIONS:
            return

        def compute_default_rope_parameters(config, device=None, **kwargs):
            # The checkpoint's own top-level values win; 5.x copies both into rope_parameters when
            # it migrates an older config.
            rope_parameters = getattr(config, 'rope_parameters', None) or {}
            base = getattr(config, 'rope_theta', None) or rope_parameters.get('rope_theta', 10000.0)
            partial_rotary_factor = getattr(config, 'partial_rotary_factor', None)
            if partial_rotary_factor is None:
                partial_rotary_factor = rope_parameters.get('partial_rotary_factor')
            partial_rotary_factor = 1.0 if partial_rotary_factor is None else partial_rotary_factor
            dim = getattr(config, 'head_dim', None) or config.hidden_size // config.num_attention_heads
            dim = int(dim * partial_rotary_factor)
            inv_freq = 1.0 / (base**(torch.arange(0, dim, 2, dtype=torch.float) / dim))
            return inv_freq.to(device), 1.0

        ROPE_INIT_FUNCTIONS['default'] = compute_default_rope_parameters

    @staticmethod
    def compat_tied_weights_keys_read() -> None:
        # 4.x remote code declares ``_tied_weights_keys`` as a LIST of targets tied to the input
        # embeddings. 5.x reads it as a {target: source} dict inside post_init -- before any loader
        # hook runs -- so process_model's normalization is too late and construction dies with
        # ``'list' object has no attribute 'keys'``. Coerce at the read boundary, deriving the source
        # from the instance's own input embeddings rather than guessing a parameter path.
        from transformers.modeling_utils import PreTrainedModel

        # Only newer 5.x reads _tied_weights_keys as a dict via this method; versions without it
        # (e.g. 5.16.1) keep the 4.x list behavior, so there is nothing to coerce.
        origin = getattr(PreTrainedModel, 'get_expanded_tied_weights_keys', None)
        if origin is None:
            return
        if getattr(origin, '_swift_tied_list_compat', False):
            return

        def get_expanded_tied_weights_keys(self, all_submodels: bool = False):
            if isinstance(self._tied_weights_keys, list):
                try:
                    embedding = self.get_input_embeddings()
                except TypeError:
                    # Remote code may override get_input_embeddings with a non-standard signature
                    # (Step3VL StepRoboticsModel.get_input_embeddings(input_ids)); fall back to the
                    # embed_tokens module so tied-weight source derivation still works (M63).
                    embedding = next(
                        (m for name, m in self.named_modules() if name.rsplit('.', 1)[-1] == 'embed_tokens'), None)
                weight = getattr(embedding, 'weight', None)
                source = next(
                    (name for name, param in self.named_parameters(remove_duplicate=False) if param is weight), None)
                self._tied_weights_keys = {key: source for key in self._tied_weights_keys} if source else {}
            return origin(self, all_submodels=all_submodels)

        get_expanded_tied_weights_keys._swift_tied_list_compat = True
        PreTrainedModel.get_expanded_tied_weights_keys = get_expanded_tied_weights_keys

    @staticmethod
    def compat_tie_weights(config, model_dir, refs: Sequence[str] = ()) -> None:
        # 4.x remote ``tie_weights(self)`` predates 5.x's ``missing_keys``/``recompute_mapping`` args;
        # post_init calls it with recompute_mapping=False and raises TypeError. Widen the signature on
        # the remote class (delegation to the original is unchanged). ``refs`` names the classes to
        # patch (``module.Class``); the default is the auto-map model class.
        auto_map = getattr(config, 'auto_map', None) or {}
        refs = list(refs) or [
            auto_map.get('AutoModelForCausalLM') or auto_map.get('AutoModelForImageTextToText')
            or auto_map.get('AutoModel')
        ]
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        for ref in refs:
            if not ref:
                continue
            if isinstance(ref, (tuple, list)):
                ref = ref[-1]
            cls = get_class_from_dynamic_module(ref, model_dir)
            origin = cls.tie_weights
            if getattr(origin, '_swift_tie_compat', False):
                continue

            def tie_weights(self, missing_keys=None, recompute_mapping=True, _origin=origin):
                return _origin(self)

            tie_weights._swift_tie_compat = True
            cls.tie_weights = tie_weights

    @staticmethod
    def compat_torch_fx_flag() -> None:
        # 4.x-era remote modeling files import is_torch_fx_available at module scope and transformers
        # 5.x removed it. Every entry that can resolve a dynamic module needs the shim in its OWN
        # process: build_config runs driver-side, build_model actor-side.
        import transformers.utils.import_utils as import_utils

        if not hasattr(import_utils, 'is_torch_fx_available'):
            import_utils.is_torch_fx_available = lambda: True

    @staticmethod
    def compat_all_tied_weights_keys_default() -> None:
        # transformers 5.x assigns all_tied_weights_keys in PreTrainedModel.__init__ and then reads it
        # unguarded (tie_weights, _finalize_model_loading). Remote classes whose __init__ skips
        # super().__init__ (MiniCPMV, Ovis2_5, the navit Siglip towers, MonkeyOCRv2's vision tower) never
        # get that instance attribute; the empty class default reads as "no tied weights" at every site.
        if not hasattr(PreTrainedModel, 'all_tied_weights_keys'):
            PreTrainedModel.all_tied_weights_keys = {}

    @staticmethod
    def compat_carry_dtype_on_config(config: PretrainedConfig, kwargs: Dict[str, Any]) -> None:
        # Remote ``__init__(self, config)`` constructors take no dtype kwarg, but from_pretrained forwards
        # one (either spelling) and the constructor raises TypeError. Carry the dtype on the config instead.
        dtype = kwargs.pop('dtype', None)
        if dtype is None:
            dtype = kwargs.pop('torch_dtype', None)
        else:
            kwargs.pop('torch_dtype', None)
        if dtype is not None:
            config.torch_dtype = dtype

    @staticmethod
    def compat_cast_module_inputs(modules, dtype) -> None:
        """Forward pre-hooks casting the modules' floating tensor arguments to ``dtype``.

        Remote submodules that sit outside the transformers cast path (a fused MoE block, a resampler,
        a LoRA base layer) receive activations in another dtype than their weights and raise.
        """
        import torch

        def pre_hook(module, args, kwargs=None):
            cast = (lambda arg: arg.to(dtype)
                    if torch.is_tensor(arg) and arg.is_floating_point() and arg.dtype != dtype else arg)
            return tuple(cast(arg) for arg in args), kwargs or {}

        for module in modules:
            module.register_forward_pre_hook(pre_hook, with_kwargs=True)

    @staticmethod
    def compat_legacy_flash_attn_flag(model_dir: str, config: PretrainedConfig) -> None:
        # transformers 5.16 renamed the FA2 capability flag _supports_flash_attn_2 -> _supports_flash_attn
        # and its attention gate reads only the new name. Remote checkpoints declaring just the legacy
        # flag (Ling-3's BailingMoeV3 base, MiniCPM-V's navit SiglipVisionTransformer, Kimi-K2) are refused
        # at load with "does not support Flash Attention 2 yet". Mirror the legacy declaration onto the new
        # name on the declaring remote class, scanning the auto-map leaf's MRO and its module globals (which
        # hold imported sibling vision towers). Only when the checkpoint claims the legacy flag and the new
        # one is unset there; never invent support, never touch native classes. Idempotent.
        import sys

        auto_map = getattr(config, 'auto_map', None) or {}
        reference = auto_map.get('AutoModelForCausalLM') or auto_map.get('AutoModel')
        if not reference:
            return
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        try:
            model_cls = get_class_from_dynamic_module(reference, model_dir, local_files_only=True)
        except Exception:  # noqa: BLE001
            # Best effort: the real load below fails on the same cause and reports it.
            return
        candidates = list(model_cls.__mro__)
        module = sys.modules.get(model_cls.__module__)
        if module is not None:
            candidates += [v for v in vars(module).values() if isinstance(v, type) and issubclass(v, PreTrainedModel)]
        for klass in candidates:
            if not klass.__module__.startswith('transformers_modules'):
                continue
            if klass.__dict__.get('_supports_flash_attn_2',
                                  False) and not klass.__dict__.get('_supports_flash_attn', False):
                klass._supports_flash_attn = True

    def build_config(self, model_dir: str, **kwargs) -> PretrainedConfig:
        from swift.dev.utils.hf_config import make_remote_code_config_picklable

        self._apply_trust_remote_code(kwargs)
        # Shims the remote code needs before any of its modules import; the config does not exist yet.
        self.compat_meta_model(None, model_dir)
        if self.config_cls:
            config = _import_candidates(self.config_cls, type(self), 'config_cls').from_pretrained(model_dir, **kwargs)
        else:
            from swift.dev.utils import HfConfigFactory

            config = HfConfigFactory.load_hf_config(
                model_dir, trust_remote_code=kwargs.get('trust_remote_code', False), revision=kwargs.get('revision'))
            if config is None:
                config = AutoConfig.from_pretrained(model_dir, **kwargs)
        # Remote-code configs must rebuild inside the receiving ray actor, not pickle the
        # driver-only transformers_modules class by reference.
        return make_remote_code_config_picklable(config, model_dir, revision=kwargs.get('revision'))

    def build_processor(self, model_dir: str, config: PretrainedConfig, **kwargs):
        self._apply_trust_remote_code(kwargs)
        self.compat_meta_model(config, model_dir)
        if self.processor_cls:
            processor_cls = _import_candidates(self.processor_cls, type(self), 'processor_cls')
        elif os.path.exists(os.path.join(model_dir, 'preprocessor_config.json')) or os.path.exists(
                os.path.join(model_dir, 'processor_config.json')):
            # A multimodal checkpoint ships a (pre)processor config; a plain LLM ships only a tokenizer.
            processor_cls = AutoProcessor
        else:
            processor_cls = AutoTokenizer
        return processor_cls.from_pretrained(model_dir, **kwargs)

    @classmethod
    def resolve_model_cls(cls, config=None) -> type:
        """The transformers class this family loads with, resolved from :attr:`model_cls`.

        Split out of :meth:`build_model` so callers needing the class itself (weightless
        ``from_config``, ``isinstance`` checks) share the one lazy-import rule. ``config`` lets a
        family with two checkpoint layouts resolve the layout-correct class. Resolution is lazy and
        happens on whichever process builds the model; failure raises ``ImportError`` naming the
        declared candidates.
        """
        assert cls.model_cls is not None, f'{cls.__name__} must declare `model_cls`.'
        return _import_candidates(cls.model_cls, cls, 'model_cls')

    def _resolve_load_model_cls(self, config=None) -> type:
        if self._load_model_cls is not None:
            return _import_candidates(self._load_model_cls, type(self), 'model_cls')
        return self.resolve_model_cls(config)

    @classmethod
    def from_model_dir(cls, model_dir: str):
        """Rebuild a family loader from its class name inside a sampler worker."""
        return cls(LoaderModelInfo(model_type=cls.model_type, model_dir=model_dir))

    def prepare(
        self,
        model_dir: str,
        *,
        trust_remote_code: Optional[bool] = None,
        revision: Optional[str] = None,
        torch_dtype: Optional[torch.dtype] = None,
        attn_implementation: Optional[str] = None,
        rope_scaling: Optional[Any] = None,
        max_model_len: Optional[int] = None,
    ) -> Tuple[PretrainedConfig, Any]:
        """Build the config and then the processor of ``model_dir``: the sequence every consumer replays.

        Runs under the serialized remote-code module cache; the family's ``build_config`` /
        ``process_config`` / ``build_processor`` / ``process_tokenizer`` hooks run in that order,
        with the dtype / attention-implementation write into the (vision sub-)config in between.

        ``trust_remote_code=None`` lets the family's declaration decide; an explicit bool wins.
        ``torch_dtype`` / ``attn_implementation`` are the caller's resolved choices; ``None`` leaves
        what the checkpoint declares.
        """
        from twinkle.patch import apply_context

        from swift.dev.patch.transformers_dynamic_module import TransformersDynamicModulePatch

        kwargs = {} if trust_remote_code is None else {'trust_remote_code': trust_remote_code}
        self._apply_trust_remote_code(kwargs)
        with apply_context(None, TransformersDynamicModulePatch()):
            config = self.process_config(self.build_config(model_dir, revision=revision, **kwargs))
            self.postprocess_load_config(
                config,
                torch_dtype=torch_dtype,
                attn_impl=attn_implementation,
                trust_remote_code=bool(kwargs.get('trust_remote_code')))
            # A requested rope override must be written before the model builds so it initializes
            # with the right position encoding; applying it here keeps the sampler config identical.
            if rope_scaling is not None or max_model_len is not None:
                from types import SimpleNamespace

                from swift.dev.builder.model import _apply_rope_scaling
                _apply_rope_scaling(config, SimpleNamespace(rope_scaling=rope_scaling, max_model_len=max_model_len))
            processor = self.process_tokenizer(self.build_processor(model_dir, config, revision=revision, **kwargs))
        return config, processor

    @staticmethod
    def resolve_hf_attn_impl(attn_impl: Optional[str]) -> Optional[str]:
        """Map dev's ``attn_impl`` alias to the spelling transformers' ``from_pretrained`` accepts.

        ``flash_attn`` maps to ``flash_attention_2``; other values pass through unchanged. Both the
        config write and the explicit ``attn_implementation`` kwarg must resolve it, since the kwarg
        overrides the config inside ``from_pretrained``.
        """
        if attn_impl in {'flash_attn', 'flash_attention_2'}:
            return 'flash_attention_2'
        return attn_impl

    @classmethod
    def postprocess_load_config(cls, config, *, torch_dtype=None, attn_impl=None, trust_remote_code=False) -> None:
        """Raw-load config fixups the family's ``process_config`` does not cover: inference-ignore
        keys, the resolved dtype (vision sub-configs included), AWQ loading compat, the 4.x
        rope-scaling compat and the attention-implementation write.

        ``trust_remote_code`` says whether the checkpoint's own modeling code will build the model;
        it decides the rope-scaling step (see :meth:`_compat_rope_scaling`).
        """
        from twinkle.patch.awq import apply_awq_compat

        from swift.dev.utils import HfConfigFactory

        apply_awq_compat(config)
        cls._compat_rope_scaling(config, remote_code=trust_remote_code)
        if getattr(config, 'auto_map', None):
            ModelLoader.compat_dynamic_cache_legacy()
            # Some 4.x remote-code configs never declare pad_token_id but their modeling reads it in
            # __init__; 5.x raises instead of returning None. Default it to eos; native configs carry it.
            if getattr(config, 'pad_token_id', None) is None:
                config.pad_token_id = getattr(config, 'eos_token_id', None)
        if not hasattr(config, 'keys_to_ignore_at_inference'):
            config.keys_to_ignore_at_inference = []
        if 'past_key_values' not in config.keys_to_ignore_at_inference:
            config.keys_to_ignore_at_inference.append('past_key_values')
        if torch_dtype is not None:
            HfConfigFactory.set_config_attr(config, 'torch_dtype', torch_dtype, include_vit=True)
        HfConfigFactory.compat_zero3(config)
        if attn_impl:
            use_flash_attn = attn_impl in {'flash_attn', 'flash_attention_2'}
            resolved = ModelLoader.resolve_hf_attn_impl(attn_impl)
            for key in ('_attn_implementation', 'attn_implementation', 'llm_attn_implementation'):
                HfConfigFactory.set_config_attr(config, key, resolved, include_vit=True, ensure_set=False)
            for key in ('_flash_attn_2_enabled', 'use_flash_attn', '_use_flash_attention_2'):
                HfConfigFactory.set_config_attr(config, key, use_flash_attn, include_vit=True, ensure_set=False)

    @classmethod
    def _compat_rope_scaling(cls, config, remote_code: bool) -> None:
        """Restore the checkpoint's RoPE-scaling intent across the transformers 4.x -> 5.x key rename.

        5.x injects ``{'rope_type': 'default', ...}`` even when the checkpoint declared
        ``rope_scaling=None``; remote code written for 4.x reads ``rope_scaling['type']`` and only
        understands ``'linear'``/``'dynamic'``. Revert the injected default to ``None`` and alias
        ``type`` <-> ``rope_type`` for real scaling.

        Only remote-code configs (``auto_map`` present) are touched: native models subscript the
        scaling dict unconditionally and would crash on None. The revert also needs ``remote_code``:
        a model built without the checkpoint's code, or one whose family declares
        ``keeps_rope_parameters``, has a native rotary layer that reads the dict during construction.
        """
        from swift.dev.utils import HfConfigFactory

        if not getattr(config, 'auto_map', None):
            return
        rope = HfConfigFactory.get_config_attr(config, 'rope_scaling')
        if not isinstance(rope, dict):
            return
        rope = dict(rope)
        rope_type = rope.get('rope_type', rope.get('type'))
        if rope_type == 'default' and 'factor' not in rope:
            # A per-layer-type mapping (LFM3's {'full_attention': {...}, 'sliding_attention': {...}}) is
            # 5.x-style remote code reading ``rope_parameters``, which aliases ``rope_scaling``: nulling
            # it hands that code None. Only the flat injected 4.x default is reverted.
            if any(isinstance(v, dict) for v in rope.values()):
                return
            # ``mrope_section`` (PaddleOCR-VL / ERNIE-VL) is a layout descriptor, not rope-init math:
            # the remote attention subscripts it unconditionally, so nulling hands it None. Only the
            # keys the default initializer itself consumes count as the injected 4.x default.
            if set(rope) - {'rope_type', 'type', 'rope_theta', 'partial_rotary_factor'}:
                return
            theta = rope.get('rope_theta')
            if theta is not None and HfConfigFactory.get_config_attr(config, 'rope_theta') is None:
                HfConfigFactory.set_config_attr(config, 'rope_theta', theta)
            # 5.x makes rope_scaling a property ALIAS of rope_parameters, so nulling one nulls both.
            if remote_code and not cls.keeps_rope_parameters:
                HfConfigFactory.set_config_attr(config, 'rope_scaling', None)
            return
        if rope_type is not None:
            rope.setdefault('type', rope_type)
            rope.setdefault('rope_type', rope_type)
        HfConfigFactory.set_config_attr(config, 'rope_scaling', rope)

    @staticmethod
    def init_generation_config(model, model_dir: str) -> None:
        """Load ``generation_config.json`` when the model has none; fix the do_sample/temperature clash."""
        from transformers import GenerationConfig

        path = os.path.join(model_dir, 'generation_config.json')
        if getattr(model, 'generation_config', None) is None:
            model.generation_config = GenerationConfig.from_pretrained(model_dir) if os.path.isfile(path) else None
        generation_config = getattr(model, 'generation_config', None)
        if generation_config is not None and hasattr(generation_config, 'do_sample'):
            # A zero temperature with do_sample=True is contradictory; align the trio so greedy
            # decoding does not warn on every generate call.
            if generation_config.temperature == 0:
                generation_config.do_sample = False
            # transformers 5 leaves do_sample None when the checkpoint omits it, and its save-time
            # validation rejects sampling params unless do_sample is True -- so None needs the same
            # repair as an explicit False.
            if not generation_config.do_sample:
                generation_config.do_sample = False
                generation_config.temperature = 1.0
                generation_config.top_p = 1.0
                generation_config.top_k = 50

    @staticmethod
    def compat_check_model_inputs():
        """Let ``check_model_inputs`` accept both the 4.x ``@deco()`` factory and the 5.x plain decorator.

        Idempotent. Patching ``transformers.utils.generic`` is sufficient (the only module holding
        the symbol on 5.5) and must run before third-party code binds the name via
        ``from ... import check_model_inputs``.
        """
        import transformers.utils.generic as generic

        origin = getattr(generic, 'check_model_inputs', None)
        if origin is None or getattr(origin, '_swift_compat', False):
            return

        def check_model_inputs(*args, **kwargs):
            if len(args) == 1 and not kwargs and callable(args[0]):
                return origin(args[0])  # bare @check_model_inputs
            return lambda func: origin(func)  # @check_model_inputs(...)

        check_model_inputs._swift_compat = True
        generic.check_model_inputs = check_model_inputs

    @staticmethod
    def compat_dynamic_cache_legacy() -> None:
        """Restore the legacy ``DynamicCache`` tuple API for transformers 4.x remote-code models.

        5.x removed ``from_legacy_cache`` / ``to_legacy_cache``, which 4.x remote-code modeling calls
        on the forward path. Re-add them via the surviving ``update(key, value, layer_idx)`` API and
        the 5.x ``layers[*].keys/values`` storage. ``from_legacy_cache(None)`` returns an empty cache
        (not None) so ``to_legacy_cache()`` always has a Cache to call. Idempotent; native 5.x models
        never call either method.
        """
        from transformers.cache_utils import DynamicCache

        if not hasattr(DynamicCache, 'from_legacy_cache'):

            @classmethod
            def from_legacy_cache(cls, past_key_values):
                cache = cls()
                if past_key_values is None:
                    return cache
                for layer_idx, layer in enumerate(past_key_values):
                    cache.update(layer[0], layer[1], layer_idx)
                return cache

            DynamicCache.from_legacy_cache = from_legacy_cache

        if not hasattr(DynamicCache, 'to_legacy_cache'):

            def to_legacy_cache(self):
                legacy = tuple((layer.keys, layer.values) for layer in self.layers if layer.is_initialized)
                return legacy or None

            DynamicCache.to_legacy_cache = to_legacy_cache

        if not hasattr(DynamicCache, 'get_usable_length'):

            def get_usable_length(self, new_seq_length, layer_idx=0):
                return self.get_seq_length(layer_idx)

            DynamicCache.get_usable_length = get_usable_length

        if not hasattr(DynamicCache, 'get_max_length'):
            # 4.x DynamicCache has no get_max_length, but 4.x remote code calls it expecting the
            # unbounded cap as None (any non-None value is treated as a real mask crop). Provide it.
            def get_max_length(self, *args, **kwargs):
                return None

            get_max_length._swift_unbounded_none = True
            DynamicCache.get_max_length = get_max_length
        elif not getattr(DynamicCache.get_max_length, '_swift_unbounded_none', False):
            origin_get_max_length = DynamicCache.get_max_length

            def get_max_length(self, *args, **kwargs):
                # Same -1 -> None contract as get_max_cache_shape below, on the accessor 4.x remote
                # code actually calls: it treats any non-None cap as real and crops the mask with
                # attention_mask[:, -max_cache_length:], so -1 slices off the FIRST token and the
                # mask ends up one narrower than input_ids. Only DynamicCache is overridden; the
                # native callers that do arithmetic on the result are all StaticCache-guarded.
                length = origin_get_max_length(self, *args, **kwargs)
                return None if length == -1 else length

            get_max_length._swift_unbounded_none = True
            DynamicCache.get_max_length = get_max_length

        if (hasattr(DynamicCache, 'get_max_cache_shape')
                and not getattr(DynamicCache.get_max_cache_shape, '_swift_unbounded_none', False)):
            origin_get_max_cache_shape = DynamicCache.get_max_cache_shape

            def get_max_cache_shape(self, *args, **kwargs):
                # 5.x reports "unbounded" as -1 where 4.x returned None. 4.x remote code treats any
                # non-None value as a real cap: torch.tensor(-1) is 0-dim, so torch.min(that, past_len)
                # binds past_len to the `dim` overload and returns a namedtuple, which then fails
                # `cache_length + input_ids.shape[1]`. Restore the None contract.
                shape = origin_get_max_cache_shape(self, *args, **kwargs)
                return None if shape == -1 else shape

            get_max_cache_shape._swift_unbounded_none = True
            DynamicCache.get_max_cache_shape = get_max_cache_shape

        if not hasattr(DynamicCache, 'seen_tokens'):
            # 4.x remote code reads cache.seen_tokens for the past length; 5.x dropped the attribute
            # in favour of get_seq_length().
            DynamicCache.seen_tokens = property(lambda self: self.get_seq_length())

    def build_model(self, model_dir: str, config: PretrainedConfig, processor, **kwargs) -> PreTrainedModel:
        from twinkle.patch.awq import apply_awq_compat

        from swift.dev.builder.model import _patch_tp_plan

        apply_awq_compat(config)
        self._apply_trust_remote_code(kwargs)
        self.compat_meta_model(config, model_dir)
        import transformers
        from packaging.version import Version
        if Version(transformers.__version__) >= Version('5.25'):
            try:
                from modelscope_hub.kernels import patch_kernels_hub
                patch_kernels_hub()
                import kernels._internals.hf_hub as kernels_hf_hub
                if not kernels_hf_hub._get_hf_api.__module__.startswith('modelscope_hub'):
                    kwargs['use_kernels'] = False
            except (ImportError, AttributeError):
                kwargs['use_kernels'] = False
        # Map the sampler engine's raw experts_impl to from_pretrained's experts_implementation; the
        # training builder pre-maps it, so its experts_implementation kwarg passes through untouched.
        experts_impl = kwargs.pop('experts_impl', None)
        if experts_impl is not None:
            from swift.dev.builder.model import _forward_experts_impl
            _forward_experts_impl(kwargs, experts_impl)
        model_cls = self._resolve_load_model_cls(config)
        self.compat_legacy_flash_attn_flag(model_dir, config)
        # A None tp_plan breaks from_pretrained, and WORLD_SIZE makes transformers infer one under
        # multi-device torchrun; guard + context here so builder and sampler load identically.
        if hasattr(model_cls, '_tp_plan'):
            model_cls._tp_plan = model_cls._tp_plan or {}
        with _patch_tp_plan():
            model = model_cls.from_pretrained(model_dir, config=config, **kwargs)
        if self.is_multimodal:
            expose_nested_multimodal_attrs(model)
        return model

    def build_model_from_config(self, config: PretrainedConfig, processor, **kwargs) -> PreTrainedModel:
        """Build the same family without loading weights; Twinkle owns the meta context."""
        if (type(self).build_model is not ModelLoader.build_model
                and type(self).build_model_from_config is ModelLoader.build_model_from_config):
            raise ValueError(f'{type(self).__name__} overrides build_model(); implement build_model_from_config() '
                             'with the same construction adaptations before enabling memory_efficient_init.')
        model_cls = self._resolve_load_model_cls(config)
        self._apply_trust_remote_code(kwargs)
        # _from_config only READS allow_all_kernels and never pops it, so the flag would also reach the
        # remote model's __init__, which rejects unknown kwargs. Enter the hub-kernel trust here instead.
        allow_all_kernels = kwargs.pop('allow_all_kernels', False)
        if allow_all_kernels:
            from transformers.integrations.hub_kernels import allow_all_hub_kernels

            kernel_trust = allow_all_hub_kernels()
        else:
            kernel_trust = contextlib.nullcontext()
        if self._model_info is not None:
            self.compat_legacy_flash_attn_flag(self._model_info.model_dir, config)
        with kernel_trust:
            if hasattr(model_cls, 'from_config'):
                model = model_cls.from_config(config, **kwargs)
            else:
                model = model_cls._from_config(config, **kwargs)
        if self.is_multimodal:
            expose_nested_multimodal_attrs(model)
        return model

    def process_config(self, config):
        return config

    def process_tokenizer(self, tokenizer):
        self.compat_forced_metaspace(tokenizer, getattr(self.model_info, 'model_dir', '') or '')
        return tokenizer

    @staticmethod
    def compat_forced_metaspace(tokenizer, model_dir: str) -> None:
        """Restore a checkpoint's own pre-tokenizer when the tokenizer class forced Metaspace.

        transformers 5.x merged the slow/fast Llama tokenizers into one ``LlamaTokenizer`` whose
        ``__init__`` unconditionally rebuilds the backend with a Metaspace pre-tokenizer and a
        ``Replace('▁', ' ')`` decoder. A checkpoint that ships only ``tokenizer.json`` with a
        byte-level split (deepseek-moe-16b-chat) then encodes every non-ASCII character to nothing:
        the prompt collapses to its ASCII skeleton, so generation no longer depends on the prompt.
        Genuine sentencepiece checkpoints declare Metaspace in their own file, so this is a no-op
        for them. The tokenizer is reclassed as the generic fast tokenizer so a reload does not
        re-enter LlamaTokenizer's forced rebuild.
        """
        path = os.path.join(model_dir, 'tokenizer.json')
        backend = getattr(tokenizer, 'backend_tokenizer', None)
        if backend is None or not os.path.isfile(path):
            return
        if type(backend.pre_tokenizer).__name__ != 'Metaspace':
            return
        from tokenizers import Tokenizer

        reference = Tokenizer.from_file(path)
        if reference.pre_tokenizer is None or type(reference.pre_tokenizer).__name__ == 'Metaspace':
            return
        for part in ('normalizer', 'pre_tokenizer', 'decoder'):
            setattr(backend, part, getattr(reference, part))
        # Reload must not re-enter LlamaTokenizer's forced Metaspace rebuild.
        from transformers import PreTrainedTokenizerFast

        tokenizer.__class__ = PreTrainedTokenizerFast

    def process_model(self, model):
        # twinkle's TransformersModel owns the actor-side load and calls process_model, not
        # finalize_load, so the generation-config repair has to ride here too: a checkpoint shipping
        # temperature/top_p without do_sample otherwise fails save-time validation after training
        # has already succeeded.
        self.init_generation_config(model, getattr(model.config, '_name_or_path', '') or '')
        self.compat_tied_weights_keys(model)
        self.compat_non_persistent_buffers(model)
        self.compat_remote_prepare_position_ids(model)
        return model

    @staticmethod
    def compat_remote_prepare_position_ids(model) -> None:
        """Let 4.x remote code own ``position_ids`` during generation, as it did before 5.x.

        5.x ``generate`` pre-computes a full-width ``position_ids`` and relies on
        ``prepare_inputs_for_generation`` to slice it to the unprocessed tokens (the default
        implementation does). Remote code written for 4.x only slices the ``position_ids`` it
        computes itself, so the injected tensor reaches the rotary embedding at full width and
        broadcasts the query/key states back up to the whole sequence. InternLM2 additionally
        derives ``cache_position`` from ``position_ids.shape[-1]``, so one stale width corrupts both.

        Only a 2D tensor wider than the unprocessed tokens is dropped -- that is exactly the broken
        case. 3D (mrope) positions carry layout the remote code cannot recompute, and prefill already
        matches, so both are left alone. Native models use the default prepare, which slices.
        """
        from transformers.generation.utils import GenerationMixin

        config = getattr(model, 'config', None)
        if not getattr(config, 'auto_map', None) or getattr(config, 'is_encoder_decoder', False):
            return
        prepare = getattr(model, 'prepare_inputs_for_generation', None)
        if prepare is None or getattr(prepare, '_swift_pos_ids_restored', False):
            return
        if getattr(prepare, '__func__', None) is GenerationMixin.prepare_inputs_for_generation:
            return

        def wrapper(*args, **kwargs):
            pos = kwargs.get('position_ids')
            ids = kwargs.get('input_ids', args[0] if args else None)
            cache = kwargs.get('past_key_values')
            get_seq_length = getattr(cache, 'get_seq_length', None)
            if pos is not None and pos.dim() == 2 and ids is not None and get_seq_length is not None:
                unprocessed = ids.shape[-1] - get_seq_length()
                if 0 < unprocessed < pos.shape[-1]:
                    kwargs = {k: v for k, v in kwargs.items() if k != 'position_ids'}
            return prepare(*args, **kwargs)

        wrapper._swift_pos_ids_restored = True
        model.prepare_inputs_for_generation = wrapper

    @staticmethod
    def compat_non_persistent_buffers(model) -> None:
        """Recompute rotary ``inv_freq`` buffers that 5.x meta loading left uninitialized.

        ``modeling_utils._load_state_dict_into_meta_model`` refills every non-persistent buffer with
        ``torch.empty_like`` and relies on ``_initialize_missing_keys`` -> ``_init_weights`` to give
        it a real value. Remote code written for 4.x only initializes Linear/Embedding there, so the
        rotary ``inv_freq`` keeps whatever was in that memory: sometimes NaN (loss goes NaN while the
        run still exits 0), sometimes finite garbage (silently wrong positions). Native 5.x models
        recompute it themselves, so only ``auto_map`` checkpoints are touched.

        The formula is the one these remote rotary classes use in ``__init__``; the linear/dynamic
        subclasses inherit it and only override ``forward``, so recomputing is exact for them.
        """
        import torch

        if not getattr(getattr(model, 'config', None), 'auto_map', None):
            return
        for module in model.modules():
            if 'inv_freq' not in getattr(module, '_non_persistent_buffers_set', set()):
                continue
            buf = getattr(module, 'inv_freq', None)
            if buf is None or buf.device.type == 'meta':
                continue
            rope_init_fn = getattr(module, 'rope_init_fn', None)
            dim, base = getattr(module, 'dim', None), getattr(module, 'base', None)
            if rope_init_fn is not None and getattr(module, 'config', None) is not None:
                # The module's own initializer carries the scaling semantics (a linear/dynamic
                # subclass overrides forward only); the dim/base formula below is the unscaled one.
                inv_freq, _ = rope_init_fn(module.config, buf.device)
            elif dim is not None and base is not None:
                inv_freq = 1.0 / (base**(torch.arange(0, dim, 2, dtype=torch.float, device=buf.device) / dim))
            else:
                continue
            module.register_buffer('inv_freq', inv_freq.to(buf.dtype), persistent=False)
            # 4.x-style rotary classes cache cos/sin from inv_freq. Rebuild through the module's own
            # setter so the scaling subclass's formula is used, not a re-derivation here.
            cached = getattr(module, 'cos_cached', None)
            setter = getattr(module, '_set_cos_sin_cache', None)
            if cached is None or setter is None or cached.device.type == 'meta':
                continue
            seq_len = getattr(module, 'max_seq_len_cached', None) or getattr(module, 'max_position_embeddings',
                                                                             None) or cached.shape[0]
            setter(seq_len=seq_len, device=cached.device, dtype=cached.dtype)
        # Vision towers register integer position_ids as a non-persistent buffer (CLIP's
        # arange(num_positions)). 5.x meta loading leaves it uninitialized garbage that the float-only
        # guard below misses, so the position-embedding gather indexes out of bounds. Rebuild it from
        # the embedding's row count, matching the remote __init__.
        for module in model.modules():
            if 'position_ids' not in getattr(module, '_non_persistent_buffers_set', set()):
                continue
            pid = getattr(module, 'position_ids', None)
            emb = getattr(module, 'position_embedding', None)
            if pid is None or emb is None or pid.device.type == 'meta' or torch.is_floating_point(pid):
                continue
            if pid.numel() == emb.num_embeddings:
                module.register_buffer(
                    'position_ids',
                    torch.arange(emb.num_embeddings, device=pid.device, dtype=pid.dtype),
                    persistent=False)
        left = [
            name for name, buf in model.named_buffers()
            if buf.is_floating_point() and buf.device.type != 'meta' and not torch.isfinite(buf).all()
        ]
        if left:
            raise ValueError(
                f'Non-finite buffers remain after load: {left[:8]} ({len(left)} total). The checkpoint\'s remote '
                'code does not initialize them and training would silently produce NaN losses.')

    @staticmethod
    def compat_tied_weights_keys(model) -> None:
        """Normalize the 4.x list form of ``_tied_weights_keys`` to the dict 5.x save walks.

        Remote code written for 4.x declares e.g. ``["output.weight"]``; transformers 5.x
        ``_get_tied_weight_keys`` calls ``.keys()`` on it and save dies with
        ``'list' object has no attribute 'keys'``. With tying disabled the list names nothing that
        is actually tied, so the empty dict is the faithful 5.x form. An instance attribute shadows
        the class declaration without mutating remote code shared by other checkpoints.
        """
        if getattr(getattr(model, 'config', None), 'tie_word_embeddings', False):
            return
        for module in model.modules():
            if isinstance(getattr(module, '_tied_weights_keys', None), list):
                module._tied_weights_keys = {}

    @staticmethod
    def finalize_load(model, processor, info, model_dir, *, new_special_tokens=None, pad_token_id=None):
        """Post-build steps shared by the training builder and the transformers sampler engine.

        Grow the encoding tokenizer with new special tokens, normalize pad/eos, attach
        ``model_info`` / ``model_meta`` / ``model_dir`` to processor and model, initialize
        ``generation_config`` and write ``pad_token_id``. ``model=None`` finalizes the processor
        alone. ``new_special_tokens=None`` resolves them from the checkpoint ``args.json``; a list,
        even empty, is the caller's own. Returns the resolved pad id.
        """
        from types import SimpleNamespace

        from swift.dev.builder.model import _add_special_tokens_or_refuse, _normalize_pad_eos
        from swift.dev.template.processor import unwrap_tokenizer
        from swift.dev.utils import HfConfigFactory

        if new_special_tokens is None:
            new_special_tokens = ModelLoader._checkpoint_new_special_tokens(model_dir)
        if pad_token_id is None:
            pad_token_id = _normalize_pad_eos(processor)
        if new_special_tokens:
            num_new = _add_special_tokens_or_refuse(unwrap_tokenizer(processor), new_special_tokens)
            if num_new:
                logger.info('Added %s new special tokens to the encoding processor.', num_new)
        processor.model_info = info
        candidate_templates = [template for template in (info.template, ) if template] or ['dummy']
        processor.model_meta = SimpleNamespace(
            template=info.template or 'dummy',
            candidate_templates=candidate_templates,
            model_type=info.model_type,
            is_multimodal=info.is_multimodal,
            tags=info.tags,
        )
        if model is not None:
            model.model_info = info
            model.model_meta = info
            model.model_dir = model_dir
            ModelLoader.init_generation_config(model, model_dir)
            HfConfigFactory.set_config_attr(model.config, 'pad_token_id', pad_token_id)
        return pad_token_id

    @staticmethod
    def checkpoint_load_args(model_dir) -> Dict[str, Any]:
        """The load-affecting keys a checkpoint persisted in its flat ``args.json``, so a sampler
        engine without ModelConfig reaches ``prepare`` / ``finalize_load`` with training-side values.
        Reading the checkpoint format stays here (swift business), never in twinkle's engine."""
        path = os.path.join(model_dir, 'args.json')
        if not os.path.isfile(path):
            return {}
        with open(path, encoding='utf-8') as file:
            args = json.load(file)
        return {
            key: args[key]
            for key in ('new_special_tokens', 'rope_scaling', 'max_model_len', 'experts_impl') if key in args
        }

    @staticmethod
    def _checkpoint_new_special_tokens(model_dir) -> List[str]:
        """The training new special tokens from a checkpoint's ``args.json``; ``.txt`` entries expand."""
        tokens: List[str] = []
        for token in ModelLoader.checkpoint_load_args(model_dir).get('new_special_tokens') or []:
            if token.endswith('.txt') and os.path.isfile(token):
                with open(token, encoding='utf-8') as file:
                    tokens.extend(file.read().split())
            else:
                tokens.append(token)
        return tokens

    def prepare_model_for_training(self, model, strategy) -> None:
        """Finalize family-local placement after tuning and before distributed wrapping."""

    def build_multimodal_graph_adapter(self, processor, config):
        # The adapter only injects image dummies, so the gate is structural: the family declares an aligner
        # and the processor can actually hand over images. Tags stay documentation-only.
        if not self.is_multimodal or not self.model_arch.aligner:
            return None
        image_token_id = getattr(config, 'image_token_id', None) or getattr(processor, 'image_token_id', None)
        if image_token_id is None or getattr(processor, 'image_processor', None) is None:
            return None
        from ..keep_alive import MediaGraphPath, MultimodalGraphAdapter

        path = MediaGraphPath(
            name='vision',
            media_type='image',
            input_keys=('pixel_values', 'pixel_values_videos'),
            tower_paths=tuple(self.model_arch.vision_tower),
            aligner_paths=tuple(self.model_arch.aligner),
        )
        return MultimodalGraphAdapter((path, ), processor, image_token_id)

    @staticmethod
    def delegate_to_submodel(model, submodel_name: str, func_list: Optional[List[str]] = None) -> None:
        """Proxy a wrapper model's top-level methods to its inner LLM sub-module.

        Thin MLLM wrappers have no usable ``forward`` / ``generate`` / ``get_input_embeddings``;
        those calls must forward to the sub-module (``model.llm``, ``model.language_model``, ...).
        Called from a subclass ``process_model``; ``func_list`` defaults to generate /
        get_input_embeddings / gradient_checkpointing_enable / forward.
        """
        from functools import wraps
        from types import MethodType

        if func_list is None:
            func_list = ['generate', 'get_input_embeddings', 'gradient_checkpointing_enable', 'forward']
        submodel = getattr(model, submodel_name)

        def _make(func_name: str):
            _old_func = getattr(submodel, func_name).__func__

            @wraps(_old_func)
            def _new_func(self, *args, **kwargs):
                return _old_func(submodel, *args, **kwargs)

            return _new_func

        for key in func_list:
            setattr(model, key, MethodType(_make(key), model))

    @staticmethod
    def apply_z3_leaf_modules(model, moe_block: List[str]) -> None:
        """Mark a MoE sparse/expert block as a DeepSpeed ZeRO-3 leaf module.

        ZeRO-3 re-gathers parameters per submodule forward; only a token-dependent subset of experts
        runs, so the whole block must be one leaf or ZeRO-3 deadlocks on the experts that stay dark.
        ``moe_block`` holds leaf *class names*, matched against ``type(module).__name__`` -- this works
        for remote-code blocks with no static import path, and does not catch a dense sibling sharing
        the same attribute name.

        Call from the ZeRO-3 strategy setup, before ``deepspeed.initialize`` partitions parameters.
        Do NOT gate on transformers' ``is_deepspeed_zero3_enabled()``: without an HF Trainer that
        global stays False and the leaf setting would be silently skipped.
        """
        if not moe_block:
            return
        leaves = set(moe_block)
        classes = {type(module) for module in model.modules() if type(module).__name__ in leaves}
        if not classes:
            return
        from deepspeed.utils import set_z3_leaf_modules

        set_z3_leaf_modules(model, list(classes))
