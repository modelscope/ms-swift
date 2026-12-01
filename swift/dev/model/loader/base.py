# Copyright (c) ModelScope Contributors. All rights reserved.
"""What a checkpoint is, and which named sub-modules make up which trainable part of it."""

from __future__ import annotations
import importlib
import json
import os
import platform
import re
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Literal, Optional, Sequence, Tuple, Type, Union

import torch
from transformers import AutoConfig, AutoProcessor, AutoTokenizer, PretrainedConfig, PreTrainedModel

from swift.dev.utils import get_logger
from swift.dev.utils.tags import validate_tags

logger = get_logger()

#: Families already warned about trust_remote_code this process: the warning states a
#: per-family fact, so once per family is the right cadence -- not once per checkpoint.
_TRC_WARNED_FAMILIES: set = set()

__all__ = [
    "ModelArch",
    "LoaderModelInfo",
    "ModelLoader",
    "MODEL_MAPPING",
    "get_model_loader",
    "match_model_type",
    "match_model_types_by_architectures",
    "register_model",
    "resolve_loader_cls",
    "resolve_model_info",
    "resolve_template",
]

# Fields that accept a bare string for convenience but always read back as a list.
_PART_FIELDS = ("language_model", "vision_tower", "aligner", "generator")
# Fields normalised to a list of strings on assignment. Beyond the freeze/LR "parts" above, this
# also covers `moe_block`, which is a module-name hint rather than a trainable part.
_LIST_FIELDS = _PART_FIELDS + ("moe_block",)

MODEL_MAPPING: Dict[str, Type["ModelLoader"]] = {}
# HuggingFace class name -> model_types, lazily built and invalidated on every registration.
_ARCH_MAPPING: Dict[str, List[str]] = {}


@dataclass
class ModelArch:
    """The module-name prefixes that split a checkpoint into separately-controllable parts.

    Values are *module name prefixes* exactly as they appear in ``named_parameters()`` /
    ``named_modules()`` -- not dotted templates with ``{}`` placeholders. Consumers either match with
    ``name.startswith(prefix)`` (freeze, learning-rate grouping, quantization exclusion) or resolve
    them with ``deep_getattr`` (gradient checkpointing, rollout weight splitting). A bare string is
    accepted and normalised to a one-element list, because a part legitimately lives in more than one
    place on some checkpoints (``language_model=['model.language_model', 'lm_head']``). The
    ``Union[str, List[str]]`` annotation describes what may be *written*; reads always give a list.

    All-empty is the correct value for a plain LLM: these fields describe *multimodal* partitioning,
    and every consumer reads an empty list as "no such part, treat the whole model uniformly".

    Deliberately omitted: legacy swift's ``ModelKeys`` also carried ~15 layer-path fields
    (``module_list`` / ``attention`` / ``embedding`` / ``q_proj`` / ``qkv_proj`` / ``qa_proj`` / ...).
    Their only real client was the llama-pro tuner's architecture matcher, which is not implemented
    here, so they were data every new model had to fill in and nothing ever read. Whoever needs
    per-layer access should reach for the runtime accessors (``get_decoder()``,
    ``get_output_embeddings()``, module-type scans) rather than re-adding path strings.

    Args:
        language_model: The LLM, including its output head. Drives freeze_llm, the LLM learning-rate
            group, gradient checkpointing, rollout weight splitting, and scoping a quantizer's block
            walk (use :attr:`decoder` for the latter -- it strips the head).
        vision_tower: The encoder (vision, audio, ...). Drives freeze_vit / vit_lr, and is excluded
            from quantization and from mcore conversion.
        aligner: The connector between encoder and LLM -- projector / merger / resampler. Drives
            freeze_aligner / aligner_lr, excluded from quantization.
        generator: An output generator that is not the LM head (e.g. a speech or image decoder).
            Frozen by default: it is trained by its own recipe, not by text SFT.
        lm_head: Output projection name, needed only when it is not literally ``lm_head`` (internlm2
            names it ``output``, chatglm ``transformer.output_layer``). Used to keep the head out of
            ``all-linear`` LoRA targets, so a leaf name is enough.
        moe_block: Leaf *class* name(s) of a MoE sparse/expert block (Mixtral's
            ``MixtralSparseMoeBlock``, llama4's ``Llama4TextMoe``). Not a trainable "part" -- it exists
            only so the DeepSpeed ZeRO-3 setup can mark that block as a leaf module (ZeRO-3 must not
            shard inside it). Stored as a class *name* rather than legacy's imported class so it also
            covers remote-code blocks with no static import path, and matches on class (not attribute)
            so an interleaved dense sibling under the same attribute is not caught;
            :func:`apply_z3_leaf_modules` resolves the name to the live class at load time. Empty for a
            dense model.
    """

    language_model: Union[str, List[str]] = field(default_factory=list)
    vision_tower: Union[str, List[str]] = field(default_factory=list)
    aligner: Union[str, List[str]] = field(default_factory=list)
    generator: Union[str, List[str]] = field(default_factory=list)
    lm_head: Optional[str] = None
    moe_block: Union[str, List[str]] = field(default_factory=list)

    def __setattr__(self, key: str, value) -> None:
        # Normalise on every assignment, not just in __post_init__: the annotation advertises that a
        # bare string is acceptable, so `arch.vision_tower = 'visual'` must not leave a string behind
        # for `startswith` loops to iterate character by character.
        if key in _LIST_FIELDS:
            value = [value] if isinstance(value, str) else list(value or [])
        super().__setattr__(key, value)

    @property
    def lm_head_name(self) -> str:
        """Leaf name of the output projection; ``'lm_head'`` when nothing else was registered."""
        return self.lm_head.rsplit(".", 1)[-1] if self.lm_head else "lm_head"

    @property
    def decoder(self) -> List[str]:
        """:attr:`language_model` without its output head.

        Registrations put the head inside ``language_model`` on purpose -- for freeze and LR purposes
        it belongs to the LLM side. But callers asking "where do the decoder layers live" (quantizer
        block scoping, mcore conversion) must not receive the head prefix, so the filtering lives here
        instead of an ``endswith('lm_head')`` check copy-pasted into each consumer.
        """
        head = self.lm_head_name
        return [name for name in self.language_model if not name.endswith(head)]


@dataclass
class LoaderModelInfo:
    """Everything known about one concrete checkpoint directory.

    This merges legacy swift's ``model_meta.ModelInfo`` (facts read out of ``config.json`` at load
    time) and ``ModelMeta`` (facts hand-declared per model family). Keeping them apart looked principled but the
    boundary had already leaked: ``is_multimodal`` / ``model_type`` / ``task_type`` / ``torch_dtype``
    existed on *both*, with the declared value silently merged into the detected one, so a reader could
    not tell which object was authoritative -- and the usage counts showed the ownership was de-facto
    split per field anyway (``torch_dtype`` 41 reads on info vs 1 on meta; ``is_multimodal`` 2 vs 31).
    One object, one owner per field.

    Two legacy ``ModelMeta`` fields deliberately have no counterpart here:

    - ``loader``: the :class:`ModelLoader` subclass *is* the per-family unit now, so a field pointing
      at a loader class would be self-referential.
    - ``model_groups`` (the ~1150 registered model ids): that is a *registry* concern -- it answers
      "which family does this name belong to" before anything is downloaded. It has no meaning on an
      object describing one already-resolved directory.

    Args:
        model_type: Family id. Resolved by the registry, either from the model id or by reverse lookup
            from ``architectures``; ``None`` when nothing matched and the checkpoint is loaded as a
            plain LLM.
        model_dir: Local directory holding the resolved snapshot.
        config: The raw ``PretrainedConfig``. An escape hatch, not a substitute for the fields below --
            reach for it only when a value genuinely has no home here.
        architectures: ``config.architectures`` as found on disk. Note this is the *actual* value, not
            the class-name list a family declares for reverse lookup; that list belongs to the registry.
        torch_dtype: Resolved compute dtype -- the caller's request, else a family default, else the
            checkpoint's own dtype.
        max_model_len: Maximum position count the checkpoint declares.
        quant_method: Quantization already baked into the weights, from ``config.quantization_config``.
        quant_bits: Bit width that goes with :attr:`quant_method`.
        rope_scaling: RoPE scaling config, read out and possibly overridden by the caller.
        is_moe_model: Whether the config exposes expert counts.
        is_multimodal: Whether non-text inputs are supported -- family declaration OR config detection.
            Merging the two is intentional here; what was wrong before was having both under one name
            on two objects.
        is_reward: Whether this family is a reward model, so ``num_labels`` defaults to 1.
        task_type: Training/inference head to build, e.g. ``causal_lm`` / ``seq_cls`` / ``embedding`` /
            ``reranker``. A family may pin it; otherwise it follows from ``num_labels``.
        num_labels: Output count for classification heads.
        problem_type: ``regression`` / ``single_label_classification`` /
            ``multi_label_classification``. Declared explicitly here -- legacy set it as an undeclared
            attribute, so it was invisible to ``asdict`` and to editors.
        template: Chat template id. A family may offer several (thinking / non-thinking, vendor
            re-releases sharing a structure); the registry picks one before this object is built.
        mcore_model_type: Key into the Megatron bridge's own registry, when a conversion exists.
        requires: Version constraints to check and warn about, e.g. ``['transformers>=4.49']``.
        additional_saved_files: Extra files to copy next to the weights on full-parameter save or
            merge-lora, for checkpoints whose code lives beside the config.
        tags: Descriptive labels (``vision`` / ``video`` / ``audio`` / ``coding`` / ...). Documentation
            and filtering only; no code branches on them.
    """

    # -- identity ------------------------------------------------------------------------------
    model_type: Optional[str] = None
    model_dir: str = ""
    config: Optional[PretrainedConfig] = None
    architectures: List[str] = field(default_factory=list)

    # -- read off the checkpoint ---------------------------------------------------------------
    torch_dtype: Optional[torch.dtype] = None
    max_model_len: Optional[int] = None
    quant_method: Optional[Literal["gptq", "awq", "bnb", "aqlm", "hqq", "fp8"]] = None
    quant_bits: Optional[int] = None
    rope_scaling: Optional[Dict[str, Any]] = None
    is_moe_model: bool = False
    is_multimodal: bool = False
    is_reward: bool = False

    # -- task shape ----------------------------------------------------------------------------
    task_type: Optional[str] = None
    num_labels: Optional[int] = None
    problem_type: Optional[str] = None

    # -- declared by the family ----------------------------------------------------------------
    template: Optional[str] = None
    mcore_model_type: Optional[str] = None
    requires: List[str] = field(default_factory=list)
    additional_saved_files: List[str] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)

    @property
    def model_name(self) -> str:
        """Human-readable name for API responses, recovered from :attr:`model_dir`.

        A property rather than a field set in ``__post_init__``: it is a pure function of
        ``model_dir`` and must not be able to drift away from it.
        """
        model_dir = self.model_dir
        if platform.system().lower() == "windows":
            model_dir = model_dir.replace("\\", "/")
        model_dir = model_dir.rstrip("/")
        # Hub caches bury the real name inside `.../models--org--name/snapshots/<sha>`.
        match = re.search("/models--(?:.+?--)?(.+?)/snapshots/", model_dir) or re.search(
            "/models/(?:.+?--)?(.+?)/snapshots/", model_dir
        )
        if match is not None:
            return match.group(1)
        # `___` is how modelscope's snapshot_download escapes a dot in a directory name.
        return model_dir.rsplit("/", 1)[-1].replace("___", ".")


def _basename(model_id: str) -> str:
    """The trailing path component, lower-cased -- how ids and local dirs are compared.

    A hub cache buries the real name inside ``.../models--org--name/snapshots/<sha>``, so a plain
    ``rsplit`` would return the commit sha and the id match would fall through to the
    architecture reverse-lookup -- which is ambiguous whenever a task variant (e.g. qwen2_gte)
    declares the same architecture. Mirror DatasetLoader.dataset_name's cache-path handling.
    """
    model_id = model_id.rstrip('/')
    # ModelScope lays the cache out as ``.../models/org--name/snapshots/<sha>``; HuggingFace as
    # ``.../models--org--name/snapshots/<sha>``. Both bury the name, and the ``org--`` part is
    # optional on either side.
    match = re.search(r'/(?:models--(?:.+?--)?|models/(?:.+?--)?)(.+?)/snapshots/', model_id)
    if match is not None:
        return match.group(1).lower()
    if platform.system().lower() == 'windows':
        model_id = model_id.replace('\\', '/')
    return model_id.rsplit('/', 1)[-1].lower()


def _iter_ids(models: Sequence[Union[str, Tuple[str, str]]]) -> Iterator[Tuple[str, str]]:
    """Yield ``(ms_id, hf_id)`` for every entry, expanding the bare-string shorthand.

    A bare string means ModelScope and HuggingFace agree on the id (720 of the 1152 legacy entries
    do); a ``(ms_id, hf_id)`` pair is written only when they differ.
    """
    for entry in models:
        if isinstance(entry, str):
            yield entry, entry
        else:
            yield entry[0], entry[1]


def register_model(loader_cls: Type["ModelLoader"] = None, *, exist_ok: bool = False):
    """Register a family, keyed by its ``model_type``. Usable bare or with keywords as a decorator.

    Everything is read off the class, so a family is declared in one place instead of being split
    between a loader class and a separate ``ModelMeta`` literal that has to repeat its name.
    """

    def _register(cls: Type["ModelLoader"]) -> Type["ModelLoader"]:
        model_type = cls.model_type
        assert model_type, f"{cls.__name__} must set `model_type`."
        validate_tags(cls.tags, context=f"model_type `{model_type}`")
        if not exist_ok and model_type in MODEL_MAPPING:
            raise ValueError(
                f"model_type `{model_type}` is already registered by {MODEL_MAPPING[model_type].__name__}."
            )
        MODEL_MAPPING[model_type] = cls
        _ARCH_MAPPING.clear()  # invalidate the reverse-lookup cache
        return cls

    return _register if loader_cls is None else _register(loader_cls)


def get_model_loader(model_type: str) -> Type["ModelLoader"]:
    """Look up a family."""
    if model_type not in MODEL_MAPPING:
        raise ValueError(f"model_type `{model_type}` is not registered. Available: {sorted(MODEL_MAPPING)}")
    return MODEL_MAPPING[model_type]


def match_model_type(model_id_or_path: str) -> Optional[str]:
    """Match a model id or local path against the registered checkpoint ids.

    Compares the trailing path component case-insensitively, so a local directory holding a
    downloaded snapshot matches too. This is the *primary* resolution path: it runs before anything
    is downloaded, and unlike ``architectures`` it cannot collide -- 33 legacy HuggingFace class
    names map to more than one family.
    """
    name = _basename(model_id_or_path)
    for model_type, cls in MODEL_MAPPING.items():
        for ms_id, hf_id in _iter_ids(cls.models):
            if name in (_basename(ms_id), _basename(hf_id)):
                return model_type
    return None


def match_model_types_by_architectures(architectures: Optional[Sequence[str]]) -> List[str]:
    """Reverse-lookup families from ``config.architectures``; the fallback when the id is unknown.

    Returns *all* candidates rather than picking one, because the mapping genuinely is many-to-many
    -- ``ChatGLMModel`` covered six legacy model_types. The caller is expected to ask the user when
    more than one comes back.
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

    A template variant (Qwen's QVQ prompt, Xiaomi's MiMo-VL format, ...) is its own thin
    :class:`ModelLoader` subclass -- it loads identically to its parent but declares a different
    ``template`` and its own ``models``. So the template is a plain per-family attribute; the
    within-family ``ModelGroup`` layer that legacy needed for this is gone.
    """
    return get_model_loader(model_type).template


def resolve_loader_cls(model_type: Optional[str], model_id: str) -> Optional[Type["ModelLoader"]]:
    """The family loader class for an explicit ``model_type``, else one inferred from ``model_id``.

    ``model_type`` is authoritative when given: a registered family key/alias, or an external plugin
    source (a local file/folder or a ``hf://`` / ``ms://`` id) resolved through the registry. With no
    explicit type the family is inferred from the checkpoint name; ``None`` comes back when nothing
    matches, so the caller falls back to the generic transformers load path instead of guessing a
    different family from the checkpoint name.
    """
    from swift.dev.utils.naming import resolve_plugin_class

    if model_type:
        if model_type in MODEL_MAPPING:
            return get_model_loader(model_type)
        return resolve_plugin_class(model_type, ModelLoader, MODEL_MAPPING, kind="model")
    matched = match_model_type(model_id)
    return get_model_loader(matched) if matched is not None else None


def build_model_loader(model_id: str, model_type: Optional[str] = None, **kwargs) -> Optional["ModelLoader"]:
    """Build the family loader for one checkpoint id -- the entry a twinkle server names in its
    ``model_loader`` import spec (``swift.dev.model.loader:build_model_loader``).

    The server is configured with plain data and has only the checkpoint id (no ``ModelConfig``), so
    this builds a minimal ``LoaderModelInfo`` from the id. The six construction hooks take ``model_dir``
    explicitly and never read the rest of ``LoaderModelInfo``, so the omitted fields are irrelevant on this
    path; dev's ``_resolve_model_loader`` fills them because it also drives quantization/seq_cls-head
    decisions the server does not make. ``model_type`` overrides family inference when given. Returns
    ``None`` when no family matches, leaving the server on the generic AutoConfig/AutoModel path --
    the same fallback dev uses.
    """
    loader_cls = resolve_loader_cls(model_type, model_id)
    if loader_cls is None:
        return None
    model_info = LoaderModelInfo(model_type=loader_cls.model_type or model_type, model_dir=model_id, **kwargs)
    return loader_cls(model_info)


def _read_args_json_model_type(model_dir: str) -> Optional[str]:
    """The ``model_type`` a checkpoint's own args.json declares, if any.

    A checkpoint saved by swift records the family it was trained with; trusting it beats the
    ``architectures`` reverse lookup, whose class names genuinely cover several families.
    """
    path = os.path.join(model_dir, "args.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as file:
        return json.load(file).get("model_type")


def _check_requires(requires: Sequence[str], quant_method: Optional[str]) -> None:
    """Warn (not raise) when a declared version constraint or quant backend is missing.

    A missing dependency degrades one optional feature, so legacy warned and continued; the
    eventual failure names the feature at its own use site. A quantized checkpoint adds its
    dequantization backend to the check.
    """
    from transformers.utils.versions import require_version

    extra_requires = {"bnb": ["bitsandbytes"], "awq": ["autoawq"], "gptq": ["auto_gptq"], "aqlm": ["aqlm"]}
    missing = []
    for require in list(requires) + extra_requires.get(quant_method, []):
        try:
            require_version(require)
        except ImportError:
            missing.append(f'"{require}"')
    if missing:
        logger.warning("Please install the package: `pip install %s -U`.", " ".join(missing))


def _default_torch_dtype(checkpoint_dtype: Optional[torch.dtype]) -> torch.dtype:
    """The compute dtype when neither the caller nor the checkpoint chose one (legacy semantics).

    bf16 on accelerators that support it, else fp16 on accelerators, fp32 on CPU.
    """
    from transformers.utils import is_torch_npu_available

    if checkpoint_dtype is not None:
        return checkpoint_dtype
    try:
        bf16_available = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        if is_torch_npu_available():
            bf16_available = bf16_available or torch.npu.is_bf16_supported()
    except Exception:  # noqa: BLE001 -- probing unsupported devices must not fail the load
        bf16_available = False
    if torch.cuda.is_available() or is_torch_npu_available():
        return torch.bfloat16 if bf16_available else torch.float16
    return torch.float32


def family_task_type(loader_cls) -> Optional[str]:
    """The task shape a registry family alone pins, without reading the checkpoint.

    A family's declared ``task_type`` wins; a reward family defaults to a ``seq_cls`` head (its
    ``num_labels`` is 1 by definition); anything else depends on the checkpoint's ``num_labels``
    and is left to the caller. Shared by ``resolve_model_info`` and the config-time validators.
    """
    pinned = getattr(loader_cls, "task_type", None)
    if pinned is not None:
        return pinned
    return "seq_cls" if getattr(loader_cls, "is_reward", False) else None


def family_task_types(loader_cls) -> Tuple[str, ...]:
    """Every head the family trains with, for catalogs that list a model's capabilities.

    A pinned task (or a reward family's ``seq_cls``) is the whole answer; a family declaring
    :attr:`ModelLoader.task_types` offers exactly those heads; anything else is a general
    ``causal_lm`` family (which may take the other heads through ``--task_type``).
    """
    pinned = family_task_type(loader_cls)
    if pinned is not None:
        return (pinned, )
    return tuple(getattr(loader_cls, "task_types", None) or ()) or ("causal_lm", )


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

    The resolution half of legacy ``swift.model.get_model_info_meta``, on dev's own registry: the
    family is matched from the id (else the checkpoint's args.json, else ``architectures``), the
    config is read once, and the task shape (task_type / num_labels / problem_type) follows the
    family declaration with the caller's explicit values winning. ``download_model=False`` fetches
    only the auxiliary files (config / tokenizer / args.json), not the weights.

    The returned ``config`` is the raw ``AutoConfig`` read used for matching; a caller that builds a
    real model should overwrite it with the family loader's processed config (see
    ``builders/model.py::load_model_processor``), exactly as legacy's ``ModelLoader`` did.
    """
    from swift.dev.utils import HfConfigFactory, safe_snapshot_download

    if not isinstance(model_id_or_path, str):
        raise TypeError(f"model_id_or_path must be a str, got {model_id_or_path!r}")
    loader_cls = resolve_loader_cls(model_type, model_id_or_path)
    model_dir = safe_snapshot_download(
        model_id_or_path,
        revision=revision,
        download_model=download_model,
        ignore_patterns=getattr(loader_cls, "ignore_patterns", None),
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
        candidates = match_model_types_by_architectures(getattr(config, "architectures", None))
        if len(candidates) > 1:
            raise ValueError(
                f"Failed to automatically match `model_type` for `{model_id_or_path}`. "
                f"Multiple possible types found: {candidates}. "
                "Please specify `model_type` manually. See documentation: "
                "https://swift.readthedocs.io/en/latest/Instruction/Supported-models-and-datasets.html"
            )
        if len(candidates) == 1:
            loader_cls = get_model_loader(candidates[0])

    quant_info = HfConfigFactory.get_quant_info(config) or {}
    is_multimodal = bool(HfConfigFactory.is_multimodal(config)) or bool(
        getattr(loader_cls, "is_multimodal", False)
    )
    if loader_cls is None and is_multimodal:
        # An unregistered multimodal checkpoint has no family to drive its vision encoding; guessing
        # a plain-LLM load would fail far away from the cause.
        raise ValueError(
            f'Model "{model_id_or_path}" is not supported because no suitable `model_type` was found. '
            "Please refer to the documentation and specify an appropriate `model_type` manually: "
            "https://swift.readthedocs.io/en/latest/Instruction/Supported-models-and-datasets.html"
        )

    resolved_model_type = getattr(loader_cls, "model_type", None) or model_type
    if model_type is None and resolved_model_type is not None:
        logger.info("Setting model_type: %s", resolved_model_type)
    resolved_torch_dtype = torch_dtype or _default_torch_dtype(HfConfigFactory.get_torch_dtype(config, quant_info))
    if torch_dtype is None:
        logger.info("Setting torch_dtype: %s", resolved_torch_dtype)

    # The task chain mirrors legacy get_model_info_meta: a reward family defaults num_labels=1
    # (hence seq_cls); a family-pinned task_type wins over the num_labels-derived one but never
    # over the caller's explicit choice.
    is_reward = bool(getattr(loader_cls, "is_reward", False))
    if task_type is None:
        if is_reward:
            num_labels = 1
        task_type = "seq_cls" if num_labels is not None else "causal_lm"
        pinned = family_task_type(loader_cls)
        if pinned is not None:
            task_type = pinned
    if task_type == "reranker":
        if num_labels is None:
            num_labels = 1
            logger.info("Setting reranker task with num_labels=%s", num_labels)
    elif task_type == "generative_reranker":
        num_labels = None
        logger.info("Setting generative_reranker task (no num_labels needed)")
    elif task_type == "seq_cls":
        if num_labels is None:
            raise ValueError(
                "task_type='seq_cls' requires num_labels (or an is_reward family / a num_labels-bearing "
                "checkpoint) to size the classification head."
            )
        if problem_type is None:
            problem_type = "regression" if num_labels == 1 else "single_label_classification"

    info = LoaderModelInfo(
        model_type=resolved_model_type,
        model_dir=model_dir,
        config=config,
        architectures=list(getattr(config, "architectures", None) or []),
        torch_dtype=resolved_torch_dtype,
        max_model_len=HfConfigFactory.get_max_model_len(config),
        quant_method=quant_info.get("quant_method"),
        quant_bits=quant_info.get("quant_bits"),
        rope_scaling=HfConfigFactory.get_config_attr(config, "rope_scaling"),
        is_moe_model=bool(HfConfigFactory.is_moe_model(config)),
        is_multimodal=is_multimodal,
        is_reward=is_reward,
        task_type=task_type,
        num_labels=num_labels,
        problem_type=problem_type,
        # Direct attribute, not resolve_template(): a plugin-resolved loader may carry no
        # registry key, and the roundtrip through get_model_loader would refuse it.
        template=(loader_cls.template if loader_cls is not None else None),
        mcore_model_type=(getattr(loader_cls, "mcore_model_type", None) if loader_cls is not None else None),
        requires=list(getattr(loader_cls, "requires", None) or []),
        additional_saved_files=list(getattr(loader_cls, "additional_saved_files", None) or []),
        tags=list(getattr(loader_cls, "tags", None) or []),
    )
    _check_requires(info.requires, info.quant_method)
    return info


def _import_cls(spec: str) -> type:
    """Resolve ``'transformers:Qwen3VLForConditionalGeneration'`` lazily.

    Deferred on purpose: 52% of the legacy ``get_model`` overrides existed *only* to keep a
    ``from transformers import X`` out of module scope, because the class is absent on older
    transformers and a top-level import would break the whole registry.
    """
    module_name, _, attr = spec.partition(":")
    module = importlib.import_module(module_name)
    return getattr(module, attr)


ClassSpec = Union[str, Sequence[str]]


def _import_candidates(specs: ClassSpec, owner: type, attr: str) -> type:
    """Resolve a declared class: one ``'module:ClassName'``, or the first of an ordered list that
    imports AND exposes the name on this process.

    An ordered list is how a family declares "this class, else that one" (a newer transformers'
    own class, else the previous one it was parsed by; an external package's class, else the
    in-tree one) without a ``build_*`` override probing the environment itself. A candidate that
    fails to import is a candidate fact, not a family bug; when NONE resolves the error names
    every candidate with its reason.
    """
    specs = specs if isinstance(specs, (tuple, list)) else (specs, )
    refused = []
    for spec in specs:
        try:
            return _import_cls(spec)
        except (ImportError, AttributeError) as error:
            refused.append(f"{spec} ({type(error).__name__}: {error})")
    raise ImportError(f"{owner.__name__}.{attr}: none of the declared candidates can be resolved on this "
                      "process: " + "; ".join(refused))


# Sub-modules the legacy template hooks read off the TOP-LEVEL model (Qwen-VL / GLM4V ``_post_encode``
# take ``model.visual``, Kimi-VL ``model.vision_tower``, InternVL ``model.language_model``, ...).
# transformers 5 moved them one level down, under ``model.model``.
# refer: legacy ModelLoader._compat_transformers5
_NESTED_MULTIMODAL_ATTRS = ("language_model", "vision_tower", "multi_modal_projector", "visual", "vision_model")


def expose_nested_multimodal_attrs(model: Any) -> None:
    """Re-expose ``model.model.<part>`` as ``model.<part>`` where only the nested one exists (legacy's
    ``_compat_transformers5``).

    twinkle's training forward runs the template's ``pre_forward_hook`` on the top-level model; without
    this, ``model.visual`` resolved only because a legacy dummy-model load (made for mRoPE position ids)
    happened to patch the class as a side effect -- a family with no such load raised AttributeError.
    The property goes on the class because ``nn.Module`` attribute lookup cannot be redirected per
    instance; it only forwards, and is installed only where the class lacks the name.
    """
    inner = getattr(model, "model", None)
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
    # Glob patterns of files to skip at download. ``None`` lets the download layer apply its default
    # skips (``*.pth`` / ``consolidated*`` / ``onnx/*`` / ...). An empty list ``[]`` deliberately
    # DISABLES those defaults to fetch everything -- required by families whose real weights live in
    # otherwise-skipped files (Mistral ships ``consolidated*``; Qwen-Omni ships extra assets). A
    # non-empty list skips exactly those globs (e.g. gpt-oss's ``metal/`` / ``original/`` dirs).
    ignore_patterns: Optional[List[str]] = None
    mcore_model_type: Optional[str] = None
    is_multimodal: bool = False
    # The task a family is *inherently* built for, when that is not a user choice: a bge reranker is
    # always a reranker, a gte checkpoint always embedding. Left ``None`` for a generic backbone
    # (Llama/Qwen), which can serve any task -- the user's ``ModelConfig.task_type`` decides, and it
    # overrides this pin whenever set. ``None`` resolves to ``causal_lm``.
    task_type: Optional[str] = None
    # The heads a family offers when no single one is pinned: a bare encoder backbone (BERT /
    # ModernBERT) trains as ``seq_cls`` or ``embedding`` per the user's ``--task_type`` and can never
    # generate, so ``family_task_type`` alone (``None`` -> ``causal_lm``) would misreport it. Read by
    # ``family_task_types``; ``None`` (default) means the pin (or ``causal_lm``) is the whole answer.
    task_types: Optional[Tuple[str, ...]] = None
    # A reward model is a seq_cls head with ``num_labels=1``. Declared as a flag rather than pinning
    # ``task_type='seq_cls'`` because legacy keeps the two separate: ``is_reward`` drives the
    # num_labels=1 default and reward-specific load handling, while task resolution still lands on
    # seq_cls. Left ``False`` for every non-reward family.
    is_reward: bool = False
    # Names the external framework that constructs this family's model when it is not the plain twinkle
    # ``TransformersModel`` path; ``None`` (default) means that path. ``'sentence_transformers'`` marks an
    # embedding family whose checkpoint is a ``sentence-transformers`` pipeline (Transformer -> Pooling ->
    # Normalize, legacy ``SentenceTransformer(model_dir)``): it pools per sentence, so it trains through
    # ``SentenceTransformerModel`` rather than the HF embedding task (which re-pools per-token features).
    # Declared per family, not inferred from the on-disk layout -- ``qwen3_emb`` ships that layout as an
    # *export* artifact yet still trains on the HF embedding task. One open-ended name rather than an
    # ``is_<framework>`` boolean per framework, so adding a framework is a new value here plus a branch in
    # ``builders/model.py``'s dispatch (``_resolve_model_framework``), never a new field on this base.
    model_framework: Optional[str] = None
    # Attention implementation / compute dtype pairs this family is known NOT to train correctly with
    # on the transformers backend, as ``(attn_impl, torch_dtype)`` strings. Read by config validation
    # before anything loads: a matching run is refused with the fix in the message rather than left to
    # produce NaNs mid-training (the pair was found to, e.g. Qwen3.5's SDPA path on bf16). ``attn_impl
    # = None`` in the pair also matches an unset ``ModelConfig.attn_impl``, whose transformers default
    # resolves to that implementation. Megatron has its own attention stack and ignores this.
    unsupported_attn_dtypes: Sequence[Tuple[Optional[str], str]] = ()

    # Declared per family; resolved lazily so an absent transformers class costs nothing. Leave
    # `config_cls` / `processor_cls` unset to fall back to Auto*; `model_cls` has no safe default.
    # Each may be an ordered sequence of specs instead of one: the first that resolves on the
    # process wins (see `_import_candidates`).
    config_cls: Optional[ClassSpec] = None
    processor_cls: Optional[ClassSpec] = None
    model_cls: Optional[ClassSpec] = None
    # Set True for a remote-code checkpoint (a custom `modeling_*.py` loaded through HF's
    # dynamic-module path). It makes `build_config` / `build_processor` / `build_model` pass
    # `trust_remote_code=True`, so an `AutoConfig` / `AutoProcessor` / `AutoModel*` resolves the
    # checkpoint's own classes instead of failing to find an in-tree one. In-tree families leave it
    # False (the default) -- passing it would be harmless, but the flag also documents, per family,
    # exactly which checkpoints ship code we execute. Injected via `setdefault` so an explicit caller
    # kwarg always wins, and it replaces legacy's scattered `get_class_from_dynamic_module` calls.
    trust_remote_code: bool = False

    def __init__(self, model_info, **kwargs):
        # `model_info` describes one concrete checkpoint, so it arrives per instance rather than
        # being a per-family constant.
        self._model_info = model_info
        self._kwargs = kwargs

    @property
    def model_arch(self) -> ModelArch:
        """Architecture partition for this model family.

        All-empty is the correct default: these fields describe *multimodal* partitioning, so a
        plain LLM wants an empty :class:`ModelArch` (every consumer reads an empty part as "no such
        part, treat the whole model uniformly"). Multimodal families override this.
        """
        return ModelArch()

    @property
    def model_info(self) -> LoaderModelInfo:
        return self._model_info

    def _apply_trust_remote_code(self, kwargs: Dict[str, Any]) -> None:
        """Default ``trust_remote_code`` on for remote-code families, warning once per family.

        "Trusting" executes the checkpoint's own Python (modeling_*.py) inside this
        process before any validation runs -- the exact attack path the upstream
        security advisories describe -- so the default stays loud, never silent.
        An explicit ``trust_remote_code=False`` from the caller is preserved (the
        load then fails loudly inside transformers instead).
        """
        if not self.trust_remote_code:
            return
        if kwargs.setdefault("trust_remote_code", True) and type(self) not in _TRC_WARNED_FAMILIES:
            _TRC_WARNED_FAMILIES.add(type(self))
            logger.warning(
                "%s loads checkpoints with trust_remote_code=True: the checkpoint's own Python "
                "code will execute inside this process. Only use checkpoints you trust.",
                type(self).__name__,
            )

    def build_config(self, model_dir: str, **kwargs) -> PretrainedConfig:
        from swift.dev.utils.hf_config import make_remote_code_config_picklable

        self._apply_trust_remote_code(kwargs)
        if self.config_cls:
            config = _import_candidates(self.config_cls, type(self), "config_cls").from_pretrained(model_dir, **kwargs)
        else:
            from swift.dev.utils import HfConfigFactory

            config = HfConfigFactory.load_hf_config(
                model_dir,
                trust_remote_code=kwargs.get('trust_remote_code', False),
                revision=kwargs.get('revision'))
            if config is None:
                config = AutoConfig.from_pretrained(model_dir, **kwargs)
        # Remote-code configs must rebuild inside the receiving ray actor, not pickle the
        # driver-only transformers_modules class by reference (defect122).
        return make_remote_code_config_picklable(config, model_dir, revision=kwargs.get('revision'))

    def build_processor(self, model_dir: str, config: PretrainedConfig, **kwargs):
        self._apply_trust_remote_code(kwargs)
        if self.processor_cls:
            processor_cls = _import_candidates(self.processor_cls, type(self), "processor_cls")
        elif os.path.exists(os.path.join(model_dir, "preprocessor_config.json")) or os.path.exists(
            os.path.join(model_dir, "processor_config.json")
        ):
            # A multimodal checkpoint ships a (pre)processor config; a plain LLM ships only a
            # tokenizer. Mirror the legacy detection so a text model does not hit AutoProcessor.
            processor_cls = AutoProcessor
        else:
            processor_cls = AutoTokenizer
        return processor_cls.from_pretrained(model_dir, **kwargs)

    @classmethod
    def resolve_model_cls(cls, config=None) -> type:
        """The transformers class this family loads with, resolved from :attr:`model_cls`.

        Split out of :meth:`build_model` so a caller that needs the class itself rather than a loaded
        checkpoint -- ``from_config`` on a config with no weights behind it, an ``isinstance`` check --
        does not have to re-resolve the ``'module:ClassName'`` string, which is the one place the
        lazy-import rule lives. ``config`` (optional) lets a family with TWO checkpoint layouts
        (e.g. JEV's multimodal vs text-only Qwen3.5) resolve the layout-correct class -- the
        weightless dummy build needs exactly that; class-level callers without a config keep the
        declared default.

        Resolution is lazy and happens on whichever process builds the model: a family whose class
        lives in an optional package is legitimately unloadable on a driver that only needs its
        config (the vLLM sampler reads the checkpoint itself), so there is no registry-import-time
        check -- the build raises ``ImportError`` naming the declared candidates instead.
        """
        assert cls.model_cls is not None, f"{cls.__name__} must declare `model_cls`."
        return _import_candidates(cls.model_cls, cls, "model_cls")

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
    ) -> Tuple[PretrainedConfig, Any]:
        """Build the config and then the processor of ``model_dir``: the sequence every consumer replays.

        The training builder (``builders/model.py``) and the transformers sampler worker (twinkle's
        ``TransformersEngine``) both come through here, so the steps that used to live in only one
        of them hold on both: the serialized remote-code module cache around the two ``from_pretrained``
        calls, and the dtype / attention-implementation write into the (vision sub-)config. The
        family's ``build_config`` / ``process_config`` / ``build_processor`` / ``process_tokenizer``
        hooks run in that order.

        ``trust_remote_code=None`` lets the family's own declaration decide (a remote-code family
        turns it on with its once-per-family warning; the rest pass nothing, so transformers'
        default applies); an explicit bool is the caller's and wins. ``torch_dtype`` /
        ``attn_implementation`` are the caller's resolved choices -- ``None`` leaves what the
        checkpoint declares.
        """
        from swift.dev.patch.transformers_dynamic_module import TransformersDynamicModulePatch
        from twinkle.patch import apply_context

        kwargs = {} if trust_remote_code is None else {"trust_remote_code": trust_remote_code}
        with apply_context(None, TransformersDynamicModulePatch()):
            config = self.process_config(self.build_config(model_dir, revision=revision, **kwargs))
            self.postprocess_load_config(config, torch_dtype=torch_dtype, attn_impl=attn_implementation)
            processor = self.process_tokenizer(
                self.build_processor(model_dir, config, revision=revision, **kwargs))
        return config, processor

    @staticmethod
    def resolve_hf_attn_impl(attn_impl: Optional[str]) -> Optional[str]:
        """Map dev's ``attn_impl`` alias to the spelling transformers' ``from_pretrained`` accepts.

        ``flash_attn`` is dev's alias (and legacy v4's spelling) for transformers' ``flash_attention_2``;
        the versioned ``flash_attention_3/4`` and the non-flash values (``eager``/``sdpa``/``flex_attention``)
        are already valid transformers spellings and pass through unchanged. Both the config write
        (:meth:`postprocess_load_config`) and the explicit ``attn_implementation`` load kwarg must
        resolve it: the kwarg overrides the config inside ``from_pretrained``, so leaving it raw makes
        transformers reject the very alias ``_SP_PADDING_FREE_ATTN_IMPLS`` documents as valid.
        """
        if attn_impl in {"flash_attn", "flash_attention_2"}:
            return "flash_attention_2"
        return attn_impl

    @staticmethod
    def postprocess_load_config(config, *, torch_dtype=None, attn_impl=None) -> None:
        """The raw-load half of legacy ``ModelLoader._postprocess_config`` that the family's
        ``process_config`` does not cover: inference-ignore keys, the resolved dtype (vision
        sub-configs included, so a tower built from the config picks it up), the AWQ loading compat
        and the attention-implementation write."""
        from swift.dev.utils import HfConfigFactory
        from twinkle.patch.awq import apply_awq_compat

        apply_awq_compat(config)
        if not hasattr(config, "keys_to_ignore_at_inference"):
            config.keys_to_ignore_at_inference = []
        if "past_key_values" not in config.keys_to_ignore_at_inference:
            config.keys_to_ignore_at_inference.append("past_key_values")
        if torch_dtype is not None:
            HfConfigFactory.set_config_attr(config, "torch_dtype", torch_dtype, include_vit=True)
        HfConfigFactory.compat_zero3(config)
        if attn_impl:
            use_flash_attn = attn_impl in {"flash_attn", "flash_attention_2"}
            resolved = ModelLoader.resolve_hf_attn_impl(attn_impl)
            for key in ("_attn_implementation", "attn_implementation", "llm_attn_implementation"):
                HfConfigFactory.set_config_attr(config, key, resolved, include_vit=True, ensure_set=False)
            for key in ("_flash_attn_2_enabled", "use_flash_attn", "_use_flash_attention_2"):
                HfConfigFactory.set_config_attr(config, key, use_flash_attn, include_vit=True, ensure_set=False)

    @staticmethod
    def init_generation_config(model, model_dir: str) -> None:
        """Load ``generation_config.json`` when the model has none; fix the do_sample/temperature clash."""
        from transformers import GenerationConfig

        path = os.path.join(model_dir, "generation_config.json")
        if getattr(model, "generation_config", None) is None:
            model.generation_config = GenerationConfig.from_pretrained(model_dir) if os.path.isfile(path) else None
        generation_config = getattr(model, "generation_config", None)
        if generation_config is not None and hasattr(generation_config, "do_sample"):
            # A zero temperature with do_sample=True is contradictory; align the trio the way legacy's
            # fix_do_sample_warning did so greedy decoding does not warn on every generate call.
            if generation_config.temperature == 0:
                generation_config.do_sample = False
            if generation_config.do_sample is False:
                generation_config.temperature = 1.0
                generation_config.top_p = 1.0
                generation_config.top_k = 50

    @staticmethod
    def compat_check_model_inputs():
        """Let ``check_model_inputs`` accept the transformers 4.x ``@deco()`` spelling.

        transformers 4.57 exposed a decorator *factory*; 5.x exposes a plain decorator. Third-party
        model code written for 4.57 therefore fails at import. Wrapping the symbol so it dispatches on
        "was I handed the function or not" keeps both spellings working. Idempotent.

        Patching ``transformers.utils.generic`` alone is sufficient: on 5.5 that is the only module
        holding the symbol (neither the package root nor ``modeling_utils`` re-exports it), and it
        must run before the third-party package is imported, so its
        ``from ... import check_model_inputs`` binds the wrapper.
        """
        import transformers.utils.generic as generic

        origin = getattr(generic, "check_model_inputs", None)
        if origin is None or getattr(origin, "_swift_compat", False):
            return

        def check_model_inputs(*args, **kwargs):
            if len(args) == 1 and not kwargs and callable(args[0]):
                return origin(args[0])  # bare @check_model_inputs
            return lambda func: origin(func)  # @check_model_inputs(...)

        check_model_inputs._swift_compat = True
        generic.check_model_inputs = check_model_inputs

    def build_model(self, model_dir: str, config: PretrainedConfig, processor, **kwargs) -> PreTrainedModel:
        from twinkle.patch.awq import apply_awq_compat

        apply_awq_compat(config)
        self._apply_trust_remote_code(kwargs)
        model = self.resolve_model_cls().from_pretrained(model_dir, config=config, **kwargs)
        if self.is_multimodal:
            expose_nested_multimodal_attrs(model)
        return model

    def build_model_from_config(self, config: PretrainedConfig, processor, **kwargs) -> PreTrainedModel:
        """Build the same family without loading weights; Twinkle owns the meta context."""
        if (type(self).build_model is not ModelLoader.build_model
                and type(self).build_model_from_config is ModelLoader.build_model_from_config):
            raise ValueError(
                f"{type(self).__name__} overrides build_model(); implement build_model_from_config() "
                "with the same construction adaptations before enabling memory_efficient_init."
            )
        model_cls = self.resolve_model_cls()
        if hasattr(model_cls, "from_config"):
            self._apply_trust_remote_code(kwargs)
            model = model_cls.from_config(config, **kwargs)
        else:
            model = model_cls._from_config(config, **kwargs)
        if self.is_multimodal:
            expose_nested_multimodal_attrs(model)
        return model

    def process_config(self, config):
        return config

    def process_tokenizer(self, tokenizer):
        return tokenizer

    def process_model(self, model):
        return model

    def prepare_model_for_training(self, model, strategy) -> None:
        """Finalize family-local placement after tuning and before distributed wrapping."""

    def build_multimodal_graph_adapter(self, processor, config):
        media_tags = {"image" if tag == "vision" else tag for tag in self.tags if tag in {"vision", "image", "audio"}}
        if not self.is_multimodal or not media_tags or "audio" in media_tags or not self.model_arch.aligner:
            return None
        image_token_id = getattr(config, "image_token_id", None) or getattr(processor, "image_token_id", None)
        if image_token_id is None or getattr(processor, "image_processor", None) is None:
            return None
        from ..keep_alive import MediaGraphPath, MultimodalGraphAdapter

        path = MediaGraphPath(
            name="vision",
            media_type="image",
            input_keys=("pixel_values", "pixel_values_videos"),
            tower_paths=tuple(self.model_arch.vision_tower),
            aligner_paths=tuple(self.model_arch.aligner),
        )
        return MultimodalGraphAdapter((path,), processor, image_token_id)

    @staticmethod
    @contextmanager
    def ignore_check_imports():
        """Skip transformers' remote-code dependency check for the duration of a load.

        ``check_imports`` scans a downloaded ``modeling_*.py`` for third-party imports and raises if
        one is not installed. Some remote-code checkpoints declare imports that are never reached on
        the paths we execute, and without relaxing the check the dynamic import fails outright -- so
        this gates loading rather than papering over behaviour. Used by ``minimax_vl`` and
        ``florence`` (legacy's ``patch_ignore_check_imports``).
        """
        import transformers.dynamic_module_utils as dynamic_module_utils

        _origin_check = dynamic_module_utils.check_imports
        dynamic_module_utils.check_imports = lambda filename: []
        try:
            yield
        finally:
            dynamic_module_utils.check_imports = _origin_check

    @staticmethod
    def delegate_to_submodel(model, submodel_name: str, func_list: Optional[List[str]] = None) -> None:
        """Proxy a wrapper model's top-level methods to its inner LLM sub-module.

        Many MLLM checkpoints are a thin wrapper whose real language model hangs off an attribute
        (``model.llm`` for Ovis, ``model.language_model`` elsewhere): the wrapper itself has no usable
        ``forward`` / ``generate`` / ``get_input_embeddings``, so those calls must be forwarded to the
        sub-module. This is the faithful half of legacy ``use_submodel_func``; the device-shuffling
        half (moving ``res.logits`` / ``loss`` back onto the input device, and the ``fix device_map``
        branch) is dropped -- it patched HF ``device_map`` sharding, which dev does not use (twinkle
        owns placement). Called from a subclass ``process_model``; ``func_list`` defaults to the
        legacy set.
        """
        from functools import wraps
        from types import MethodType

        if func_list is None:
            func_list = ["generate", "get_input_embeddings", "gradient_checkpointing_enable", "forward"]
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

        ZeRO-3 partitions parameters across ranks and re-gathers them per submodule forward; for a
        MoE block only a token-dependent subset of experts runs, so ZeRO-3 must treat the whole block
        as one leaf (gather all experts up front) or it deadlocks on the experts that stay dark.
        ``moe_block`` holds the block's *leaf class name(s)* (Mixtral ``MixtralSparseMoeBlock``); we
        match them against the live modules' ``type(...).__name__`` rather than importing, so a
        remote-code block with no static import path works too (legacy needed
        ``get_class_from_dynamic_module`` per such model). Matching on the class name -- not the
        attribute name -- is also what lets llama4 work: it names both its sparse ``Llama4TextMoe``
        and its dense ``Llama4TextMLP`` ``self.feed_forward``, so an attribute-name match would
        wrongly mark the dense MLP as a leaf.

        Call this from the DeepSpeed ZeRO-3 *strategy setup* -- only when ZeRO-3 is active, and before
        ``deepspeed.initialize`` partitions the parameters. The "is this ZeRO-3" decision is the
        strategy's (it reads the planned ``DistributedConfig.deepspeed``); it is deliberately NOT
        taken from transformers' ``is_deepspeed_zero3_enabled()``, which only reports True after HF
        ``TrainingArguments`` has instantiated transformers' ``HfDeepSpeedConfig``. dev drives
        DeepSpeed through twinkle/accelerate with no HF Trainer, so that global stays unset and the
        probe would silently return False -- skipping the leaf setting and re-introducing the very
        deadlock this prevents.
        """
        if not moe_block:
            return
        leaves = set(moe_block)
        classes = {type(module) for module in model.modules() if type(module).__name__ in leaves}
        if not classes:
            return
        from deepspeed.utils import set_z3_leaf_modules

        set_z3_leaf_modules(model, list(classes))
