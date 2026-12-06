# Copyright (c) ModelScope Contributors. All rights reserved.

"""Unified name resolution: swift-style config names -> twinkle constructibles.

Single entry point ``resolve(category, swift_name)`` so the scattered name mappings
(loss / optimizer / scheduler / megatron_decay_style / strategy) live in ONE place, and
the twinkle string-parsing gotcha is fixed at the boundary instead of surfacing as a
runtime ``ValueError`` deep inside ``set_loss('cross_entropy')``.

Why this layer exists (twinkle construct_class gotcha):
  twinkle's ``construct_class(name, base, module)`` resolves a *string* via
  ``getattr(module, name)`` and, on miss, ``Plugin.load_plugin`` (which only
  accepts ``hf://`` / ``ms://`` ids, else raises). So a plain swift-style name
  like ``'cross_entropy'`` / ``'cosine'`` / ``'adamw_torch_fused'`` does NOT
  resolve: the module holds ``CrossEntropyLoss`` (a class), not an attribute
  named ``cross_entropy``. twinkle even defines ``torch_loss_mapping`` but
  ``construct_class`` never consults it. This layer bridges that gap.

Design (per-category target differs on purpose — do NOT pretend they were all broken):
  - loss:     swift name -> twinkle *type* (reuse twinkle ``torch_loss_mapping``,
              never fork twinkle's loss roster) or a dev-registered type
              (``register_loss``, for classes that must live in swift.dev).
              configure_loss instantiates it.
  - optim:    swift name -> twinkle-resolvable *name* string ('AdamW' etc.);
              twinkle set_optimizer does ``getattr(torch.optim, name)`` fine.
  - sched:    swift name -> twinkle-resolvable *name* string
              ('CosineWarmupScheduler' etc.); resolves against
              ``[torch.optim.lr_scheduler, twinkle.module.scheduler]``.
              None means "constant lr / no scheduler".
  - megatron_decay_style: swift name -> Megatron ``lr_decay_style`` string. Megatron builds
              warmup and decay in ONE scheduler, so there is no None ("no scheduler") case.
  - strategy: swift name -> twinkle strategy string ('accelerate' etc.).
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Mapping, Optional, Type

_FLASH_PIN_FLAGS = {2: 'is_installed', 3: 'v3_is_installed', 4: 'v4_is_installed'}
FLASH_PIN_SUPPORTED_VERSIONS = frozenset(_FLASH_PIN_FLAGS)
_FLASH_PIN_PREFIXES = ('flash_attention_', 'flash_')


def flash_version_pin(attn_impl: Optional[str]) -> Optional[int]:
    """The FlashAttention major version ``attn_impl`` pins, or None when it pins nothing.

    Accepts both spellings (flash_N / flash_attention_N); prefix matching rather than an explicit
    name list so a future FA5 falls into the caller's supported-version check, not a silent pass.
    """
    if attn_impl is None:
        return None
    key = str(attn_impl).lower()
    for prefix in _FLASH_PIN_PREFIXES:
        if key.startswith(prefix) and key[len(prefix):].isdigit():
            return int(key[len(prefix):])
    return None

# --- optimizer: swift optim name -> torch.optim class name (twinkle-resolvable) ---
# Value is either a name string resolved against torch.optim, or a (type, extra_kwargs) pair when
# the swift/HF name does NOT map to a plain torch.optim class with default kwargs.
_OPTIM_NAME_MAP = {
    'adamw_torch': 'AdamW',
    'adamw_torch_fused': 'AdamW',
    'adamw': 'AdamW',
    'adam': 'Adam',
    'sgd': 'SGD',
    'adafactor': 'Adafactor',
    # Muon on the transformers backend. twinkle's MuonClip is the HF-path counterpart of Megatron's
    # `optimizer='muon'`; it is selected with `optim='muon'` (validate._check_muon rejects the Megatron
    # `optimizer` knob here and points at `optim`). MuonClip needs a `muon_config` to be more than
    # momentum SGD -- configure_optimizer builds it and passes it to set_optimizer.
    'muon': 'MuonClip',
}

# --- galore: base optimizer -> its GaLore variant in twinkle.module.optimizer.galore.
#     `galore_config` only takes effect on these (set_optimizer builds the low-rank projection param
#     groups for them and ignores it elsewhere), so `use_galore` UPGRADES the resolved base optimizer
#     rather than being a standalone optim name. AdamW and Adafactor are the two bases dev maps that
#     have a GaLore counterpart; anything else (Adam / SGD / MuonClip) has none, and
#     resolve_galore_target refuses it instead of silently training without the projection. The
#     quantized variant (QGaLore) is AdamW-only and handled in resolve_galore_target, not in this map.
_GALORE_VARIANT = {
    'AdamW': 'GaLoreAdamW',
    'Adafactor': 'GaLoreAdafactor',
}

# Optim names needing extra constructor kwargs to match transformers' Trainer exactly.
# adamw_torch_fused: HF shares one handler with adamw_torch and only adds fused=True
# (trainer_optimizer.py _get_adamw_torch), so without this the two names are indistinguishable
# and the fused CUDA kernel is silently never used despite being the dev default.
_OPTIM_EXTRA_KWARGS = {
    'adamw_torch_fused': {
        'fused': True
    },
    # HF does NOT use torch.optim.Adafactor: it uses its own transformers.optimization.Adafactor
    # and forces these two off (trainer_optimizer.py _get_adafactor). torch's Adafactor defaults
    # differ, so resolving 'adafactor' to torch.optim would train DIFFERENTLY from legacy swift
    # without any error -- the one silent training-effect divergence in this map.
    'adafactor': {
        'scale_parameter': False,
        'relative_step': False
    },
}

# --- scheduler: swift lr_scheduler -> what to hand twinkle's set_lr_scheduler.
#     None (explicit key) => constant lr, no scheduler set.
#     A str is resolved by twinkle from [torch.optim.lr_scheduler, twinkle.module.scheduler]; a CLASS
#     is constructed directly, which is how the HF-backed schedules get in (see dev/scheduler.py --
#     HF ships factory functions, and neither a function nor an instance can cross set_lr_scheduler).
#     Still narrower than HF's SchedulerType: reduce_lr_on_plateau needs a metric rather than a step
#     count, and warmup_stable_decay needs stable/decay step counts dev has no field for. ---
_SCHED_NAME_MAP = {
    'cosine': 'CosineWarmupScheduler',
    'linear': 'LinearWarmupScheduler',
    'constant': None,
    'cosine_with_min_lr': 'CosineWithMinLRScheduler',
    'constant_with_warmup': 'ConstantWithWarmupScheduler',
    'cosine_with_restarts': 'CosineWithRestartsScheduler',
    'polynomial': 'PolynomialDecayScheduler',
    'inverse_sqrt': 'InverseSqrtScheduler',
}

# --- megatron scheduler: swift lr_scheduler -> Megatron OptimizerParamScheduler
#     lr_decay_style. Values must stay inside Megatron's legal set -- the same Literal legacy swift
#     accepts in MegatronArguments.lr_decay_style ('constant', 'linear', 'cosine',
#     'inverse-square-root', 'WSD') -- which test_optimizer_config pins.
#
#     The key set is NOT required to match _SCHED_NAME_MAP: the two backends run different
#     schedulers, so each maps what it can actually run and rejects the rest BY NAME (the error
#     says which backend refused, and whether the other one accepts it). Forcing the two sets equal
#     would cap dev at their intersection forever.
#
#     'constant' maps to a real style rather than None because Megatron has no "no scheduler" mode;
#     warmup is applied before any decay-style branch (optimizer_param_scheduler.py get_lr), which
#     is also why 'constant_with_warmup' is expressible HERE but not on the Transformers path.
#
#     'WSD' (== HF's 'warmup_stable_decay') is deliberately NOT mapped yet: Megatron asserts
#     wsd_decay_steps is not None when that style is selected, and legacy exposes two dedicated
#     knobs for it (lr_wsd_decay_iters / lr_wsd_decay_style) that dev has no field for. Adding the
#     key without them would only move the failure into the scheduler constructor. ---
_MEGATRON_DECAY_STYLE_MAP = {
    'cosine': 'cosine',
    'linear': 'linear',
    'constant': 'constant',
    'constant_with_warmup': 'constant',
    'inverse_sqrt': 'inverse-square-root',
    # Megatron's scheduler decays toward min_lr natively, so the "with min lr" variant is the plain
    # cosine style plus TrainConfig.min_lr -- no extra schedule. validate_configs requires min_lr to
    # be set for this name, since the name promises a floor and 0.0 would silently be plain cosine.
    'cosine_with_min_lr': 'cosine',
}

# --- attention kernel: ModelConfig.attn_impl -> Megatron AttnBackend ---
#     attn_impl is the unified name for this concept (HF attn_implementation / Megatron
#     attention_backend), so the Megatron side reuses the field rather than adding one.
#     Megatron's own five values are below; transformers-style names are TRANSLATED (not rejected) by
#     the resolver, since each has a real Megatron counterpart.
MEGATRON_ATTN_BACKEND_NAMES = ('flash', 'fused', 'unfused', 'local', 'auto')

# transformers-style attn_impl -> the Megatron kernel that means the same thing. attn_impl is ONE
# shared field, so a config written for the transformers backend can reach the Megatron surface
# verbatim; translating is strictly better than refusing, since every one of these names does have a
# Megatron counterpart:
#   flash_attn                      -> flash   (no version in the name, so nothing is pinned: TE
#                                              picks whichever FA build is installed. 'flash_attn' is
#                                              HF's back-compat alias for _2, model_args.py:34-38,
#                                              but carries no version of its own)
#   sdpa                            -> unfused (TE calls unfused "the native PyTorch implementation",
#                                              dot_product_attention.py:848 -- i.e. torch SDPA)
#   eager                           -> local   (mcore's own non-TE pytorch attention)
# flash_attention_2/_3/_4 are deliberately NOT here: they name a SPECIFIC FA version, which is a pin
# dev does not implement (see resolve_megatron_attn_backend). Mapping them to plain 'flash' would
# silently drop the pin and let TE choose, while the equivalent Megatron spellings (flash_2/_3/_4)
# fail fast -- so the same intent got two different outcomes depending on which name the user typed.
# Both spellings now take the same fail-fast path.
# flex_attention is deliberately absent: neither TE nor mcore implements it (no hit for 'flex' in
# either enums.py or TE's dot_product_attention), so there is nothing to map it to.
_HF_TO_MEGATRON_ATTN = {
    'flash_attn': 'flash',
    'sdpa': 'unfused',
    'eager': 'local',
}

# transformers-only kernels with no Megatron counterpart -> rejected rather than silently downgraded.
_HF_ONLY_ATTN_NAMES = ('flex_attention', )


# --- strategy: swift/dev strategy name -> twinkle strategy string ---
_STRATEGY_NAME_MAP = {
    'accelerate': 'accelerate',
    'ddp': 'accelerate',
    'fsdp': 'native_fsdp',
    'native_fsdp': 'native_fsdp',
    'deepspeed': 'deepspeed',
}


_DEV_LOSS_MAPPING: Dict[str, Type] = {}


def register_loss(*names: str) -> Callable[[Type], Type]:

    def decorator(cls: Type) -> Type:
        for name in names:
            _DEV_LOSS_MAPPING[name.lower()] = cls
        # Export the class into twinkle.loss under its own name: set_loss resolves a class NAME
        # through that namespace (construct_class), local and remote alike, so a dev-registered
        # loss must be reachable there once this module has been imported in the process.
        import twinkle.loss
        setattr(twinkle.loss, cls.__name__, cls)
        return cls

    return decorator


def resolve_loss(swift_name: str) -> Type:
    """swift loss name -> twinkle Loss *type*, or a dev-registered one (via ``register_loss``)."""
    from twinkle.loss import torch_loss_mapping

    key = swift_name.lower()
    cls = torch_loss_mapping.get(key) or _DEV_LOSS_MAPPING.get(key)
    if cls is None:
        raise NotImplementedError(
            f"Unknown loss {swift_name!r}. Known: {sorted(torch_loss_mapping)} + dev {sorted(_DEV_LOSS_MAPPING)}"
        )
    return cls


def resolve_optim(swift_name: str) -> str:
    """swift optim name -> twinkle-resolvable torch.optim class name."""
    key = swift_name.lower()
    name = _OPTIM_NAME_MAP.get(key)
    if name is None:
        raise NotImplementedError(f'Unknown optimizer {swift_name!r}. Known: {sorted(_OPTIM_NAME_MAP)}')
    return name


def resolve_optim_target(swift_name: str) -> tuple:
    """swift optim name -> ``(target, extra_kwargs)`` matching transformers' Trainer construction.

    ``target`` is either a twinkle-resolvable class NAME (looked up on torch.optim) or a class TYPE
    when torch.optim has no equivalent -- twinkle's construct_class accepts both. ``extra_kwargs``
    carries the constructor arguments HF applies for that specific name (fused / Adafactor flags),
    which a name-only mapping silently drops.
    """
    key = swift_name.lower()
    name = _OPTIM_NAME_MAP.get(key)
    if name is None:
        raise NotImplementedError(f'Unknown optimizer {swift_name!r}. Known: {sorted(_OPTIM_NAME_MAP)}')
    extra = dict(_OPTIM_EXTRA_KWARGS.get(key, {}))
    if key == 'adafactor':
        # Import the HF implementation, not torch.optim.Adafactor (see _OPTIM_EXTRA_KWARGS).
        from transformers.optimization import Adafactor
        return Adafactor, extra
    return name, extra


def resolve_galore_target(optim_target, *, quantize: bool = False) -> str:
    """Map a resolved base optimizer to its GaLore variant, or refuse one that has no counterpart.

    ``optim_target`` is what :func:`resolve_optim_target` returned: a class NAME for the AdamW family
    and the HF Adafactor CLASS for 'adafactor' (see _OPTIM_EXTRA_KWARGS), so the key is read off
    ``__name__`` for a class. GaLore projects the gradient of the matched weights into a low-rank
    subspace, which only the GaLore* optimizers implement -- so ``use_galore`` swaps the base for its
    variant, and a base with no variant (Adam / SGD / Muon) cannot do GaLore at all and is refused
    here rather than silently training an unprojected optimizer.

    ``quantize`` selects QGaLore -- the quantized low-rank projection, implemented only for the AdamW
    base (twinkle's ``QGaLoreAdamW8bit``, which provisions the external ``q_galore_torch`` optimizer
    and fails loudly at construction if it is missing). Adafactor has no quantized counterpart, so
    ``quantize`` + Adafactor is refused here rather than silently dropping the quantization.
    """
    key = optim_target if isinstance(optim_target, str) else getattr(optim_target, '__name__', None)
    if quantize:
        if key != 'AdamW':
            raise NotImplementedError(
                f'use_galore with galore_quantization has no QGaLore variant for optimizer {key!r}. '
                'QGaLore (quantized low-rank projection) is implemented for the AdamW base only -- set '
                'optim to an adamw variant (e.g. adamw_torch), or drop galore_quantization.')
        return 'QGaLoreAdamW8bit'
    variant = _GALORE_VARIANT.get(key)
    if variant is None:
        raise NotImplementedError(
            f'use_galore has no GaLore variant for optimizer {key!r}. GaLore is implemented for the '
            f'AdamW and Adafactor bases only -- set optim to one of those (e.g. adamw_torch), or drop '
            f'use_galore.')
    return variant


def parse_optim_args(optim_args: Optional[str]) -> dict:
    """Parse a ``"k1=v1,k2=v2"`` optim_args string into kwargs, mirroring HF ``_parse_optim_args``.

    Values are coerced to bool/int/float when unambiguous (the CLI can only deliver strings, but
    optimizer constructors expect real types); anything else is passed through as a string.
    """
    if not optim_args:
        return {}
    parsed: dict = {}
    for mapping in optim_args.replace(' ', '').split(','):
        if '=' not in mapping:
            raise ValueError(f'Invalid optim_args entry {mapping!r}: expected "key=value" pairs separated by ",".')
        key, value = mapping.split('=', 1)
        parsed[key] = _coerce(value)
    return parsed


def _coerce(value: str):
    lowered = value.lower()
    if lowered in ('true', 'false'):
        return lowered == 'true'
    if lowered in ('none', 'null'):
        return None
    for cast in (int, float):
        try:
            return cast(value)
        except ValueError:
            continue
    return value


def _unsupported_scheduler(swift_name: str, *, backend: str, supported: dict, other_backend: str,
                           other_supported: dict) -> NotImplementedError:
    """Build the rejection for an lr_scheduler the given backend cannot run.

    Names the backend that refused, because the two backends support different sets on purpose --
    otherwise "not supported" reads like a dev-wide limitation when the other backend would run it.
    """
    msg = (f'lr_scheduler {swift_name!r} is not supported on the {backend} backend. '
           f'Supported there: {sorted(k for k in supported)}.')
    if swift_name.lower() in other_supported:
        msg += (f' ({swift_name!r} IS supported on the {other_backend} backend -- the two run '
                f'different schedulers, so their sets differ by design.)')
    return NotImplementedError(msg)


def resolve_scheduler(swift_name: str):
    """swift lr_scheduler -> a name twinkle can resolve, a class, or None for constant lr.

    dev's own adapters (dev/scheduler.py) are returned as CLASSES: twinkle resolves a string only
    against [torch.optim.lr_scheduler, twinkle.module.scheduler], and dev's module is in neither, so
    a name would fall through to Plugin.load_plugin and raise.
    """
    key = swift_name.lower()
    if key not in _SCHED_NAME_MAP:
        raise _unsupported_scheduler(
            swift_name,
            backend='Transformers',
            supported=_SCHED_NAME_MAP,
            other_backend='Megatron',
            other_supported=_MEGATRON_DECAY_STYLE_MAP)
    name = _SCHED_NAME_MAP[key]
    if name is None:
        return None
    # Imported lazily so this module stays cheap for callers that only need name lookups.
    from swift.dev.builder import scheduler
    return getattr(scheduler, name, name)


def mcore_version_at_least(min_version: str) -> bool:
    """Whether the installed megatron-core belongs to the ``min_version`` release line or newer.

    ``min_version`` is a release line such as ``'0.16'``; the floor is that line's first release
    candidate (``0.16.0rc0``), so a pre-release of the target line already satisfies it. megatron-core
    lands a feature in ``<line>.0rc0`` before the final release -- muon arrives in 0.16.0rc0 -- and
    legacy swift gates on that same rc (``megatron_args.py: mcore_016``), so an install built against
    the rc must not be rejected by a final-version floor.

    ``megatron.core`` is imported lazily: this is reached only on the megatron backend, where it is
    present, and keeping the import local lets naming.py load on a transformers-only install.
    """
    import megatron.core
    from packaging import version
    floor = min_version if 'rc' in min_version else f'{min_version}.0rc0'
    return version.parse(megatron.core.__version__) >= version.parse(floor)


def resolve_megatron_decay_style(swift_name: str) -> str:
    """swift lr_scheduler -> Megatron lr_decay_style.

    Fail-fast on unsupported names instead of falling back to 'cosine': a silent fallback would
    train a different schedule than requested -- the same class of bug as the old
    constant_with_warmup -> LinearWarmupScheduler mapping on the Transformers path.
    """
    key = swift_name.lower()
    if key not in _MEGATRON_DECAY_STYLE_MAP:
        raise _unsupported_scheduler(
            swift_name,
            backend='Megatron',
            supported=_MEGATRON_DECAY_STYLE_MAP,
            other_backend='Transformers',
            other_supported=_SCHED_NAME_MAP)
    return _MEGATRON_DECAY_STYLE_MAP[key]


def mixed_precision_for(torch_dtype: Optional[str]) -> str:
    """torch_dtype -> twinkle's mixed_precision mode. Shared by both backends so they cannot drift.

    float32 -> 'no' is a DELIBERATE divergence: legacy sets fp16=True for a float32 run, so "full
    precision" there still autocasts to fp16; dev takes float32 at face value instead.
    """
    if torch_dtype == "float32":
        return "no"
    if torch_dtype == "float16":
        return "fp16"
    return "bf16"


def resolve_megatron_attn_backend(attn_impl: Optional[str], mixed_precision: Optional[str] = None):
    """ModelConfig.attn_impl -> a Megatron AttnBackend ENUM member (never a string).

    Returns the ENUM deliberately. mcore stores this on TransformerConfig.attention_backend and tests
    it by identity -- e.g. ``self.attention_backend == AttnBackend.flash``
    (Megatron-LM transformer_config.py:2720). TransformerConfig is a plain dataclass with no type
    coercion, so handing it the string 'flash' type-checks fine and then compares unequal to every
    AttnBackend member: the run would silently take a different kernel than requested. That is the
    same silent-fallback class of bug as the warmup rounding and the min_lr override.

    Accepts BOTH naming conventions, because attn_impl is one shared field and a config written for
    the transformers backend can arrive here unchanged:
      - Megatron's own names pass through: flash / fused / unfused / local / auto.
      - transformers names are translated via _HF_TO_MEGATRON_ATTN (sdpa -> unfused, eager -> local,
        flash_attn|flash_attention_N -> flash). Each has a real Megatron counterpart, so translating
        beats refusing -- and refusing would have made `--attn_impl sdpa` unusable on this backend for
        no reason.
    Only names with NO counterpart are rejected (flex_attention), plus Megatron's flash_N version
    pinning, which legacy implements by mutating transformer_engine globals and dev does not
    reproduce.

    Default (attn_impl unset) is flash, matching legacy swift
    (MegatronArguments.attention_backend = 'flash', megatron_args.py:499) rather than mcore's own
    AttnBackend.auto (transformer_config.py:144). This is a deliberate divergence from the mcore
    default: under auto, TE picks per-shape, and for a Qwen2.5 bf16 causal THD forward it selects the
    FUSED cuDNN kernel, not flash -- so leaving auto in place means dev and legacy run different
    attention kernels on the same config. Measured with TE's own dispatcher
    (get_attention_backend): use_flash=False, use_fused=True (NVTE_F16_arbitrary_seqlen).
    """
    from megatron.core.transformer.enums import AttnBackend

    if attn_impl is None:
        # The DEFAULT (flash) exists only as a legacy-parity kernel choice for bf16. Under fp32
        # (mixed_precision='no') TE's dtype filter kills every flash kernel -- and mcore's flash branch
        # hard-disables the fused AND unfused backends via NVTE_* env, leaving ZERO usable backends and a
        # 'No dot product attention backend is available' crash at the first forward. An UNREQUESTED
        # default must never crash the run: fall back to auto (TE picks the native unfused kernel under
        # fp32). An EXPLICIT --attn_impl flash keeps its fail-fast semantics.
        if mixed_precision == 'no':
            import logging

            logging.getLogger(__name__).warning(
                'attn_impl unset with fp32 weights: the legacy-parity default (flash) is killed by '
                "transformer_engine's fp32 dtype filter, and mcore's flash branch disables the fused and "
                'unfused backends too -- falling back to attention_backend=auto (TE picks the native '
                'unfused kernel). Set --attn_impl explicitly to pin a backend.')
            return AttnBackend.auto
        return AttnBackend.flash
    key = str(attn_impl).lower()
    if key in _HF_ONLY_ATTN_NAMES:
        raise NotImplementedError(
            f'attn_impl={attn_impl!r} has no Megatron equivalent: neither transformer_engine nor '
            f'megatron-core implements it. Megatron kernels are '
            f'{list(MEGATRON_ATTN_BACKEND_NAMES)}; the transformers-style names that DO translate are '
            f'{sorted(_HF_TO_MEGATRON_ATTN)}.')
    if flash_version_pin(key) is not None:
        # A version pin selects the flash KERNEL; the version itself is enforced separately by
        # twinkle's MegatronStrategy (it flips the TE module globals), exactly as legacy collapses
        # its own flash_N to 'flash' after mutating those globals (megatron_args.py:917). Both
        # spellings land here so the same intent behaves identically.
        if flash_version_pin(key) not in FLASH_PIN_SUPPORTED_VERSIONS:
            raise NotImplementedError(
                f'attn_impl={attn_impl!r} pins a FlashAttention version transformer_engine has no '
                f'availability flag for. Supported pins: '
                f'{sorted("flash_%d" % v for v in FLASH_PIN_SUPPORTED_VERSIONS)} (or the '
                f'transformers spelling flash_attention_N).')
        return AttnBackend.flash
    key = _HF_TO_MEGATRON_ATTN.get(key, key)
    if key not in MEGATRON_ATTN_BACKEND_NAMES:
        raise NotImplementedError(f'Unknown attn_impl={attn_impl!r} for the Megatron backend. '
                                  f'Supported: {list(MEGATRON_ATTN_BACKEND_NAMES)} '
                                  f'(transformers-style names also accepted: {sorted(_HF_TO_MEGATRON_ATTN)}).')
    return AttnBackend[key]


def resolve_strategy(swift_name: str) -> str:
    """swift/dev strategy name -> twinkle strategy string."""
    key = swift_name.lower()
    name = _STRATEGY_NAME_MAP.get(key)
    if name is None:
        raise NotImplementedError(f'Unknown strategy {swift_name!r}. Known: {sorted(_STRATEGY_NAME_MAP)}')
    return name


_RESOLVERS = {
    'loss': resolve_loss,
    'optim': resolve_optim,
    'scheduler': resolve_scheduler,
    'megatron_decay_style': resolve_megatron_decay_style,
    'strategy': resolve_strategy,
}


def resolve(category: str, swift_name: str) -> Any:
    """Unified entry: resolve a swift-style name for one of loss/optim/scheduler/strategy.

    Returns a twinkle *type* for 'loss', a twinkle-resolvable *name* string for
    'optim'/'scheduler'/'strategy' (scheduler may return None => constant lr).
    """
    fn = _RESOLVERS.get(category)
    if fn is None:
        raise ValueError(f'Unknown resolve category {category!r}. Known: {sorted(_RESOLVERS)}')
    return fn(swift_name)


def resolve_plugin_class(spec: Any,
                         base: Type,
                         registry: Optional[Mapping[str, Type]] = None,
                         *,
                         kind: str = 'plugin',
                         resolve_id: Optional[Callable[[str], Optional[Type]]] = None) -> Type:
    """Resolve one plugin spec to the implementation CLASS that backs it.

    Every swift extension point selects an implementation the same way, so the resolution lives here
    once instead of each kind re-deriving "is it a name, a class, or something to import". ``spec``
    may be:
      - a class -> itself, after checking it subclasses ``base``;
      - a registered name (a key of ``registry``) -> the class registered under it;
      - a string ``resolve_id`` recognises -> whatever the kind's own id/path resolution returns (a
        model id -> its family loader, a dataset id -> its loader). ``resolve_id`` returning ``None``
        means "not an id I know", and resolution continues to the external-source fallback;
      - any other string -> an external plugin source (a local ``.py`` file, a local folder, or a
        ``hf://`` / ``ms://`` id): twinkle's loader imports it and returns the ``base`` subclass it
        defines. This is the same fallback ``construct_class`` uses, so a hub-hosted plugin resolves
        identically here and inside twinkle.

    Instances are deliberately NOT accepted: this returns a class for the caller to construct with the
    arguments that kind needs (``args=config`` for a reward, engine kwargs for a sampler, a dataset
    info for a loader), which differ per kind and so stay at the call site rather than being forced
    into one signature here.
    """
    if isinstance(spec, type):
        if not issubclass(spec, base):
            raise TypeError(f'{spec.__name__} must subclass {base.__name__} to be used as a {kind}.')
        return spec
    if not isinstance(spec, str):
        raise ValueError(f'{kind} {spec!r} must be a registered name, a class, or an external source.')
    if registry is not None and spec in registry:
        return registry[spec]
    if resolve_id is not None:
        resolved = resolve_id(spec)
        if resolved is not None:
            return resolved
    from twinkle.utils import Plugin
    return Plugin.load_plugin(spec, base)
