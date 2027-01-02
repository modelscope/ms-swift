# Copyright (c) ModelScope Contributors. All rights reserved.
"""swift-style names -> what twinkle can resolve, in one place.

twinkle's ``construct_class`` only ``getattr``s a module (it never consults ``torch_loss_mapping``), so
names like ``'cross_entropy'`` cannot be passed through. The per-category targets differ on purpose:
loss resolves to a type, optimizer and scheduler to a twinkle-resolvable name string.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Mapping, Optional, Type

from swift.dev.utils.logger import get_logger

logger = get_logger()

_FLASH_PIN_FLAGS = {2: 'is_installed', 3: 'v3_is_installed', 4: 'v4_is_installed'}
FLASH_PIN_SUPPORTED_VERSIONS = frozenset(_FLASH_PIN_FLAGS)
_FLASH_PIN_PREFIXES = ('flash_attention_', 'flash_')


def flash_version_pin(attn_impl: Optional[str]) -> Optional[int]:
    """The FlashAttention major version ``attn_impl`` pins, or None when it pins nothing.

    Accepts flash_N / flash_attention_N; prefix matching so a future FA5 hits the caller's
    supported-version check rather than silently passing.
    """
    if attn_impl is None:
        return None
    key = str(attn_impl).lower()
    for prefix in _FLASH_PIN_PREFIXES:
        if key.startswith(prefix) and key[len(prefix):].isdigit():
            return int(key[len(prefix):])
    return None


# optimizer: swift optim name -> torch.optim class name, or a (type, extra_kwargs) pair when the
# name does not map to a plain torch.optim class with default kwargs.
_OPTIM_NAME_MAP = {
    'adamw_torch': 'AdamW',
    'adamw_torch_fused': 'AdamW',
    'adamw': 'AdamW',
    'adam': 'Adam',
    'sgd': 'SGD',
    'adafactor': 'Adafactor',
    # Muon on the transformers backend: selected via optim='muon' (the Megatron `optimizer` knob is
    # rejected here); configure_optimizer builds the required muon_config and passes it to set_optimizer.
    'muon': 'MuonClip',
}

# galore: base optimizer -> GaLore variant; use_galore upgrades the base (only these have variants,
# others are refused). QGaLore is AdamW-only and handled in resolve_galore_target, not in this map.
_GALORE_VARIANT = {
    'AdamW': 'GaLoreAdamW',
    'Adafactor': 'GaLoreAdafactor',
}

# Extra constructor kwargs matching transformers' Trainer: adamw_torch_fused only adds fused=True;
# without it the fused CUDA kernel is silently never used despite being the dev default.
_OPTIM_EXTRA_KWARGS = {
    'adamw_torch_fused': {
        'fused': True
    },
    # HF uses transformers.optimization.Adafactor with these two flags off, not torch.optim.Adafactor;
    # torch's defaults differ and would silently train differently from legacy swift.
    'adafactor': {
        'scale_parameter': False,
        'relative_step': False
    },
}

# scheduler: swift lr_scheduler -> name (resolved by twinkle), CLASS (constructed directly, for the
# HF-backed dev adapters), or None => constant lr. Narrower than HF's SchedulerType by design.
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

# megatron: swift lr_scheduler -> Megatron lr_decay_style; values must stay in Megatron's legal set.
# Keys need not match _SCHED_NAME_MAP; 'WSD' is unmapped (needs decay-step knobs dev has no field for).
_MEGATRON_DECAY_STYLE_MAP = {
    'cosine': 'cosine',
    'linear': 'linear',
    'constant': 'constant',
    'constant_with_warmup': 'constant',
    'inverse_sqrt': 'inverse-square-root',
    # Megatron decays toward min_lr natively: plain cosine plus TrainConfig.min_lr. validate_configs
    # requires min_lr set for this name, since 0.0 would silently be plain cosine.
    'cosine_with_min_lr': 'cosine',
}

# attention kernel: ModelConfig.attn_impl (one shared HF/Megatron field) -> Megatron AttnBackend.
# Megatron's own five values below; transformers-style names are translated by the resolver.
MEGATRON_ATTN_BACKEND_NAMES = ('flash', 'fused', 'unfused', 'local', 'auto')

# transformers attn_impl -> the equivalent Megatron kernel ('flash_attn' pins no version).
# Version-pinned flash_attention_N and flex_attention are deliberately absent (rejected by resolver).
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
        # Export the class into twinkle.loss: set_loss resolves class NAMEs through that namespace
        # (construct_class), local and remote alike.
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
            f'Unknown loss {swift_name!r}. Known: {sorted(torch_loss_mapping)} + dev {sorted(_DEV_LOSS_MAPPING)}')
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
    """Map a resolved base optimizer to its GaLore variant, or refuse one with no counterpart.

    ``optim_target`` is what :func:`resolve_optim_target` returned: a class NAME, or the HF Adafactor
    CLASS (key read off ``__name__``). Only AdamW / Adafactor have GaLore variants; other bases are
    refused rather than silently training unprojected. ``quantize`` selects QGaLore, implemented for
    the AdamW base only (requires the external ``q_galore_torch`` optimizer); quantize + Adafactor
    is refused.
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

    Names the refusing backend: the two backends support different scheduler sets on purpose.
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
    candidate (``0.16.0rc0``), so a pre-release of the target line already satisfies it.
    ``megatron.core`` is imported lazily so this module loads on a transformers-only install.
    """
    import megatron.core
    from packaging import version
    floor = min_version if 'rc' in min_version else f'{min_version}.0rc0'
    return version.parse(megatron.core.__version__) >= version.parse(floor)


def resolve_megatron_decay_style(swift_name: str) -> str:
    """swift lr_scheduler -> Megatron lr_decay_style.

    Fail-fast on unsupported names: a silent fallback to 'cosine' would train a different schedule
    than requested.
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

    float32 -> 'no' deliberately diverges from legacy, which autocasts a float32 run to fp16.
    """
    if torch_dtype == 'float32':
        return 'no'
    if torch_dtype == 'float16':
        return 'fp16'
    return 'bf16'


def resolve_megatron_attn_backend(attn_impl: Optional[str], mixed_precision: Optional[str] = None):
    """ModelConfig.attn_impl -> a Megatron AttnBackend ENUM member (never a string).

    Must return the ENUM: mcore tests attention_backend by identity with no type coercion, so a
    string would silently select a different kernel. Accepts Megatron's own names (flash / fused /
    unfused / local / auto) and translates transformers names via _HF_TO_MEGATRON_ATTN; names with
    no counterpart (flex_attention) and unsupported flash_N version pins are rejected.

    Default (unset) is flash for legacy swift parity, not mcore's auto: under auto TE picks the
    fused cuDNN kernel for a bf16 causal THD forward, diverging from legacy.
    """
    from megatron.core.transformer.enums import AttnBackend

    if attn_impl is None:
        # Under fp32 TE's dtype filter kills flash and mcore's flash branch disables fused/unfused
        # too; an unrequested default must not crash, so fall back to auto. Explicit flash fails fast.
        if mixed_precision == 'no':
            logger.warning('attn_impl unset with fp32 weights: the legacy-parity default (flash) is killed by '
                           "transformer_engine's fp32 dtype filter, and mcore's flash branch disables the fused and "
                           'unfused backends too -- falling back to attention_backend=auto (TE picks the native '
                           'unfused kernel). Set --attn_impl explicitly to pin a backend.')
            return AttnBackend.auto
        # Same trap without any flash-attn installed: mcore's flash branch zeros NVTE_FUSED_ATTN and
        # NVTE_UNFUSED_ATTN, so TE finds no backend at the first forward and raises. An unrequested
        # default falls back to auto (TE picks cuDNN fused); an explicit flash request still fails fast.
        # TE's flash backend serves FA2/FA3/FA4 alike, so any installed version keeps the default;
        # transformers exposes a per-version probe (older releases only the FA2 one).
        from transformers.utils import import_utils as _import_utils
        _fa_probes = ('is_flash_attn_2_available', 'is_flash_attn_3_available', 'is_flash_attn_4_available')
        if not any(getattr(_import_utils, name, lambda: False)() for name in _fa_probes):
            logger.warning('attn_impl unset and no flash-attn (v2/v3/v4) is installed: the legacy-parity default '
                           "(flash) would disable every TE backend (mcore's flash branch zeros NVTE_FUSED_ATTN and "
                           'NVTE_UNFUSED_ATTN) -- falling back to attention_backend=auto. Install flash-attn or '
                           'set --attn_impl explicitly to pin a backend.')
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
        # A version pin selects the flash kernel; the version itself is enforced by twinkle's
        # MegatronStrategy (it flips the TE module globals). Both spellings land here.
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

    ``spec`` may be: a class (checked to subclass ``base``); a registered name (a key of
    ``registry``); a string ``resolve_id`` recognises (returning ``None`` means "not my id" and
    resolution continues); or any other string, treated as an external plugin source (a local
    ``.py`` file, a local folder, or a ``hf://`` / ``ms://`` id) loaded via twinkle's Plugin loader.

    Instances are deliberately NOT accepted: the caller constructs the returned class with the
    kind-specific arguments it needs.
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
