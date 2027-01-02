# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

from typing import TYPE_CHECKING, Any, List, Optional

if TYPE_CHECKING:
    from swift.dev.config import ModelConfig, TunerConfig
    from swift.dev.model import TrainableModel

# tuners that are peft-backed and reachable from dev. Anything else fails fast in apply_tuner
# rather than being silently downgraded to LoRA.
SUPPORTED_TUNER_TYPES = ('lora', 'trainable_tokens')

#: task_types that ride a separate classification head needing the modules_to_save treatment above.
#: generative_reranker keeps the CausalLM vocab head (no new module); the PPO value critic rides seq_cls.
_HEAD_SAVING_TASK_TYPES = ('seq_cls', 'reranker')


def _resolve_target_modules(cfg: TunerConfig):
    """target_regex wins over target_modules; collapse the 1-element 'all-linear' list peft wants
    as a bare string."""
    target_modules = cfg.target_regex or cfg.target_modules
    # peft accepts a str ('all-linear'/regex) or a list of module names.
    if isinstance(target_modules, list) and len(target_modules) == 1 and target_modules[0] == 'all-linear':
        target_modules = 'all-linear'
    return target_modules


def is_base_modifying_init(init_weights) -> bool:
    """Whether a peft ``init_lora_weights`` strategy reads or rewrites the base weight at injection.

    The pissa family (pissa / pissa_niter_[N] / olora / corda / lora_ga) and 'loftq' modify the base
    weight, so an adapter trained with one only fits the residual base it produced.
    """
    return isinstance(init_weights, str) and (init_weights.startswith(
        ('pissa', 'corda')) or init_weights in ('olora', 'lora_ga', 'loftq'))


def _resolve_init_weights(cfg: TunerConfig):
    """swift spells it init_weights and accepts the strings 'true'/'false'; peft wants a bool there
    and keeps the real strategy names ('gaussian'/'pissa'/'olora'/...) as-is."""
    init_weights = cfg.init_weights
    if isinstance(init_weights, str) and init_weights.lower() in {'true', 'false'}:
        return init_weights.lower() == 'true'
    # LoRA-GA needs the lora_ga_* parameters (rejected as unsupported) and a separate weight-init pass
    # dev does not run; peft would only raise a confusing error, so reject here with the actual reason.
    if isinstance(init_weights, str) and init_weights.lower().replace('-', '_') == 'lora_ga':
        raise ValueError("init_weights='lora-ga' (LoRA-GA) is not supported by dev: it needs the lora_ga_* parameters "
                         '(rejected as unsupported) and a separate weight-initialization pass dev does not run. Use a '
                         "supported init_weights ('true'/'false'/'gaussian'/'pissa'/'pissa_niter_[N]'/'olora').")
    return init_weights


def _lora_common_kwargs(cfg: TunerConfig, task_type: Optional[str] = None, hf_config: Optional[Any] = None) -> dict:
    """The LoraConfig kwargs shared by every supported tuner here."""
    # A seq_cls / reranker run builds a fresh classification head; LoRA wraps target_modules only, so
    # without the head in modules_to_save the checkpoint reloads with a random head. Copied, not mutated.
    modules_to_save = list(cfg.modules_to_save or [])
    # The 'all-norm'/'all-embedding' shorthands ride through verbatim and are expanded worker-side
    # (twinkle _expand_modules_to_save) against the real modules; megatron rejects 'all-norm'.
    if task_type in _HEAD_SAVING_TASK_TYPES:
        modules_to_save += [name for name in _native_head_names(hf_config) if name not in modules_to_save]
    kwargs = {
        'r': cfg.lora_rank,
        'lora_alpha': cfg.lora_alpha,
        'lora_dropout': cfg.lora_dropout,
        'bias': cfg.lora_bias,
        'target_modules': _resolve_target_modules(cfg),
        'modules_to_save': (modules_to_save or None),
        'use_rslora': cfg.use_rslora,
        'use_dora': cfg.use_dora,
        'init_lora_weights': _resolve_init_weights(cfg),
    }
    # Newer peft additions that default to "unset"; only pass them when requested so an older peft
    # is not handed an unknown kwarg.
    if cfg.target_parameters:
        # requires peft>=0.17.0
        kwargs['target_parameters'] = cfg.target_parameters
    if cfg.trainable_token_indices:
        kwargs['trainable_token_indices'] = cfg.trainable_token_indices
    return kwargs


def _native_head_names(hf_config: Optional[Any]) -> List[str]:
    """The head name(s) to register in ``modules_to_save``: the family's own native head name when it
    resolves, else every standard name.

    Registering all of them is not harmless: vLLM's modules_to_save whitelist is
    ['classifier', 'score'], so mcore's ``output_layer`` makes it refuse the whole adapter. The model
    layer drops these names again when it attaches a readout head instead.
    """
    from twinkle.model.tasks import NATIVE_HEAD_MODULE_NAMES, native_classification_head_spec

    spec = native_classification_head_spec(hf_config) if hf_config is not None else None
    if spec is not None:
        return [spec['name']]
    return list(NATIVE_HEAD_MODULE_NAMES)


def _build_adapter_config(cfg: TunerConfig, *, task_type: Optional[str] = None, hf_config: Optional[Any] = None):
    """Build the peft config for ``cfg.tuner``: lora -> LoraConfig (QLoRA/DoRA/rsLoRA are flags),
    trainable_tokens -> TrainableTokensConfig; anything else raises.

    peft's ``task_type`` FIELD is intentionally NOT set: the CAUSAL_LM wrapper reads
    base_model.config.model_type, which the Megatron path's mcore ModelConfig lacks. The
    ``task_type`` ARGUMENT is dev's (seq_cls/reranker/...), used only for the head-saving rule.
    """
    tuner = cfg.tuner

    if tuner == 'lora':
        from peft import LoraConfig

        return LoraConfig(**_lora_common_kwargs(cfg, task_type=task_type, hf_config=hf_config))

    if tuner == 'trainable_tokens':
        from peft import TrainableTokensConfig

        # Standalone TrainableTokens spells the indices token_indices (LoRA's passthrough field is
        # trainable_token_indices); with no explicit target peft infers the input-embedding module.
        if not cfg.trainable_token_indices:
            raise ValueError('tuner="trainable_tokens" requires trainable_token_indices.')
        kwargs = {}
        if cfg.target_regex or cfg.target_modules != ['all-linear']:
            kwargs['target_modules'] = _resolve_target_modules(cfg)
        return TrainableTokensConfig(token_indices=cfg.trainable_token_indices, **kwargs)

    if tuner == 'full':
        # The recipes test has_adapter() before calling; reaching here with 'full' is a caller
        # that still reads a non-None TunerConfig as "has an adapter".
        raise NotImplementedError(
            'tuner="full" is full-parameter training and installs no adapter: pass tuner_config=None '
            'and skip apply_tuner (recipes test swift.dev.config.has_adapter(tuner_config)).')
    raise NotImplementedError(f'tuner={tuner!r} is not supported by dev; '
                              f"supported: {', '.join(SUPPORTED_TUNER_TYPES)}. "
                              f'(DoRA/rsLoRA are LoRA flags -- use tuner="lora" with '
                              f'use_dora/use_rslora; QLoRA is LoRA + a quantized base model via '
                              f'QuantizeConfig; LoRA+ is the "lorap" optimizer, not a tuner.)')


def apply_tuner(
    model: TrainableModel,
    tuner_cfg: TunerConfig,
    *,
    adapter_name: str = 'default',
    gradient_accumulation_steps: int = 1,
    task_type: Optional[str] = None,
    model_config: Optional[ModelConfig] = None,
) -> None:
    """Install the tuner's adapter on the model -- one entry for every mode.

    Remote models self-dispatch: a readout-head task gets its head through the same adapter
    channel, so the remote branch reads ``model_config``; the local path reads it to bind the head.
    """
    from .remote import RemoteModel, apply_remote_tuner

    if isinstance(model, RemoteModel):
        apply_remote_tuner(
            model,
            tuner_cfg,
            gradient_accumulation_steps,
            task_type=task_type,
            model_config=model_config,
            adapter_name=adapter_name)
        return
    head_kwargs = _local_task_head_kwargs(task_type, model_config)
    # The head-saving rule puts the head names in modules_to_save; the model layer drops them again
    # when it attaches a readout head instead (twinkle ``_patch_adapter``).
    # Resolve the family's native head name from the ModelConfig through the builder's standard
    # config path -- never from a model attribute: under ray the driver-side remote_class handle
    # does not run the component __init__ (twinkle infra/dispatch.py), so instance attributes such
    # as hf_config simply do not exist there and probing them silently degrades to every head name.
    hf_config = None
    if task_type in _HEAD_SAVING_TASK_TYPES and model_config is not None:
        from .model import _build_hf_config
        hf_config = _build_hf_config(model_config)
    adapter_config = _build_adapter_config(tuner_cfg, task_type=task_type, hf_config=hf_config)
    model.add_adapter_to_model(
        adapter_name,
        adapter_config,
        gradient_accumulation_steps=gradient_accumulation_steps,
        freeze_llm=tuner_cfg.freeze_llm,
        freeze_vit=tuner_cfg.freeze_vit,
        freeze_aligner=tuner_cfg.freeze_aligner,
        **head_kwargs,
    )


def _local_task_head_kwargs(task_type: Optional[str], model_config: Optional['ModelConfig']) -> dict:
    """Bind the readout head on the local adapter, mirroring the remote path.

    twinkle's task readout (forward_with_task_readout) requires the adapter to carry a task_head
    bound at add_adapter_to_model(task=...); without it a seq_cls/reranker/decision LoRA run fails
    at the first forward with 'adapter carries no task_head'. causal_lm/embedding/generative_reranker
    ride the base head and bind nothing. The model layer skips the attached head when the model
    builds its own classification head.
    """
    if task_type in (None, 'causal_lm', 'embedding', 'generative_reranker'):
        return {}
    if task_type == 'seq_cls':
        if model_config is None or model_config.num_labels is None:
            raise ValueError('ModelConfig.num_labels is required for task_type="seq_cls".')
        return {'task': 'seq_cls', 'num_labels': model_config.num_labels}
    if task_type == 'reranker':
        num_labels = getattr(model_config, 'num_labels', None) if model_config is not None else None
        return {'task': 'reranker', 'num_labels': num_labels or 1}
    if task_type == 'decision':
        if model_config is None:
            raise ValueError('task_type="decision" needs the ModelConfig to resolve its family loader.')
        from swift.dev.builder.model import _resolve_model_loader
        from swift.dev.model.loader.decision import ScoringLoader

        model_loader = _resolve_model_loader(model_config)
        if not isinstance(model_loader, ScoringLoader):
            raise ValueError(f'task_type="decision" needs a decision family loader; model_type='
                             f'{model_config.model_type!r} resolved {model_loader!r}.')
        return {'task': 'decision', 'task_head_loader': model_loader.task_head_loader()}
    return {}


def attached_head_checkpoint(adapter: Optional[str]) -> bool:
    """True when a client-visible adapter dir carries a separate attached readout head sidecar
    (legacy ``task_head.safetensors``). The unified format stores the head as modules_to_save keys
    inside the adapter instead; :func:`_adapter_carries_head_keys` detects that form."""
    import os
    return bool(adapter) and not adapter.startswith('twinkle://') and os.path.isfile(
        os.path.join(adapter, 'task_head.safetensors'))


def _adapter_carries_head_keys(adapter: Optional[str]) -> bool:
    """True when the adapter carries a trained readout head as modules_to_save keys inside
    adapter_model.safetensors (unified format, no sidecar)."""
    from twinkle.model.base import read_head_adapter_state
    from twinkle.model.tasks import ALL_HEAD_MODULE_NAMES

    if not adapter or adapter.startswith('twinkle://'):
        return False
    # Recognize every head mount name the save side writes: a native family head (score/classifier/
    # output_layer) AND an attached decision/custom head (scoring_head). Scanning only the native
    # names missed the unified decision keys, routing them to the plain load that never restores the
    # head's calibration buffers. Keep this set identical to read_head_adapter_state's default.
    return bool(read_head_adapter_state(adapter, ALL_HEAD_MODULE_NAMES))


def _headless_fallback_family(model_config: Optional['ModelConfig'], model: Any = None) -> bool:
    """Whether the model's family has no native classification class (the generation-class fallback
    that rides an attached readout head). A family with a native head keeps the plain peft load."""
    from .remote import RemoteModel

    # A local model carries the config it was built with; a remote proxy would fetch it over the wire.
    hf_config = None if isinstance(model, RemoteModel) else getattr(model, 'hf_config', None)
    if hf_config is None:
        if model_config is None:
            return False
        from .model import _build_hf_config

        hf_config = _build_hf_config(model_config)
    from twinkle.model.tasks import native_classification_head_spec

    return native_classification_head_spec(hf_config) is None


def _trained_lora_target_modules(adapter: str) -> list:
    """The module suffixes the adapter actually trained, read from its own keys.

    Re-expanding the stored ``target_modules`` (often ``all-linear``) on a different architecture
    would wrap modules the adapter never trained; reading the trained suffixes from
    ``adapter_model.safetensors`` wraps exactly the trained modules. An Embedding target stores
    ``lora_embedding_A`` (no ``.weight``), so both key forms are read.
    """
    import os
    import re
    from safetensors import safe_open
    modules = set()
    with safe_open(os.path.join(adapter, 'adapter_model.safetensors'), framework='pt') as f:
        for key in f.keys():
            match = re.search(r'\.([A-Za-z_]+)\.lora_(?:embedding_)?[AB](?:\.|$)', key)
            if match:
                modules.add(match.group(1))
    return sorted(modules)


def add_trained_adapter(model: Any,
                        adapter: str,
                        adapter_name: str,
                        *,
                        task_type: Optional[str] = None,
                        model_config: Optional['ModelConfig'] = None) -> None:
    """Load a trained adapter, frozen, onto a model built for inference.

    A checkpoint with an attached readout head (legacy sidecar, or unified modules_to_save keys on a
    headless-fallback family) goes through the attached-head channel so the head is rebuilt and
    restored; ``task_type`` / ``model_config`` resolve the head as the remote tuner does. Others are
    added from their directory as-is.
    """
    from .remote import _remote_task_head_kwargs

    needs_attached = attached_head_checkpoint(adapter) or (_adapter_carries_head_keys(adapter)
                                                           and _headless_fallback_family(model_config, model))
    if not needs_attached:
        model.add_adapter_to_model(adapter_name, adapter, is_trainable=False)
        return
    if task_type in (None, 'causal_lm', 'embedding', 'generative_reranker'):
        raise ValueError(f'adapter {adapter!r} carries a trained readout head, but task_type={task_type!r} '
                         'has no readout head to restore it into.')
    model.add_adapter_to_model(
        adapter_name, adapter, is_trainable=False, **_remote_task_head_kwargs(task_type, model_config))


def configure_frozen_adapter(model: Any,
                             template: Any,
                             adapters: List[str],
                             *,
                             role: str,
                             task: Optional[str] = None,
                             num_labels: Optional[int] = None,
                             model_config: Optional['ModelConfig'] = None) -> Any:
    """Load one frozen adapter onto an auxiliary model and bind its processor/template group.

    An attached-head checkpoint goes through the attached-head channel in EVERY mode and is
    refused without a declared readout task. Its model-side processor is deliberately NOT
    replaced: the dev InputProcessor injects explicit ``position_ids``, which a hybrid-attention
    forward routes differently from the ``position_ids=None`` default the host scores with.
    """
    from swift.dev.processor import InputProcessor, processor_kwargs

    if len(adapters) > 1:
        raise ValueError(f'{role}_adapters attaches exactly one adapter per auxiliary model in local mode; '
                         'multiple LoRA adapters on one base merge into one multi-tenant engine under --mode '
                         'remote (a head slot per adapter).')
    # Legacy sidecar, or the unified format on a headless-fallback family (no native classification
    # class): the head must be rebuilt and restored through the attached-head channel. A native-head
    # family keeps the plain peft load, which wraps the native head from its modules_to_save keys.
    needs_attached = adapters and (attached_head_checkpoint(
        adapters[0]) or (_adapter_carries_head_keys(adapters[0]) and _headless_fallback_family(model_config, model)))
    if needs_attached:
        if task is None:
            raise ValueError(f'{role} adapter {adapters[0]!r} carries a trained readout head but no readout '
                             'task was declared for it; pass task=<seq_cls|reranker|decision> so the head is attached.')
        from peft import PeftConfig

        adapter_name = f'{role}_adapter'
        adapter_config = PeftConfig.from_pretrained(adapters[0])
        adapter_config.target_modules = _trained_lora_target_modules(adapters[0])
        # decision rebuilds its family head from the loader's (module, class) NAME -- a built module
        # cannot cross Ray -- so ship the loader exactly as the remote/trained path does; without it
        # twinkle's _build_task_head refuses decision. seq_cls/reranker build a standard head from
        # num_labels and keep the explicit task/num_labels form.
        head_kwargs = (
            _local_task_head_kwargs(task, model_config) if task == 'decision' else {
                'task': task,
                'num_labels': num_labels
            })
        model.add_adapter_to_model(adapter_name, adapter_config, is_trainable=False, **head_kwargs)
        model.load(adapters[0], adapter_name=adapter_name, load_optimizer=False)
        model.set_template(template, adapter_name=adapter_name)
        return model
    if adapters:
        adapter_name = f'{role}_adapter'
        model.add_adapter_to_model(adapter_name, adapters[0], is_trainable=False)
        model.set_processor(InputProcessor, adapter_name=adapter_name, **processor_kwargs(template))
        model.set_template(template, adapter_name=adapter_name)
    else:
        model.set_processor(InputProcessor, **processor_kwargs(template))
        model.set_template(template)
    return model
