# Copyright (c) ModelScope Contributors. All rights reserved.
# ruff: noqa: C901
from __future__ import annotations

import json
import os
from dataclasses import asdict
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional, Tuple

from swift.dev.template.base import _rendering
from swift.dev.utils.logger import get_logger
from swift.dev.utils.naming import resolve_plugin_class
from swift.dev.utils.plugin import PluginKind, PluginRegistry

if TYPE_CHECKING:
    from swift.dev.config import (DistributedConfig, GenerationConfig, InferConfig, ModelConfig, QuantizeConfig,
                                  RolloutConfig, TemplateConfig, TunerConfig)

logger = get_logger()

#: Built-in engine names; anything else is a custom sampler (by class or source). 'openai' is not
#: an engine either: it resolves in :func:`build_sampler` before the engine table.
SamplerBackend = Literal['vllm', 'sglang', 'transformers']

#: ModelConfig knobs the engines accept, under the name each uses for them; everything else an
#: engine takes goes verbatim through ``engine_args`` -- dev does not mirror engine flags.
_MODEL_KNOB_NAMES = {
    'vllm': {
        'torch_dtype': 'dtype',
        'max_model_len': 'max_model_len'
    },
    'sglang': {
        'torch_dtype': 'dtype',
        'max_model_len': 'context_length'
    },
    'transformers': {
        'torch_dtype': 'dtype',
        'max_model_len': 'max_model_len',
        'attn_impl': 'attn_implementation'
    },
}

# The 'sampler' plugin registry
_SAMPLERS: Dict[str, type] = {}


def _sampler_kind() -> PluginKind:
    """Declare (once) and seed the 'sampler' plugin kind, then return it.

    Lazy: seeding needs twinkle's Sampler base (whose package pulls in vLLM). ``ensure_kind`` is
    atomic -- the DAG resolves resources in parallel threads and check-then-register would race.
    """
    import twinkle.sampler as twinkle_sampler

    PluginRegistry.ensure_kind('sampler', twinkle_sampler.Sampler, config_field='sampler', entries=_SAMPLERS)
    for name, cls in (
        ('vllm', twinkle_sampler.vLLMSampler),
        ('sglang', twinkle_sampler.SGLangSampler),
        ('transformers', twinkle_sampler.TransformersSampler),
    ):
        _SAMPLERS[name] = cls
    return PluginRegistry.kind('sampler')


def _resolve_sampler(spec: Any) -> Tuple[type, Optional[str]]:
    """A ``--sampler`` spec -> ``(sampler class, engine key)``.

    engine key ('vllm'/'sglang'/'transformers'; 'pt' aliases the last) selects the knob mapping /
    LoRA / pooling rules; None = a custom sampler built with engine_args verbatim.
    """
    if spec == 'pt':
        spec = 'transformers'
    if spec in ('client', 'no', 'twinkle'):
        # Legacy remote-generation specs are not migrated; a served model is reached via
        # `--sampler openai --infer_url`, so guard here instead of a 'plugin not found' error.
        raise ValueError(f'sampler={spec!r} (legacy remote generation) is not migrated: v5 samples with the local '
                         'vllm/sglang/transformers backends. For a served model use `--sampler openai --infer_url '
                         '<base_url>` (the OpenAI-compatible /chat/completions API of `swift deploy` or any other '
                         'OpenAI server) instead of a client sampler.')
    kind = _sampler_kind()
    sampler_cls = resolve_plugin_class(spec, kind.base, kind.entries, kind='sampler')
    engine = next((name for name, cls in kind.entries.items() if cls is sampler_cls), None)
    return sampler_cls, engine


#: dev task_types that run a pooling forward, and the head each runs: embedding -> embed (a sentence
#: vector), seq_cls/reranker -> classify. Pooling needs a backend with a pooling head (vLLM/SGLang).
_POOLING_TASK_MAP = {
    'embedding': 'embed',
    'seq_cls': 'classify',
    'reranker': 'classify',
    # System-1 scoring: vLLM serves the d3 / clef poolers, SGLang the kev / clef ones; an explicit
    # sampler that cannot score the record's family is refused in the inferencer's decision router.
    'decision': 'decision',
}

#: dev task_types served by generation rather than a pooling head: causal_lm is plain generation;
#: generative_reranker is decoder-only, scored off its first generated token (run_infer's own math).
_GENERATIVE_TASK_TYPES = ('causal_lm', 'generative_reranker')


def build_engine_args(backend: str,
                      infer_config: Optional['InferConfig'],
                      rollout_config: 'RolloutConfig',
                      distributed_config: Optional['DistributedConfig'] = None) -> Dict[str, Any]:
    """Map inference and rollout Config fields to sampler engine arguments.

    ``infer_config`` is None for a command that has none (an RL rollout, a judge); the transformers
    engine then keeps its own batch ceiling. ``distributed_config`` is given where the sampler IS the
    run (infer / eval / deploy): its ``parallel_spec`` then names the engine's tensor and pipeline
    width; an RL rollout leaves it out, its layout being the trainer's.
    """
    if backend == 'pt':
        backend = 'transformers'
    if backend == 'transformers':
        if infer_config is None:
            return {}
        return {'max_batch_size': infer_config.max_batch_size}
    prefix = f'{backend}_'
    #: Not engine args: ``engine_kwargs`` is merged verbatim below, and the LoRA knobs are owned by
    #: _enable_lora/_max_adapter_rank -- a config default here would squat the key and defeat them.
    excluded = {'engine_kwargs'}
    # SGLangEngine takes tensor_parallel_size/data_parallel_size; forwarding sglang's short
    # tp_size/dp_size names would collide with its explicit keywords (TypeError).
    sglang_rename = {'tp_size': 'tensor_parallel_size', 'dp_size': 'data_parallel_size'}
    result = {}
    for name, value in asdict(rollout_config).items():
        if name.startswith(prefix) and value is not None:
            key = name[len(prefix):]
            if key in excluded:
                continue
            if backend == 'sglang':
                key = sglang_rename.get(key, key)
            result[key] = value
    # Drop only knobs still at their Config default that the installed engine no longer accepts; a
    # user-changed value is left in and raises at the sampler instead of being silenced. A knob the
    # twinkle engine takes itself is not engine-version detail, so it is exempt from the drop.
    if backend in ('sglang', 'vllm'):
        if backend == 'sglang':
            from twinkle.sampler.sglang_sampler import sglang_engine_arg_names as engine_arg_names
            own_params = {'tensor_parallel_size', 'data_parallel_size', 'enable_memory_saver'}
        else:
            from twinkle.sampler.vllm_sampler import vllm_engine_arg_names as engine_arg_names
            own_params = set()
        accepted = engine_arg_names()
        if accepted is not None:
            defaults = {
                name[len(prefix):]: field.default
                for name, field in type(rollout_config).__dataclass_fields__.items() if name.startswith(prefix)
            }
            retired = sorted(k for k in result
                             if k not in accepted and k not in own_params and result[k] == defaults.get(k))
            if retired:
                logger.warning(f'{backend} config: dropping retired/unknown engine knobs at default {retired}')
                for k in retired:
                    del result[k]
    engine_kwargs = getattr(rollout_config, f'{prefix}engine_kwargs', None) or {}
    result.update(engine_kwargs)
    if distributed_config is not None and backend in ('vllm', 'sglang'):
        from swift.dev.config.process import sampler_engine_parallel

        # parallel_spec -- else the engine's own size knobs -- names the engine's tensor and pipeline
        # width (SGLang spells the latter pp_size). Under ray each worker builds one engine on its
        # tp*pp cards and the mesh holds the replicas, so the engine's own data parallelism stays at
        # one. The engine's own kwargs stay the last word over the layout, as over the size knobs.
        tp, pp, _ = sampler_engine_parallel(distributed_config, rollout_config, backend)
        pp_key = 'pipeline_parallel_size' if backend == 'vllm' else 'pp_size'
        result['tensor_parallel_size'] = engine_kwargs.get('tensor_parallel_size', tp)
        result[pp_key] = engine_kwargs.get(pp_key, pp)
        if distributed_config.world_size is not None:
            result['data_parallel_size'] = 1
    return result


def resolve_twinkle_template(template_config: Optional['TemplateConfig'],
                             model_config: 'ModelConfig') -> Dict[str, Any]:
    """dev Configs -> a serializable template spec for a sampler in a Ray actor.

    Returns ``{'template_cls': 'SwiftTemplate', 'template_spec': {...}}``; the worker rebuilds the
    dev Template from it so the sampler encodes with the SAME template the training side built
    from the same Configs. ``template_config=None`` serializes the default TemplateConfig.
    """
    import json
    from dataclasses import asdict

    from swift.dev.builder.template import build_template_spec
    from swift.dev.config import TemplateConfig as _TemplateConfig

    spec = build_template_spec(template_config or _TemplateConfig(), model_config)
    # JsonValue on the wire and in the pinned-config comparison: tuples become lists, which
    # TemplateSpec.from_dict accepts either way.
    template_spec = json.loads(json.dumps(asdict(spec)))
    return {'template_cls': 'SwiftTemplate', 'template_spec': template_spec}


def _derive_sampler_type(backend: str, enable_data_plane: bool = False) -> str:
    """Map a dev backend (+ the data-plane flag) to a twinkle-server ``sampler_type``.

    The async variants give the data plane a non-blocking engine to ride (its rollout submit hands
    back a Future), so enable_data_plane selects them; transformers has none and refuses.
    """
    if backend == 'pt':
        backend = 'transformers'
    if backend == 'vllm':
        return 'vllm_async' if enable_data_plane else 'vllm'
    if backend == 'sglang':
        return 'sglang_async' if enable_data_plane else 'sglang'
    if backend == 'transformers':
        if enable_data_plane:
            raise ValueError('backend="transformers" cannot serve the data plane: sample_to_data_plane needs '
                             "the sampler's non-blocking submit, which only the vllm_async / "
                             'sglang_async backends provide. Use backend="vllm" or "sglang" with '
                             'enable_data_plane, or drop enable_data_plane.')
        return 'torch'
    raise ValueError(
        f'backend={backend!r} has no twinkle-server sampler; `swift deploy` serves vllm, sglang or transformers (pt).')


def _template_engine_kwargs(template: Any, engine: str, kwargs: Dict[str, Any]) -> None:
    """Fill in the engine kwargs a template asks for; ``prepare_engine_kwargs`` reads ``Template.mode``,
    the render mode of the enclosing encode call."""
    if engine != 'vllm' or template is None:
        return
    with _rendering(engine):
        for name, value in template.prepare_engine_kwargs().items():
            kwargs.setdefault(name, value)


def _route_multimodal_seq_cls(model_config: 'ModelConfig', task_type: str, kwargs: Dict[str, Any]) -> None:
    """Route a multimodal-family seq_cls checkpoint to vLLM's multimodal architecture.

    A multimodal-family sequence-classification checkpoint (e.g. ``Qwen3_5ForSequenceClassification``)
    names its weights ``model.language_model.*`` / ``model.visual.*`` plus ``score.weight``. vLLM's
    suffix normalization (``ModelRegistry._normalize_arch``) maps ``*ForSequenceClassification`` onto
    the TEXT ``*ForCausalLM`` backbone, whose loader expects ``model.*`` and rejects the
    ``language_model`` subtree (``ValueError: There is no module or parameter named 'language_model'``).
    Routing the checkpoint to the multimodal ``*ForConditionalGeneration`` implementation (which
    ``as_seq_cls_model`` wraps with the score head) matches the checkpoint's weight names.

    Only fires for a vLLM seq_cls build whose config is genuinely multimodal (has ``vision_config``)
    and whose architecture is ``*ForSequenceClassification``; text-only seq_cls checkpoints and every
    generation/embedding path are untouched. An explicit caller ``hf_overrides``/``convert`` wins.
    """
    if task_type != 'seq_cls':
        return
    if 'hf_overrides' in kwargs or kwargs.get('convert') not in (None, 'auto'):
        return
    from swift.dev.builder.model import _build_hf_config
    try:
        config = _build_hf_config(model_config)
    except Exception as exc:  # noqa: BLE001 - config probe must never break a build that would otherwise load
        logger.warning(f'multimodal seq_cls routing: config probe failed ({exc!r}); leaving architecture unchanged.')
        return
    archs = getattr(config, 'architectures', None) or []
    suffix = 'ForSequenceClassification'
    if not archs or not archs[0].endswith(suffix):
        return
    # Multimodal families carry vision/audio/thinker sub-configs; gate on any, not vision alone (audio/omni seq_cls).
    if not any(getattr(config, k, None) is not None for k in ('vision_config', 'audio_config', 'thinker_config')):
        return  # text-only family: the text backbone the suffix normalization picks is correct
    mm_arch = archs[0][:-len(suffix)] + 'ForConditionalGeneration'
    from vllm.model_executor.models.registry import ModelRegistry
    if mm_arch not in ModelRegistry.get_supported_archs():
        logger.warning(
            f'multimodal seq_cls routing: vLLM has no {mm_arch} implementation; leaving architecture unchanged.')
        return
    kwargs.setdefault('hf_overrides', {'architectures': [mm_arch]})
    kwargs.setdefault('convert', 'classify')


def _route_vllm_arch_alias(model_config: 'ModelConfig', loader: Any, kwargs: Dict[str, Any]) -> None:
    """Route a checkpoint onto the family-declared isomorphic vLLM implementation.

    A family may publish ``vllm_arch_aliases`` (checkpoint architecture -> (vLLM architecture,
    model_type)) when its checkpoint is the same network another release name already implements
    in vLLM. The override fires only when the installed vLLM lacks the checkpoint's own
    architecture and registers the declared target; ``model_type`` travels with it because vLLM
    selects its config class by ``model_type`` and type-checks it in ``get_hf_config``. An explicit
    caller ``hf_overrides`` wins, and a vLLM that registers the checkpoint natively needs no route.
    """
    aliases = getattr(loader, 'vllm_arch_aliases', None) or {}
    if not aliases or 'hf_overrides' in kwargs:
        return
    from swift.dev.builder.model import _build_hf_config
    try:
        config = _build_hf_config(model_config)
    except Exception as exc:  # noqa: BLE001 - config probe must never break a build that would otherwise load
        logger.warning(f'vLLM arch alias routing: config probe failed ({exc!r}); leaving architecture unchanged.')
        return
    archs = getattr(config, 'architectures', None) or []
    if not archs or archs[0] not in aliases:
        return
    from vllm.model_executor.models.registry import ModelRegistry
    supported = ModelRegistry.get_supported_archs()
    if archs[0] in supported:
        return
    target, model_type = aliases[archs[0]]
    if target not in supported:
        logger.warning(f'vLLM arch alias routing: vLLM has no {target} implementation; '
                       'leaving architecture unchanged.')
        return
    kwargs.setdefault('hf_overrides', {'architectures': [target], 'model_type': model_type})
    # The route lands on a GENERATION architecture, so vLLM's suffix normalization no longer sees a
    # *ForSequenceClassification name and will not convert on its own. _route_multimodal_seq_cls
    # cannot supply it either: it gates on the checkpoint's OWN multimodal arch being registered,
    # which is exactly what this route exists to work around. Carry the pooling conversion here.
    if model_config.task_type in ('seq_cls', 'reranker'):
        kwargs.setdefault('convert', 'classify')
    logger.info(f'vLLM arch alias routing: vLLM lacks {archs[0]}; serving it as {target} '
                '(family-declared isomorphic implementation).')


def build_sampler(
    model_config: ModelConfig,
    *,
    backend: Any = 'vllm',
    engine_args: Optional[Dict[str, Any]] = None,
    device_mesh: Any = None,
    template: Any = None,
    adapters: Optional[List[str]] = None,
    remote_group: Optional[str] = None,
    quantize_config: Optional[QuantizeConfig] = None,
    instance_id: Optional[str] = None,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Any:
    """ModelConfig -> a twinkle Sampler, with the template already set.

    Built-in backends map ModelConfig knobs + LoRA/pooling rules (custom samplers get engine_args
    verbatim); engine_args win over mapped knobs; adapters must arrive at construction time.
    ``backend='openai'`` builds no engine: it is the chat-completions client over ``base_url`` (see
    :func:`_build_openai_sampler`), so engine_args / device_mesh / remote_group do not apply.
    """
    if model_config.model is None:
        raise ValueError('ModelConfig.model is required to build a sampler (it is the model id/path).')
    task_type = model_config.task_type or 'causal_lm'
    is_pooling = task_type in _POOLING_TASK_MAP
    if task_type not in _GENERATIVE_TASK_TYPES and not is_pooling:
        raise ValueError(f'build_sampler got task_type={task_type!r}; expected one of the generation tasks '
                         f'{list(_GENERATIVE_TASK_TYPES)} or the pooling tasks {sorted(_POOLING_TASK_MAP)}.')
    if backend == 'openai':
        return _build_openai_sampler(model_config, template, is_pooling, adapters, base_url=base_url, api_key=api_key)
    sampler_cls, engine = _resolve_sampler(backend)
    if is_pooling and engine == 'transformers':
        raise ValueError(f'backend="transformers" cannot serve the pooling task_type={task_type!r}: it has '
                         'no pooling head. Build it with build_model(..) and pass task= instead, or use '
                         'backend="vllm"/"sglang".')

    kwargs = dict(engine_args or {})
    quant_method = getattr(quantize_config, 'quant_method', None)
    if engine is None:
        # A custom sampler owns its engine's knob vocabulary: engine_args pass through verbatim, none
        # of the built-ins' mapping applies; quant_method (transformers load-time) is refused, not dropped.
        if quant_method is not None:
            raise ValueError(
                f'quant_method={quant_method!r} is a Transformers load-time setting and cannot be applied to the '
                f'custom sampler {sampler_cls.__name__}. Quantize inside the sampler, or pass its own engine_args.')
    else:
        if quant_method is not None:
            if engine != 'transformers':
                engine_option = 'vllm_quantization' if engine == 'vllm' else 'sglang_quantization'
                raise ValueError(
                    f'quant_method={quant_method!r} is a Transformers load-time setting and cannot be translated to '
                    f'backend={engine!r}. Use --{engine_option} (or backend-specific engine_args), or rely on the '
                    'quantization metadata embedded in an AWQ/GPTQ checkpoint.')
            from swift.dev.builder.quantization import build_load_quantization_config

            quantization_config = build_load_quantization_config(quantize_config, torch_dtype=model_config.torch_dtype)
            if quantization_config is not None:
                kwargs.setdefault('quantization_config', quantization_config)

        for cfg_name, engine_name in _MODEL_KNOB_NAMES[engine].items():
            value = getattr(model_config, cfg_name, None)
            # setdefault, not assignment: an explicit engine_args entry is the caller's override.
            if value is not None:
                kwargs.setdefault(engine_name, value)
        if is_pooling:
            # Route the model to the backend's pooling forward: vLLM spells it ``runner='pooling'``
            # (swaps the LM head for the pooling head), sglang ``is_embedding=True``.
            if engine == 'vllm':
                kwargs.setdefault('runner', 'pooling')
                _route_multimodal_seq_cls(model_config, task_type, kwargs)
            elif engine == 'sglang':
                kwargs.setdefault('is_embedding', True)
        if adapters:
            _enable_lora(kwargs, engine, adapters)

        # A local single-process build carries no GPU-group assignment: pin TP=1 so engine-side
        # auto-TP does not grab every visible card; explicit engine_args and meshed/remote builds
        # keep their own width.
        if engine in ('vllm', 'sglang') and device_mesh is None and remote_group is None:
            kwargs.setdefault('tensor_parallel_size', 1)

        # The user's explicit trust_remote_code, else a declaring loader's, lands on EVERY built-in
        # engine; with neither the key is left out and each engine keeps its own default.
        # setdefault keeps an explicit engine_args override.
        from swift.dev.builder.model import _resolve_model_loader, effective_trust_remote_code

        trust = effective_trust_remote_code(model_config)
        if trust is not None:
            kwargs.setdefault('trust_remote_code', trust)
        loader = _resolve_model_loader(model_config)
        if loader is not None:
            if engine == 'transformers' and 'model_cls' not in kwargs:
                # A class name survives Ray/JSON and replays the full family construction lifecycle.
                cls = type(loader)
                kwargs.setdefault('model_loader', f'{cls.__module__}:{cls.__name__}')
            elif engine == 'vllm':
                _route_vllm_arch_alias(model_config, loader, kwargs)

    validate_capabilities = getattr(template, 'require_capabilities', None)
    if validate_capabilities is not None:
        from swift.dev.template import TemplateCapability

        required = [TemplateCapability.OUTPUT_POSTPROCESS]
        if engine == 'transformers':
            required.extend((TemplateCapability.HF_GENERATE, TemplateCapability.GENERATE_KWARGS))
        elif engine == 'vllm':
            required.append(TemplateCapability.ENGINE_KWARGS)
        validate_capabilities(*required)

    _template_engine_kwargs(template, engine, kwargs)

    logger.info(f'Building {engine or sampler_cls.__name__} sampler for {model_config.model} with engine_args={kwargs}')
    extra: Dict[str, Any] = {'remote_group': remote_group} if remote_group else {}
    if instance_id is not None:
        if not instance_id:
            raise ValueError('instance_id must be non-empty when provided.')
        extra['instance_id'] = instance_id
    if template is not None:
        # A live template carries the processor, whose class comes from the checkpoint's remote
        # code (transformers_modules.*). That namespace exists only where the remote code was
        # loaded, so pickling the template to a worker dies with ModuleNotFoundError. The spec is
        # a plain dataclass: send it with the class and let the worker rebuild the processor.
        spec = getattr(template, 'spec', None)
        if engine is not None and spec is not None and hasattr(type(template), 'from_spec'):
            extra['template'] = type(template)
            extra['template_kwargs'] = {'template_spec': spec}
        else:
            extra['template'] = template
    return sampler_cls(model_config.model, engine_args=kwargs, device_mesh=device_mesh, **extra)


def _build_openai_sampler(model_config: 'ModelConfig', template: Any, is_pooling: bool, adapters: Optional[List[str]],
                          *, base_url: Optional[str], api_key: Optional[str]) -> Any:
    """backend='openai': the chat-completions API of an already-served model.

    No engine and no local model: ``model`` is the name the server routes on, and the server
    applies its own chat template. A reply carries token ids only when a local ``template`` is
    passed; logprobs are None. Pooling has no OpenAI surface. ``adapters`` are SERVER-side LoRA
    references (a ``twinkle://`` checkpoint or a served weight directory), not a local engine load:
    the rollout forwards each generation's ``adapter_path`` as the request's ``adapter_uri`` and the
    gateway applies the served adapter, so nothing is loaded here.
    """
    from twinkle_agentic.protocol.api_sampler import APISampler
    from twinkle_agentic.protocol.openai import OpenAI

    if is_pooling:
        raise ValueError('backend="openai" cannot serve the pooling task_type='
                         f'{model_config.task_type!r}: the OpenAI API generates text only. Run pooling locally, or '
                         "serve it through the gateway's OpenAI-compatible /embeddings route.")
    if not base_url:
        raise ValueError('backend="openai" needs --infer_url: the OpenAI-compatible base_url of the served model '
                         '(e.g. http://127.0.0.1:8100/v1, a `swift deploy` or any OpenAI server).')
    served_name = getattr(model_config, '_model_id_or_path', None) or model_config.model
    # Local OpenAI-compatible servers ignore the key value but the client library requires one;
    # the community placeholder keeps a local endpoint key-free.
    api = OpenAI(model=served_name, api_key=api_key or 'EMPTY', base_url=base_url)
    return APISampler(api, template)


def _enable_lora(kwargs: Dict[str, Any], backend: str, adapters: List[str]) -> None:
    """Turn on the engine's LoRA machinery, sized for ``adapters``.

    vLLM allocates max_loras slots and rejects ranks above max_lora_rank at request time, so both
    must be right before the first request; the rank is read from each adapter_config.json.
    """
    if backend == 'transformers':
        return  # peft loads adapters into the live module; nothing to reserve.
    if backend == 'vllm':
        kwargs.setdefault('enable_lora', True)
        kwargs.setdefault('max_loras', len(adapters))
        kwargs.setdefault('max_lora_rank', _max_adapter_rank(adapters))
    elif backend == 'sglang':
        kwargs.setdefault('enable_lora', True)
        # The sampler maps this engine-neutral slot cap to the installed sglang's own knob.
        kwargs.setdefault('max_loras', len(adapters))
        # sglang requires max_lora_rank and lora_target_modules up front; derive the TRAINED
        # suffixes from the weights (not the config regex). Explicit engine_args win via setdefault.
        kwargs.setdefault('max_lora_rank', _max_adapter_rank(adapters))
        kwargs.setdefault('lora_target_modules', _sglang_lora_target_modules(adapters))


def supports_synced_lora(backend: str, tuner_config: Optional['TunerConfig']) -> bool:
    """Whether a rollout engine on ``backend`` can take the policy adapter alone over its LoRA channel.

    An online-RL policy publishes its base once and the adapter alone after that: vLLM loads the
    adapter from tensors, sglang materializes it to a path and registers it there. Either way plain
    LoRA only -- no DoRA, no adapter bias, no modules_to_save -- so every other tuner keeps
    publishing merged weights.
    """
    if backend not in ('vllm', 'sglang') or tuner_config is None or tuner_config.tuner != 'lora':
        return False
    return not (tuner_config.use_dora or tuner_config.lora_bias != 'none' or tuner_config.modules_to_save)


def enable_synced_lora(kwargs: Dict[str, Any],
                       backend: str,
                       tuner_config: 'TunerConfig',
                       extra_adapters: Optional[List[str]] = None,
                       model_config: Optional['ModelConfig'] = None) -> None:
    """Turn on the engine's LoRA machinery for an adapter that arrives over the weight-sync channel.

    Unlike :func:`_enable_lora` there is no adapter directory to read ``r`` from -- the policy trains
    its adapter in process -- so the engine is sized from the tuner config that built it. Callers
    gate on :func:`supports_synced_lora`; explicit engine_args still win via setdefault.

    ``extra_adapters`` are reward LoRAs resident alongside the synced one (a sampler-reusing judge
    scores through its own adapter): each takes a slot of its own, and the engine must reserve the
    largest rank and the union of trained targets across all of them. ``model_config`` lets the
    sglang rank account for peft mounting LoRA on FUSED expert parameters at r * branches.
    """
    extra_adapters = extra_adapters or []
    rank = tuner_config.lora_rank
    if extra_adapters:
        rank = max(rank, _max_adapter_rank(extra_adapters))
    kwargs.setdefault('enable_lora', True)
    if backend == 'sglang':
        kwargs.setdefault('lora_target_modules', _synced_lora_targets_with(tuner_config, extra_adapters))
        if model_config is not None:
            # sglang has no engine_kwargs surface, so this rank was derived from the tuner, never
            # named by the user; vLLM's own derivation happens at the config boundary instead.
            required = fused_expert_lora_rank(model_config, kwargs['lora_target_modules'], rank)
            if required > rank:
                logger.warning(f'sglang max_lora_rank {rank} -> {required}: peft mounts the fused expert '
                               'projection at r * fused branches, and the engine reserves the largest rank '
                               'the adapter carries.')
                rank = required
    kwargs.setdefault('max_lora_rank', rank)
    # The synced policy adapter plus one slot per reward LoRA; the sampler maps this engine-neutral
    # cap to the installed engine's own knob.
    kwargs.setdefault('max_loras', 1 + len(extra_adapters))


def _synced_lora_targets_with(tuner_config: 'TunerConfig', extra_adapters: List[str]) -> List[str]:
    """sglang's ``lora_target_modules`` covering the in-process adapter AND the resident reward LoRAs:
    a module any of them trains must be declared, or that adapter's weights have nowhere to land."""
    synced = _synced_lora_target_modules(tuner_config)
    if not extra_adapters or 'all' in synced:
        return synced
    resident = _sglang_lora_target_modules(extra_adapters)
    if 'all' in resident:
        return ['all']
    return sorted(set(synced) | set(resident))


def _synced_lora_target_modules(tuner_config: 'TunerConfig') -> List[str]:
    """sglang's ``lora_target_modules`` for an in-process adapter: the tuner's own targets, with the
    ``all`` / ``all-linear`` sentinels folded into sglang's ``all``."""
    targets = [module for module in (tuner_config.target_modules or []) if module]
    if not targets or any(module in ('all', 'all-linear') for module in targets):
        return ['all']
    return targets


def _sglang_lora_target_modules(adapters: List[str]) -> List[str]:
    """Union of the trained module suffixes across ``adapters`` for sglang's ``lora_target_modules``.

    Reads trained suffixes from each adapter's weights; with no readable weights fall back to
    sglang's ``all`` sentinel -- never an empty list, which trips the startup assertion.
    """
    from .adapter import _trained_lora_target_modules

    modules: set = set()
    for adapter in adapters:
        weights_path = os.path.join(adapter, 'adapter_model.safetensors')
        if not os.path.isfile(weights_path):
            logger.warning(f'No adapter_model.safetensors under {adapter}; '
                           "falling back to lora_target_modules=['all'] for sglang.")
            continue
        modules.update(_trained_lora_target_modules(adapter))
    return sorted(modules) if modules else ['all']


def fused_expert_lora_rank(model_config: 'ModelConfig', targets: Optional[List[str]], base_rank: int) -> int:
    """Rank an engine must reserve when peft mounts LoRA on FUSED expert parameters.

    peft's transformers-v5 MoE converter writes ``rank_pattern[fused] = r * len(branches)``
    (gate_up_proj carries w1+w3), and the engines size against max(r, *rank_pattern.values()).
    Reads peft's own fusion tables so the multiplier is not restated here; a peft without that
    converter has no fused targets, so the base rank is already correct.
    """
    try:
        from peft.utils.transformers_weight_conversion import _MODEL_TO_CONVERSION_PATTERN, _MOE_FUSED_TARGETS
    except ImportError:
        return base_rank
    from transformers import PretrainedConfig
    try:
        config_dict, _ = PretrainedConfig.get_config_dict(model_config.model, revision=model_config.model_revision)
    except Exception:
        # A hub id or remote config that cannot be read here: keep the base rank, and the engine
        # refuses loudly at the first adapter if it turns out to need more.
        return base_rank
    fused = _MOE_FUSED_TARGETS.get(_MODEL_TO_CONVERSION_PATTERN.get(config_dict.get('model_type')), {})
    names = [t for t in (targets or []) if t]
    covers_all = not names or any(t in ('all', 'all-linear') for t in names)
    multiplier = 1
    for branches in fused.values():
        if covers_all or all(any(t == b or t.endswith(f'.{b}') for t in names) for b in branches):
            multiplier = max(multiplier, len(branches))
    return base_rank * multiplier


def _max_adapter_rank(adapters: List[str], default: int = 16) -> int:
    """Largest EFFECTIVE rank across the adapters; ``default`` when none can be read.

    vLLM reserves against max(r, *rank_pattern.values()) (PEFTHelper.validate_legal), and peft's fused
    MoE converter writes r*branches into rank_pattern, so reading r alone under-reserves the engine.
    """
    ranks = []
    for adapter in adapters:
        config_path = os.path.join(adapter, 'adapter_config.json')
        if not os.path.isfile(config_path):
            # Hub ids are only resolved later by the sampler, so the rank is not knowable here.
            logger.warning(f'No adapter_config.json under {adapter}; falling back to max_lora_rank={default}.')
            continue
        with open(config_path, encoding='utf-8') as f:
            config = json.load(f)
        ranks.append(max([int(config.get('r', default)), *(config.get('rank_pattern') or {}).values()]))
    return max(ranks) if ranks else default


def apply_generation_baseline(generation_config: Optional[GenerationConfig], model_id: Optional[str]) -> None:
    """Fill unset sampling knobs from the model's own ``generation_config.json``; explicit knobs win.

    The model's declared sampling defaults survive when the caller sets nothing.
    ``GenerationConfig.generation_config`` (path, directory, or HF instance) overrides the model
    id as the source.
    """
    if generation_config is None:
        return
    source = generation_config.generation_config
    try:
        if source is None:
            if not model_id:
                return
            from transformers import GenerationConfig as HfGenerationConfig

            source = HfGenerationConfig.from_pretrained(model_id)
        elif isinstance(source, str):
            from transformers import GenerationConfig as HfGenerationConfig

            source = HfGenerationConfig.from_pretrained(source)
    except OSError:
        # No generation_config.json beside the model -- the common case for a plain LLM.
        return
    for name in ('max_new_tokens', 'temperature', 'top_k', 'top_p', 'repetition_penalty'):
        value = getattr(source, name, None)
        if value is None or getattr(generation_config, name, None) is not None:
            continue
        if name == 'top_k' and value == 0:
            value = -1  # HF spells "disabled" as 0; the sampler side spells it -1 (legacy mapping)
        setattr(generation_config, name, value)


def to_sampling_params(generation_config: Optional[GenerationConfig] = None, **overrides) -> Any:
    """GenerationConfig -> twinkle SamplingParams (the mapping itself is :func:`sampling_params_dict`)."""
    from twinkle.data_format import SamplingParams

    return SamplingParams(**sampling_params_dict(generation_config, **overrides))


def sampling_params_dict(generation_config: Optional[GenerationConfig] = None, **overrides) -> Dict[str, Any]:
    """GenerationConfig -> the set sampling knobs as a dict, under twinkle ``SamplingParams`` names.

    Only set fields are carried (twinkle's defaults stand); names map max_new_tokens -> max_tokens,
    stop_words -> stop, logprobs+top_logprobs -> one int (vLLM semantics). ``overrides`` win.
    """
    params: Dict[str, Any] = {}
    if generation_config is not None:
        _reject_unsupported(generation_config)
        if generation_config.max_new_tokens is not None:
            params['max_tokens'] = generation_config.max_new_tokens
        for name in ('temperature', 'top_k', 'top_p', 'repetition_penalty'):
            value = getattr(generation_config, name)
            if value is not None:
                if name == 'top_k' and value == 0:
                    # HF spells "disabled" top_k as 0; the sampler side spells it -1 (also for an
                    # explicit --top_k 0 or an API-built GenerationConfig).
                    value = -1
                params[name] = value
        if generation_config.stop_words:
            params['stop'] = list(generation_config.stop_words)
        if generation_config.logprobs:
            params['logprobs'] = generation_config.top_logprobs or 0
    params.update(overrides)
    return params


def _reject_unsupported(generation_config: GenerationConfig) -> None:
    """Fail loudly on GenerationConfig knobs twinkle's SamplingParams has no field for."""
    # top_logprobs only rides the logprobs flag (``params['logprobs'] = top_logprobs or 0`` is built
    # under it); alone it is silently ignored, so refuse the dead combination here.
    if generation_config.top_logprobs is not None and not generation_config.logprobs:
        raise ValueError(f'top_logprobs={generation_config.top_logprobs} needs --logprobs true: the top-k logprobs '
                         'only ride the logprobs flag, so without it the setting is silently ignored.')
    if generation_config.num_beams and generation_config.num_beams > 1:
        raise ValueError(f'num_beams={generation_config.num_beams} is not supported: twinkle SamplingParams '
                         'has no beam-search field. Use num_samples for parallel sampling instead.')
    if generation_config.structured_outputs_regex:
        raise ValueError('structured_outputs_regex is not supported: twinkle SamplingParams has no '
                         'guided-decoding field. Pass the engine its own guided-decoding args via '
                         'engine_args if the backend supports them.')


def sampled_texts(responses: List[Any]) -> List[List[str]]:
    """SampleResponse list -> the decoded text of each sequence, grouped per input."""
    return [[seq.decoded for seq in response.sequences] for response in responses]


def pooling_task_for(task_type: Optional[str]) -> str:
    """dev ``task_type`` -> the twinkle/vLLM pooling head name, or ``None`` for a generation task."""
    return _POOLING_TASK_MAP.get(task_type or 'causal_lm')


def is_pooling_task(task_type: Optional[str]) -> bool:
    """Whether ``task_type`` is a pooling forward rather than generation."""
    return (task_type or 'causal_lm') in _POOLING_TASK_MAP


def to_pooling_params(task_type: Optional[str] = None, **overrides) -> Any:
    """dev ``task_type`` (+ overrides) -> twinkle ``PoolingParams``.

    task_type selects the head (default embed); reranker also sets is_cross_encoder (vLLM infers it
    from the model, sglang routes on it). ``overrides`` carry the post-processing knobs.
    """
    from twinkle.data_format import PoolingParams

    task_type = task_type or 'causal_lm'
    params: Dict[str, Any] = {'task': pooling_task_for(task_type) or 'embed'}
    if task_type == 'reranker':
        params['is_cross_encoder'] = True
    params.update(overrides)
    return PoolingParams(**params)


def pooled_data(responses: List[Any]) -> List[List[float]]:
    """PoolingResponse list -> the pooled floats of each, one entry per input."""
    return [list(response.data) for response in responses]
