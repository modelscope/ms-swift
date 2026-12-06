# Copyright (c) ModelScope Contributors. All rights reserved.
# ruff: noqa: C901
from __future__ import annotations
import os
from dataclasses import asdict
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional, Tuple

import json

from swift.dev.utils.logger import get_logger
from swift.dev.utils.naming import resolve_plugin_class
from swift.dev.utils.plugin import PluginKind, PluginRegistry

if TYPE_CHECKING:
    from swift.dev.config import (
        GenerationConfig,
        InferConfig,
        ModelConfig,
        QuantizeConfig,
        RolloutConfig,
        TemplateConfig,
    )

logger = get_logger()

#: Built-in engine names a ``--sampler`` resolves to with no external source; anything else is a
#: custom sampler, reached by class or by source (see :func:`_resolve_sampler`). 'openai' is not an
#: engine either: it resolves in :func:`build_sampler` before the engine table.
SamplerBackend = Literal["vllm", "sglang", "transformers"]

#: ModelConfig knobs the engines accept, under the name each uses for them; everything else an
#: engine takes goes verbatim through ``engine_args`` -- dev does not mirror engine flags.
_MODEL_KNOB_NAMES = {
    "vllm": {"torch_dtype": "dtype", "max_model_len": "max_model_len"},
    "sglang": {"torch_dtype": "dtype", "max_model_len": "context_length"},
    "transformers": {"torch_dtype": "dtype", "max_model_len": "max_model_len", "attn_impl": "attn_implementation"},
}

# The 'sampler' plugin registry
_SAMPLERS: Dict[str, type] = {}


def _sampler_kind() -> PluginKind:
    """Declare (once) and seed the 'sampler' plugin kind, then return it.

    Lazy: seeding needs twinkle's Sampler base (whose package pulls in vLLM), so it runs here where
    the engine stack is imported anyway; engines are seeded by name into the table plugins share.
    ``ensure_kind`` makes the declare-or-fetch atomic -- the DAG builds concurrently-ready resources
    in parallel threads, and with a plain check-then-register two first resolves both register and
    the second dies on the duplicate.
    """
    import twinkle.sampler as twinkle_sampler

    PluginRegistry.ensure_kind("sampler", twinkle_sampler.Sampler, config_field="sampler", entries=_SAMPLERS)
    for name, cls in (
        ("vllm", twinkle_sampler.vLLMSampler),
        ("sglang", twinkle_sampler.SGLangSampler),
        ("transformers", twinkle_sampler.TransformersSampler),
    ):
        _SAMPLERS[name] = cls
    return PluginRegistry.kind("sampler")


def _resolve_sampler(spec: Any) -> Tuple[type, Optional[str]]:
    """A ``--sampler`` spec -> ``(sampler class, engine key)``.

    engine key ('vllm'/'sglang'/'transformers'; 'pt' aliases the last) selects the knob mapping /
    LoRA / pooling rules; None = a custom sampler built with engine_args verbatim.
    """
    if spec == "pt":
        spec = "transformers"
    if spec in ("client", "no", "twinkle"):
        # legacy's remote-generation sampler ('client'; 'twinkle' briefly replaced it in v5) and its
        # preprocessing-only 'no'. A served model is reached through its OpenAI API (`--sampler
        # openai --infer_url`), never a swift-side engine; without this guard the spec falls into
        # plugin resolution and dies with an unrelated "plugin not found" error.
        raise ValueError(
            f"sampler={spec!r} (legacy remote generation) is not migrated: v5 samples with the local "
            "vllm/sglang/transformers backends. For a served model use `--sampler openai --infer_url "
            "<base_url>` (the OpenAI-compatible /chat/completions API of `swift deploy` or any other "
            "OpenAI server) instead of a client sampler."
        )
    kind = _sampler_kind()
    sampler_cls = resolve_plugin_class(spec, kind.base, kind.entries, kind="sampler")
    engine = next((name for name, cls in kind.entries.items() if cls is sampler_cls), None)
    return sampler_cls, engine


#: dev task_types that run a pooling forward, and the head each runs: embedding -> embed (a sentence
#: vector), seq_cls/reranker -> classify. Pooling needs a backend with a pooling head (vLLM/SGLang).
_POOLING_TASK_MAP = {
    "embedding": "embed",
    "seq_cls": "classify",
    "reranker": "classify",
    # System-1 scoring: the engine's decision pooler scores each record's options. Only SGLang
    # serves it, and only for the kev / clef checkpoint families (twinkle PoolingParams validates
    # the family); the route in inferencer falls back to the transformers forward for every other one.
    "decision": "decision",
}

#: dev task_types served by generation rather than a pooling head: causal_lm is plain generation;
#: generative_reranker is decoder-only, scored off its first generated token (run_infer's own math).
_GENERATIVE_TASK_TYPES = ("causal_lm", "generative_reranker")


def build_engine_args(
    backend: str, infer_config: Optional["InferConfig"], rollout_config: "RolloutConfig"
) -> Dict[str, Any]:
    """Map inference and rollout Config fields to sampler engine arguments.

    ``infer_config`` is None for a command that has none (an RL rollout, a judge); the transformers
    engine then keeps its own batch ceiling.
    """
    if backend == "pt":
        backend = "transformers"
    if backend == "transformers":
        if infer_config is None:
            return {}
        return {"max_batch_size": infer_config.max_batch_size}
    prefix = f"{backend}_"
    #: Not engine args: ``engine_kwargs`` is merged verbatim below, and the LoRA knobs are owned by
    #: _enable_lora/_max_adapter_rank -- a config default here would squat the key and defeat them.
    excluded = {"engine_kwargs"}
    # sglang spells its parallel sizes tp_size/dp_size on sglang.Engine, but SGLangEngine takes them
    # as tensor_parallel_size/data_parallel_size; forwarding the short names would collide with the
    # engine's own explicit keywords (``dict(tp_size=..., **engine_kwargs)`` -> TypeError).
    sglang_rename = {"tp_size": "tensor_parallel_size", "dp_size": "data_parallel_size"}
    result = {}
    for name, value in asdict(rollout_config).items():
        if name.startswith(prefix) and value is not None:
            key = name[len(prefix) :]
            if key in excluded:
                continue
            if backend == "sglang":
                key = sglang_rename.get(key, key)
            result[key] = value
    # Only a knob still at its Config default may be dropped here (e.g. enable_ep_moe=False, retired
    # in sglang 0.5.x): SGLangSampler validates engine_args fail-loud, and such a default forwarded
    # by the loop above would raise there before SGLangEngine's warn-and-drop lane runs. A value the
    # user changed is left in on purpose -- dropping it would silence a knob they asked for, so it
    # raises at the sampler instead. Judged against twinkle's public probe; the ImportError case
    # (sglang not installed, e.g. a client-only process) leaves the args untouched.
    if backend == "sglang":
        from twinkle.sampler.sglang_sampler import sglang_engine_arg_names

        accepted = sglang_engine_arg_names()
        if accepted is not None:
            own_params = {"tensor_parallel_size", "data_parallel_size", "enable_memory_saver"}
            defaults = {name[len("sglang_") :]: field.default for name, field in type(rollout_config).__dataclass_fields__.items()
                        if name.startswith("sglang_")}
            retired = sorted(k for k in result if k not in accepted and k not in own_params and result[k] == defaults.get(k))
            if retired:
                logger.warning(f"sglang config: dropping retired/unknown engine knobs at default {retired}")
                for k in retired:
                    del result[k]
    result.update(getattr(rollout_config, f"{prefix}engine_kwargs", None) or {})
    return result


def resolve_twinkle_template(
    template_config: Optional["TemplateConfig"], model_config: "ModelConfig"
) -> Dict[str, Any]:
    """dev Configs -> a serializable template spec for a sampler in a Ray actor.

    Returns ``{'template_cls': 'SwiftTemplate', 'template_spec': {...}}`` -- the NAME ``register`` (the
    swift worker-startup hook) exports into ``twinkle.template`` plus the JSON form of the dev
    ``TemplateSpec``. The worker rebuilds the dev Template from it (``Template.from_spec``), so the
    served sampler encodes with the SAME template the training side built from the same Configs --
    twinkle's own family map only covers a handful of models and would otherwise hand a swift-only
    family (e.g. gemma) the generic jinja ``Template``. The same shape is what the remote client
    paths post (``recipe/utils.py`` / ``builders/remote.py``), so a client's ``set_template`` against
    this deployment's pin is idempotent when the Configs agree.

    ``template_config=None`` (a client that only knows the model) serializes the default TemplateConfig.
    """
    from dataclasses import asdict
    import json

    from swift.dev.builder.template import build_template_spec
    from swift.dev.config import TemplateConfig as _TemplateConfig

    spec = build_template_spec(template_config or _TemplateConfig(), model_config)
    # JsonValue on the wire and in the pinned-config comparison: tuples become lists, which
    # TemplateSpec.from_dict accepts either way.
    template_spec = json.loads(json.dumps(asdict(spec)))
    return {"template_cls": "SwiftTemplate", "template_spec": template_spec}


def _derive_sampler_type(backend: str, enable_data_plane: bool = False) -> str:
    """Map a dev backend (+ the data-plane flag) to a twinkle-server ``sampler_type``.

    The async variants give the data plane a non-blocking engine to ride (its rollout submit hands
    back a Future), so enable_data_plane selects them; transformers has none and refuses.
    """
    if backend == "pt":
        backend = "transformers"
    if backend == "vllm":
        return "vllm_async" if enable_data_plane else "vllm"
    if backend == "sglang":
        return "sglang_async" if enable_data_plane else "sglang"
    if backend == "transformers":
        if enable_data_plane:
            raise ValueError(
                'backend="transformers" cannot serve the data plane: sample_to_data_plane needs '
                "the sampler's non-blocking submit, which only the vllm_async / "
                'sglang_async backends provide. Use backend="vllm" or "sglang" with '
                "enable_data_plane, or drop enable_data_plane."
            )
        return "torch"
    raise ValueError(
        f"backend={backend!r} has no twinkle-server sampler; `swift deploy` serves vllm, sglang or transformers (pt)."
    )


def build_sampler(
    model_config: ModelConfig,
    *,
    backend: Any = "vllm",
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
        raise ValueError("ModelConfig.model is required to build a sampler (it is the model id/path).")
    task_type = model_config.task_type or "causal_lm"
    is_pooling = task_type in _POOLING_TASK_MAP
    if task_type not in _GENERATIVE_TASK_TYPES and not is_pooling:
        raise ValueError(
            f"build_sampler got task_type={task_type!r}; expected one of the generation tasks "
            f"{list(_GENERATIVE_TASK_TYPES)} or the pooling tasks {sorted(_POOLING_TASK_MAP)}."
        )
    if task_type == "decision" and isinstance(backend, str) and backend != "sglang":
        # A custom sampler (a class, not a built-in name) owns its own decision support; the built-in
        # vLLM pooling runner has no decision head and transformers has no pooling head at all.
        raise ValueError(
            f'task_type="decision" is served by the SGLang sampler only, got backend={backend!r}. '
            'Use --sampler sglang for a kev / clef checkpoint, or the transformers forward.'
        )
    if backend == "openai":
        return _build_openai_sampler(
            model_config, template, is_pooling, adapters, base_url=base_url, api_key=api_key)
    sampler_cls, engine = _resolve_sampler(backend)
    if is_pooling and engine == "transformers":
        raise ValueError(
            f'backend="transformers" cannot serve the pooling task_type={task_type!r}: it has '
            "no pooling head. Build it with build_model(..) and pass task= instead, or use "
            'backend="vllm"/"sglang".'
        )

    kwargs = dict(engine_args or {})
    quant_method = getattr(quantize_config, "quant_method", None)
    if engine is None:
        # A custom sampler owns its engine's knob vocabulary: engine_args pass through verbatim, none
        # of the built-ins' mapping applies; quant_method (transformers load-time) is refused, not dropped.
        if quant_method is not None:
            raise ValueError(
                f"quant_method={quant_method!r} is a Transformers load-time setting and cannot be applied to the "
                f"custom sampler {sampler_cls.__name__}. Quantize inside the sampler, or pass its own engine_args."
            )
    else:
        if quant_method is not None:
            if engine != "transformers":
                engine_option = "vllm_quantization" if engine == "vllm" else "sglang_quantization"
                raise ValueError(
                    f"quant_method={quant_method!r} is a Transformers load-time setting and cannot be translated to "
                    f"backend={engine!r}. Use --{engine_option} (or backend-specific engine_args), or rely on the "
                    "quantization metadata embedded in an AWQ/GPTQ checkpoint."
                )
            from swift.dev.builder.quantization import build_load_quantization_config

            quantization_config = build_load_quantization_config(quantize_config, torch_dtype=model_config.torch_dtype)
            if quantization_config is not None:
                kwargs.setdefault("quantization_config", quantization_config)

        for cfg_name, engine_name in _MODEL_KNOB_NAMES[engine].items():
            value = getattr(model_config, cfg_name, None)
            # setdefault, not assignment: an explicit engine_args entry is the caller's override.
            if value is not None:
                kwargs.setdefault(engine_name, value)
        if is_pooling:
            # Route the model to the backend's pooling forward: vLLM spells it ``runner='pooling'``
            # (swaps the LM head for the pooling head), sglang ``is_embedding=True``.
            if engine == "vllm":
                kwargs.setdefault("runner", "pooling")
            elif engine == "sglang":
                kwargs.setdefault("is_embedding", True)
        if adapters:
            _enable_lora(kwargs, engine, adapters)

        # A local single-process build (no DeviceMesh, no remote group) carries no GPU-group
        # assignment: CUDA_VISIBLE_DEVICES is the whole machine, not a replica's share. The
        # engine-side auto-TP (vLLMSampler / SGLangSampler) would read it as the TP width and
        # grab every visible card -- on a 3-card box a 4-head model then dies with "Total number
        # of attention heads (4) must be divisible by tensor parallel size (3)". Every CLI and
        # recipe path already pins TP from RolloutConfig (vllm_tensor_parallel_size / sglang_tp_size,
        # default 1) through build_engine_args (cli/infer.py, cli/eval.py, build_rl_sampler); apply
        # the same default here so a programmatic run_infer(engine_args=...) build agrees with the
        # CLI instead of silently widening to the host's card count. An explicit engine_args entry
        # still wins, and meshed / remote builds keep the engine-side auto-detect over the devices
        # Ray actually assigned them.
        if engine in ("vllm", "sglang") and device_mesh is None and remote_group is None:
            kwargs.setdefault("tensor_parallel_size", 1)

        # A family whose loader declares trust_remote_code needs it on EVERY built-in engine: its
        # checkpoints ship remote code (auto_map) that must execute, while the twinkle engine
        # defaults do not (TransformersEngine defaults False, VLLMEngine True). A loader that does
        # not declare it says nothing here, so each engine keeps its own default instead of being
        # fed the loader's class default False. setdefault keeps an explicit engine_args override.
        # Without this, a remote-code family (e.g. PaddleOCR-VL-1.5, whose bundled modeling is the
        # only working implementation) loads the broken in-tree class on the transformers engine.
        from swift.dev.builder.model import _resolve_model_loader

        loader = _resolve_model_loader(model_config)
        if loader is not None:
            if loader.trust_remote_code:
                kwargs.setdefault("trust_remote_code", True)
            if engine == 'transformers' and 'model_cls' not in kwargs:
                # A class name survives Ray/JSON and replays the full family construction lifecycle.
                cls = type(loader)
                kwargs.setdefault('model_loader', f'{cls.__module__}:{cls.__name__}')

    validate_capabilities = getattr(template, "require_capabilities", None)
    if validate_capabilities is not None:
        from swift.dev.template import TemplateCapability

        required = [TemplateCapability.OUTPUT_POSTPROCESS]
        if engine == "transformers":
            required.extend((TemplateCapability.HF_GENERATE, TemplateCapability.GENERATE_KWARGS))
        elif engine == "vllm":
            required.append(TemplateCapability.ENGINE_KWARGS)
        validate_capabilities(*required)

    logger.info(f"Building {engine or sampler_cls.__name__} sampler for {model_config.model} with engine_args={kwargs}")
    extra: Dict[str, Any] = {"remote_group": remote_group} if remote_group else {}
    if instance_id is not None:
        if not instance_id:
            raise ValueError("instance_id must be non-empty when provided.")
        extra["instance_id"] = instance_id
    if template is not None:
        extra["template"] = template
    return sampler_cls(model_config.model, engine_args=kwargs, device_mesh=device_mesh, **extra)


def _build_openai_sampler(model_config: "ModelConfig", template: Any, is_pooling: bool, adapters: Optional[List[str]], *,
                          base_url: Optional[str], api_key: Optional[str]) -> Any:
    """backend='openai': the chat-completions API of an already-served model.

    No engine and no local model: ``model`` is the user-typed ``--model``, the name the server
    routes on (a `swift deploy` public name such as an adapter's, or any OpenAI server's model id),
    and the server applies its own chat template to the messages it is posted. ``APISampler``
    tokenises the reply only when a caller hands in a local ``template``; the infer paths pass
    none, so a reply carries no token ids (no client-side token count) and the server's text is
    the answer. Logprobs are None: the API returns none. Pooling and local LoRA have no OpenAI
    surface -- a served LoRA is the server's business.
    """
    from twinkle_agentic.protocol.api_sampler import APISampler
    from twinkle_agentic.protocol.openai import OpenAI

    if is_pooling:
        raise ValueError(
            'backend="openai" cannot serve the pooling task_type='
            f'{model_config.task_type!r}: the OpenAI API generates text only. Run pooling locally, or '
            "serve it through the gateway's OpenAI-compatible /embeddings route."
        )
    if adapters:
        raise ValueError(
            f'backend="openai" received local adapters {adapters!r}: a local adapter directory cannot '
            "load into a served model. Serve the merged or LoRA-loaded model with `swift deploy` and "
            "point --infer_url at it, or run the local backends."
        )
    if not base_url:
        raise ValueError(
            'backend="openai" needs --infer_url: the OpenAI-compatible base_url of the served model '
            '(e.g. http://127.0.0.1:8100/v1, a `swift deploy` or any OpenAI server).')
    served_name = getattr(model_config, "_model_id_or_path", None) or model_config.model
    # Local OpenAI-compatible servers ignore the key value but the client library refuses to
    # construct without one -- the community placeholder keeps a local endpoint key-free (same as
    # eval's --eval_url path).
    api = OpenAI(model=served_name, api_key=api_key or "EMPTY", base_url=base_url)
    return APISampler(api, template)


def _enable_lora(kwargs: Dict[str, Any], backend: str, adapters: List[str]) -> None:
    """Turn on the engine's LoRA machinery, sized for ``adapters``.

    vLLM allocates max_loras slots and rejects ranks above max_lora_rank at request time, so both
    must be right before the first request; the rank is read from each adapter_config.json.
    """
    if backend == "transformers":
        return  # peft loads adapters into the live module; nothing to reserve.
    if backend == "vllm":
        kwargs.setdefault("enable_lora", True)
        kwargs.setdefault("max_loras", len(adapters))
        kwargs.setdefault("max_lora_rank", _max_adapter_rank(adapters))
    elif backend == "sglang":
        kwargs.setdefault("enable_lora", True)
        kwargs.setdefault("max_loras_per_batch", len(adapters))
        # sglang registers adapters lazily per request (twinkle load_lora_adapter), so lora_paths is
        # empty at engine build. Its check_lora_server_args then REQUIRES both max_lora_rank and
        # lora_target_modules up front (srt/arg_groups/lora_hook.py). Derive them from the adapters,
        # mirroring the vllm branch; explicit user engine_args still win via setdefault. The target
        # suffixes are the TRAINED ones (read from the weights), not the config's input regex/shorthand,
        # so the engine reserves exactly the modules the adapter carries. twinkle's SGLangSampler
        # normalizes these peft suffixes into sglang's fused module vocabulary before building.
        kwargs.setdefault("max_lora_rank", _max_adapter_rank(adapters))
        kwargs.setdefault("lora_target_modules", _sglang_lora_target_modules(adapters))


def _sglang_lora_target_modules(adapters: List[str]) -> List[str]:
    """Union of the trained module suffixes across ``adapters`` for sglang's ``lora_target_modules``.

    Reads the trained suffixes from each adapter's weights (:func:`_trained_lora_target_modules`), so a
    config that stores a regex or ``all-linear`` still yields the concrete modules to reserve. When no
    adapter exposes readable weights (e.g. a bare hub id resolved later), fall back to sglang's ``all``
    sentinel, which it resolves against the loaded base model -- never an empty list, which would trip
    the startup assertion this helper exists to satisfy.
    """
    from .adapter import _trained_lora_target_modules

    modules: set = set()
    for adapter in adapters:
        weights_path = os.path.join(adapter, "adapter_model.safetensors")
        if not os.path.isfile(weights_path):
            logger.warning(f"No adapter_model.safetensors under {adapter}; "
                           "falling back to lora_target_modules=['all'] for sglang.")
            continue
        modules.update(_trained_lora_target_modules(adapter))
    return sorted(modules) if modules else ["all"]


def _max_adapter_rank(adapters: List[str], default: int = 16) -> int:
    """Largest ``r`` across the adapters, from their configs; ``default`` when none can be read."""
    ranks = []
    for adapter in adapters:
        config_path = os.path.join(adapter, "adapter_config.json")
        if not os.path.isfile(config_path):
            # Hub ids are only resolved later by the sampler, so the rank is not knowable here.
            logger.warning(f"No adapter_config.json under {adapter}; falling back to max_lora_rank={default}.")
            continue
        with open(config_path, encoding="utf-8") as f:
            ranks.append(int(json.load(f).get("r", default)))
    return max(ranks) if ranks else default


def apply_generation_baseline(generation_config: Optional[GenerationConfig], model_id: Optional[str]) -> None:
    """Fill unset sampling knobs from the model's own ``generation_config.json``; explicit knobs win.

    legacy loaded the model-side file as the sampling baseline, so a model's declared defaults (a low
    temperature, gemma's top_k/top_p) survive when the caller sets nothing; without this the samplers'
    own defaults (temperature=1.0) silently replace them. ``GenerationConfig.generation_config`` -- a
    path, directory, or HF GenerationConfig instance -- overrides the model id as the source.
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
    for name in ("max_new_tokens", "temperature", "top_k", "top_p", "repetition_penalty"):
        value = getattr(source, name, None)
        if value is None or getattr(generation_config, name, None) is not None:
            continue
        if name == "top_k" and value == 0:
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
            params["max_tokens"] = generation_config.max_new_tokens
        for name in ("temperature", "top_k", "top_p", "repetition_penalty"):
            value = getattr(generation_config, name)
            if value is not None:
                if name == "top_k" and value == 0:
                    # HF spells "disabled" as 0; the sampler side spells it -1. The model-default
                    # backfill already maps this, but a user's explicit --top_k 0 (or an API-built
                    # GenerationConfig) went straight to SamplingParams and was rejected -- the
                    # CLI/API surface and the baseline path disagreed on one spelling.
                    value = -1
                params[name] = value
        if generation_config.stop_words:
            params["stop"] = list(generation_config.stop_words)
        if generation_config.logprobs:
            params["logprobs"] = generation_config.top_logprobs or 0
    params.update(overrides)
    return params


def _reject_unsupported(generation_config: GenerationConfig) -> None:
    """Fail loudly on GenerationConfig knobs twinkle's SamplingParams has no field for."""
    # top_logprobs only rides the logprobs flag (``params['logprobs'] = top_logprobs or 0`` is built
    # under it); alone it is silently ignored, so refuse the dead combination here.
    if generation_config.top_logprobs is not None and not generation_config.logprobs:
        raise ValueError(
            f"top_logprobs={generation_config.top_logprobs} needs --logprobs true: the top-k logprobs "
            "only ride the logprobs flag, so without it the setting is silently ignored."
        )
    if generation_config.num_beams and generation_config.num_beams > 1:
        raise ValueError(
            f"num_beams={generation_config.num_beams} is not supported: twinkle SamplingParams "
            "has no beam-search field. Use num_samples for parallel sampling instead."
        )
    if generation_config.structured_outputs_regex:
        raise ValueError(
            "structured_outputs_regex is not supported: twinkle SamplingParams has no "
            "guided-decoding field. Pass the engine its own guided-decoding args via "
            "engine_args if the backend supports them."
        )


def sampled_texts(responses: List[Any]) -> List[List[str]]:
    """SampleResponse list -> the decoded text of each sequence, grouped per input."""
    return [[seq.decoded for seq in response.sequences] for response in responses]


def pooling_task_for(task_type: Optional[str]) -> str:
    """dev ``task_type`` -> the twinkle/vLLM pooling head name, or ``None`` for a generation task."""
    return _POOLING_TASK_MAP.get(task_type or "causal_lm")


def is_pooling_task(task_type: Optional[str]) -> bool:
    """Whether ``task_type`` is a pooling forward rather than generation."""
    return (task_type or "causal_lm") in _POOLING_TASK_MAP


def to_pooling_params(task_type: Optional[str] = None, **overrides) -> Any:
    """dev ``task_type`` (+ overrides) -> twinkle ``PoolingParams``.

    task_type selects the head (default embed); reranker also sets is_cross_encoder (vLLM infers it
    from the model, sglang routes on it). ``overrides`` carry the post-processing knobs.
    """
    from twinkle.data_format import PoolingParams

    task_type = task_type or "causal_lm"
    params: Dict[str, Any] = {"task": pooling_task_for(task_type) or "embed"}
    if task_type == "reranker":
        params["is_cross_encoder"] = True
    params.update(overrides)
    return PoolingParams(**params)


def pooled_data(responses: List[Any]) -> List[List[float]]:
    """PoolingResponse list -> the pooled floats of each, one entry per input."""
    return [list(response.data) for response in responses]
