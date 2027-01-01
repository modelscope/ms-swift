# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import hashlib
import os
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional, Tuple

from swift.dev.utils.logger import get_logger

if TYPE_CHECKING:
    from swift.dev.config import (DeployConfig, DistributedConfig, GenerationConfig, ModelConfig, QuantizeConfig,
                                  TemplateConfig)

logger = get_logger()

#: Grace period (seconds) between SIGTERM and a forced SIGKILL; must cover the launcher's full
#: graceful teardown (see the ``run_deploy_process`` finally block).
_DEPLOY_TEARDOWN_GRACE_S = 120.0


def run_deploy(
    model_config: ModelConfig,
    template_config: TemplateConfig,
    generation_config: Optional[GenerationConfig] = None,
    *,
    backend: Literal['vllm', 'sglang', 'transformers'] = 'vllm',
    engine_args: Optional[Dict[str, Any]] = None,
    adapter_mapping: Optional[Dict[str, str]] = None,
    quantize_config: Optional[QuantizeConfig] = None,
    distributed_config: Optional[DistributedConfig] = None,
    deploy_config: Optional[DeployConfig] = None,
) -> None:
    """Serve the model until interrupted, by launching twinkle-server on Ray Serve.

    The swift worker-startup hook is published before Ray comes up so every worker can resolve
    the ``SwiftTemplate`` spec. ``generation_config`` defaults are NOT applied server-side (a
    warning names any that were set). With ``deploy_config.detach`` the driver returns once the
    applications are RUNNING; different model names coexist behind one shared gateway.
    """
    from swift.dev.builder.server_plugin import WORKER_SETUP_HOOK
    from swift.dev.utils.plugin import publish_worker_setup_hook

    publish_worker_setup_hook(WORKER_SETUP_HOOK)

    from twinkle_server import launch_server
    from twinkle_server.launcher import ensure_ray_cluster

    from swift.dev.config import DeployConfig as _DeployConfig

    deploy_config = deploy_config or _DeployConfig()
    # distributed_config=None reaches build_server_config, which defaults the placement to one replica.
    _validate(deploy_config, quantize_config, backend)
    _warn_unapplied_generation_defaults(generation_config)
    import ipaddress

    try:
        loopback = ipaddress.ip_address(deploy_config.host).is_loopback
    except ValueError:
        loopback = deploy_config.host == 'localhost'
    if deploy_config.api_key is None:
        if not loopback:
            # api_key is the allowlist: whoever holds it may call the deployment. Without one, a
            # non-loopback listener would serve every route to anyone who can reach the port.
            raise ValueError(
                f'run_deploy refuses to listen on {deploy_config.host!r} without api_key: set DeployConfig.api_key '
                '(the callers that hold it are the allowlist) or keep the default host 127.0.0.1.')
        logger.warning('run_deploy is starting WITHOUT api_key: anyone on this machine can use the model.')

    # Requests carry local media paths, so serving confines them to the working directory and the
    # object-store cache. Set SWIFT_MEDIA_ALLOWED_DIRS to widen this; on a cluster the deployment
    # attaches to (ray_address) the variable has to be set for the workers, not only for this process.
    from twinkle.utils.storage import remote_cache_root

    os.environ.setdefault('SWIFT_MEDIA_ALLOWED_DIRS', f'{os.getcwd()},{remote_cache_root()}')

    public_name = _public_name(deploy_config, model_config)
    # ray_address alone decides attach-vs-start: None/'local' starts a local head, 'auto' attaches;
    # mode does not imply 'auto'.
    ensure_ray_cluster(
        namespace=deploy_config.ray_namespace, address=deploy_config.ray_address, persistent=deploy_config.detach)

    routes = _serve_routes()
    route_prefix = deploy_config.route_prefix.rstrip('/')
    sampler_prefix = f'{route_prefix}/sampler/'
    sampler_models = [route[len(sampler_prefix):] for route in routes.values() if route.startswith(sampler_prefix)]
    if public_name in sampler_models:
        raise ValueError(f'Model {public_name!r} is already deployed. Stop it first or choose another served name.')
    sampler_app = _sampler_app_name(public_name)
    if sampler_app in routes:
        raise ValueError(f'Ray Serve application name {sampler_app!r} is already in use.')
    if 'server' in routes and routes['server'] != route_prefix:
        raise ValueError('The running gateway uses a different route_prefix.')

    config = build_server_config(
        model_config,
        template_config,
        generation_config,
        backend=backend,
        engine_args=engine_args,
        adapter_mapping=adapter_mapping,
        quantize_config=quantize_config,
        distributed_config=distributed_config,
        deploy_config=deploy_config,
        gateway_supported_models=[public_name, *sampler_models],
        skip_apps=routes.keys() & {'data-plane'},
    )
    launch_server(
        config=config,
        ray_namespace=deploy_config.ray_namespace,
        blocking=not deploy_config.detach,
        ray_address=deploy_config.ray_address,
        persistent_cluster=deploy_config.detach,
    )
    if deploy_config.detach:
        scheme = _url_scheme(deploy_config)
        logger.info(f'detached deployment ready: {scheme}://{deploy_config.host}:{deploy_config.port}'
                    f'{deploy_config.route_prefix} (model={public_name!r}); it stays up on the '
                    'Ray cluster until stopped with --stop true.')


def build_server_config(
    model_config: ModelConfig,
    template_config: TemplateConfig,
    generation_config: Optional[GenerationConfig] = None,
    *,
    backend: str = 'vllm',
    engine_args: Optional[Dict[str, Any]] = None,
    adapter_mapping: Optional[Dict[str, str]] = None,
    quantize_config: Optional[QuantizeConfig] = None,
    distributed_config: Optional[DistributedConfig] = None,
    deploy_config: Optional[DeployConfig] = None,
    gateway_supported_models: Optional[List[str]] = None,
    skip_apps: Optional[set] = None,
) -> Any:
    """dev Configs -> a twinkle-server ``ServerConfig`` (gateway + sampler [+ data plane]).

    Gateway mounts at ``route_prefix``, sampler at ``{route_prefix}/sampler/{public_name}`` --
    the proxy rebuilds that path from the request's model, so the two must agree. A caller
    launching this config itself must publish ``WORKER_SETUP_HOOK`` (or set
    ``TWINKLE_WORKER_SETUP_HOOK``) before the workers start. ``gateway_supported_models``
    overrides the gateway registry; ``skip_apps`` leaves already-running shared apps untouched.
    """
    from twinkle_server.config import (ApplicationSpec, DataPlaneArgs, HttpOptions, PersistenceConfig, SamplerArgs,
                                       ServerArgs, ServerConfig)

    from swift.dev.builder import resolve_twinkle_template
    from swift.dev.builder.sampler import _derive_sampler_type, _enable_lora
    from swift.dev.config import DeployConfig as _DeployConfig
    from swift.dev.config import DistributedConfig as _DistributedConfig

    deploy_config = deploy_config or _DeployConfig()
    # No placement given: one replica. The card count lives in parallel_spec, and a bare default here
    # would fall back to every visible device; the CLI path hands a processed config in.
    distributed_config = distributed_config or _DistributedConfig(parallel_spec='dp1')
    adapter_mapping = dict(adapter_mapping or {})

    if deploy_config.merge_lora and adapter_mapping:
        model_config, adapter_mapping = _merge_single_adapter(model_config, template_config, adapter_mapping)
    if model_config.model is None:
        raise ValueError('ModelConfig.model is required to deploy (it is the model id/path the sampler loads).')

    public_name = _public_name(deploy_config, model_config)
    sampler_type = deploy_config.sampler_type or _derive_sampler_type(backend, deploy_config.enable_data_plane)

    sampler_engine_args = _sampler_engine_args(
        backend, engine_args, adapter_mapping, deploy_config, _enable_lora, model_config=model_config)
    device_group, device_mesh, nproc = _device_spec(distributed_config, sampler_engine_args)
    template_spec = resolve_twinkle_template(template_config, model_config)

    route_prefix = deploy_config.route_prefix
    # 127.0.0.1 is deliberate: the sampler actor dials its own node's co-located Ray Serve proxy, so
    # loopback reaches the data plane without exposing it; the scheme follows TLS (no plaintext dial).
    scheme = _url_scheme(deploy_config)
    data_plane_url = (f'{scheme}://127.0.0.1:{deploy_config.port}{route_prefix}/data-plane'
                      if deploy_config.enable_data_plane else None)

    supported_models: List[Any] = list(gateway_supported_models or [public_name])
    if conflicting_names := adapter_mapping.keys() & supported_models:
        raise ValueError(f"Adapter names conflict with base models: {', '.join(sorted(conflicting_names))}")
    # Adapter names join the registry as dict entries carrying base_model; the gateway routes an
    # adapter's name to this deployment's sampler through it.
    supported_models += [{'model_name': name, 'base_model': public_name} for name in adapter_mapping]
    skip = set(skip_apps or ())
    applications: List[Any] = []
    if 'server' not in skip:
        applications.append(_gateway_app_spec(deploy_config, supported_models))
    # Three Ray Serve applications: 'server' (the OpenAI gateway + proxy), optional 'data-plane'
    # (server-side rollout groups via DataRef), and 'sampler-<name>' (the engine replica).
    if deploy_config.enable_data_plane and 'data-plane' not in skip:
        applications.append(
            ApplicationSpec(
                name='data-plane',
                route_prefix=f'{route_prefix}/data-plane',
                import_path='data_plane',
                args=DataPlaneArgs(config={'backend': {
                    'SimpleStorage': {
                        'num_data_storage_units': 2
                    }
                }}),
                deployments=[_deployment('DataPlaneManagement', deploy_config)],
            ))
    applications.append(
        ApplicationSpec(
            name=_sampler_app_name(public_name),
            route_prefix=f'{route_prefix}/sampler/{public_name}',
            import_path='sampler',
            args=SamplerArgs(
                model_id=str(model_config.model),
                nproc_per_node=nproc,
                device_group=device_group,
                device_mesh=device_mesh,
                sampler_type=sampler_type,
                engine_args=sampler_engine_args or None,
                # The sampler router shares the gateway's proxy port: give it the SAME credential,
                # or a caller could bypass --api_key by posting to the sampler route directly.
                api_key=deploy_config.api_key,
                data_plane_url=data_plane_url,
                template=template_spec,
                adapters=adapter_mapping or None,
                **_sampler_pool(deploy_config),
            ),
            deployments=[_deployment('SamplerManagement', deploy_config)],
        ))

    return ServerConfig(
        ray_namespace=deploy_config.ray_namespace,
        http_options=HttpOptions(
            host=deploy_config.host,
            port=deploy_config.port,
            ssl_keyfile=deploy_config.ssl_keyfile,
            ssl_certfile=deploy_config.ssl_certfile,
        ),
        persistence=PersistenceConfig(),
        applications=applications,
    )


def _public_name(deploy_config: DeployConfig, model_config: ModelConfig) -> str:
    """The name clients pass as ``model``: an explicit served_model_name, else the loaded
    checkpoint's basename (serving one's own merged/finetuned artifacts under their dir name)."""
    return deploy_config.served_model_name or os.path.basename(str(model_config.model).rstrip('/'))


def _sampler_app_name(public_name: str) -> str:
    """Keep slash and underscore variants distinct in Ray Serve's app names."""
    if '/' not in public_name:
        return f'sampler-{public_name}'
    digest = hashlib.sha256(public_name.encode()).hexdigest()[:12]
    return f"sampler-{public_name.replace('/', '_')}-{digest}"


def _serve_routes() -> Dict[str, str]:
    from ray.serve.context import _get_global_client

    client = _get_global_client(raise_if_no_controller_running=False)
    if client is None:
        return {}
    return {
        name: (app.get('route_prefix') or '').rstrip('/')
        for name, app in client.get_serve_details()['applications'].items()
    }


def _gateway_app_spec(deploy_config: DeployConfig, supported_models: List[Any]) -> Any:
    """The shared gateway application specification for launch and stop."""
    from twinkle_server.config import ApplicationSpec, ServerArgs

    route_prefix = deploy_config.route_prefix
    return ApplicationSpec(
        name='server',
        route_prefix=route_prefix,
        import_path='server',
        args=ServerArgs(
            supported_models=supported_models,
            route_prefix=route_prefix,
            api_key=deploy_config.api_key,
            owned_by=deploy_config.owned_by,
        ),
        deployments=[_deployment('GatewayServer', deploy_config)],
    )


def stop_deployment(deploy_config: DeployConfig, model_config: Optional[ModelConfig] = None) -> None:
    """Pass model identity and gateway configuration to the server's deployment owner."""
    from twinkle_server import ServerLauncher

    public_name = deploy_config.served_model_name
    if public_name is None and model_config is not None and getattr(model_config, 'model', None):
        public_name = os.path.basename(str(model_config.model).rstrip('/'))
    if not public_name:
        raise ValueError(
            '--stop needs the model name: pass --served_model_name (or --model whose basename serves as the name).')

    config = _server_config_with(_gateway_app_spec(deploy_config, []), deploy_config)
    ServerLauncher(
        config=config, ray_namespace=deploy_config.ray_namespace, ray_address=deploy_config.ray_address
        or 'auto').stop_model(public_name)


def _server_config_with(gateway_spec: Any, deploy_config: DeployConfig) -> Any:
    """Build the gateway configuration Twinkle needs to locate the deployment."""
    from twinkle_server.config import HttpOptions, PersistenceConfig, ServerConfig

    return ServerConfig(
        ray_namespace=deploy_config.ray_namespace,
        http_options=HttpOptions(
            host=deploy_config.host,
            port=deploy_config.port,
            ssl_keyfile=deploy_config.ssl_keyfile,
            ssl_certfile=deploy_config.ssl_certfile,
        ),
        persistence=PersistenceConfig(),
        applications=[gateway_spec],
    )


def _url_scheme(deploy_config: DeployConfig) -> str:
    """``https`` when TLS is configured, else ``http`` -- the one place the scheme is decided.

    Every URL built for the running server must agree with how Ray Serve's proxy was started.
    """
    return 'https' if deploy_config.ssl_certfile else 'http'


def _validate(deploy_config: DeployConfig, quantize_config: Optional[QuantizeConfig], backend: str) -> None:
    """Fail loudly on knob combinations the twinkle-server path cannot honour, before anything starts."""
    if bool(deploy_config.ssl_keyfile) != bool(deploy_config.ssl_certfile):
        raise ValueError('HTTPS needs both ssl_keyfile and ssl_certfile; one alone would start a plain HTTP '
                         'server while the operator believed it was encrypted.')
    # A pinned sampler_type bypasses _derive_sampler_type: the data plane rides the non-blocking
    # submit on the async engine backends -- guard here or every token-in-token-out call 503s.
    if deploy_config.enable_data_plane and deploy_config.sampler_type not in (None, 'vllm_async', 'sglang_async'):
        raise ValueError(f'sampler_type={deploy_config.sampler_type!r} cannot serve the data plane: '
                         "sample_to_data_plane needs the sampler's non-blocking submit, which "
                         'only "vllm_async" and "sglang_async" provide. Use one of those, or leave '
                         'sampler_type=None to derive it from the backend, or drop enable_data_plane.')
    quant_method = getattr(quantize_config, 'quant_method', None)
    if quant_method is not None:
        raise ValueError(f'quant_method={quant_method!r} is a transformers load-time setting and cannot be '
                         'applied by the Ray Serve sampler. Deploy a pre-quantized checkpoint, or pass the '
                         "engine's own quantization arg via engine_args (e.g. vllm_quantization).")


def _warn_unapplied_generation_defaults(generation_config: Optional[GenerationConfig]) -> None:
    """Name any server-side generation defaults that the twinkle-server path does not inject.

    The gateway translates each request's own sampling knobs, so GenerationConfig defaults set
    here would be silently ignored.
    """
    if generation_config is None:
        return
    watched = ('temperature', 'top_p', 'top_k', 'max_new_tokens', 'repetition_penalty')
    set_fields = [name for name in watched if getattr(generation_config, name, None) is not None]
    if generation_config.stop_words:
        set_fields.append('stop_words')
    if set_fields:
        logger.warning(f'swift deploy serves through twinkle-server, which applies sampling per request: the '
                       f'GenerationConfig default(s) {set_fields} are NOT injected server-side. Send them in '
                       'each request body (temperature/top_p/max_tokens/...) instead.')
    # Knobs the per-request translation has no field for at all (the infer entry point rejects these
    # by name); naming them here keeps a deploy run from silently dropping them.
    unsupported = []
    if generation_config.logprobs or generation_config.top_logprobs is not None:
        unsupported.append('logprobs/top_logprobs')
    if generation_config.num_beams and generation_config.num_beams > 1:
        unsupported.append(f'num_beams={generation_config.num_beams}')
    if generation_config.structured_outputs_regex:
        unsupported.append('structured_outputs_regex')
    if unsupported:
        logger.warning(f'swift deploy serves through twinkle-server, which has no server-side counterpart '
                       f'for {unsupported}: the settings are dropped. Drop them from the deploy config, or '
                       'run swift infer if you need them.')


def _sampler_engine_args(
    backend: str,
    engine_args: Optional[Dict[str, Any]],
    adapter_mapping: Dict[str, str],
    deploy_config: DeployConfig,
    enable_lora,
    *,
    model_config: Optional[ModelConfig] = None,
) -> Dict[str, Any]:
    """Engine args for the server sampler: the caller's, plus max_logprobs, LoRA sizing, the
    family loader's ``trust_remote_code``, and (transformers backend) the family ``model_loader``
    import spec so the served engine builds the model class the pinned template encodes for."""
    resolved = dict(engine_args or {})
    # max_logprobs is a vLLM engine-startup flag (sglang has no equivalent -- its logprobs are
    # per-request), so vllm-only; LoRA sizing uses the same helper the in-process sampler uses.
    if backend == 'vllm' and deploy_config.max_logprobs:
        resolved.setdefault('max_logprobs', deploy_config.max_logprobs)
    if adapter_mapping:
        enable_lora(resolved, backend, list(adapter_mapping.values()))
    if model_config is not None:
        from swift.dev.builder.model import _resolve_model_loader, effective_trust_remote_code

        # Same rule as the sampler builders: explicit trust_remote_code, else a declaring family
        # loader's; with neither the key is left out and the engine keeps its own default.
        trust = effective_trust_remote_code(model_config)
        if trust is not None:
            resolved.setdefault('trust_remote_code', trust)
        loader = _resolve_model_loader(model_config)
        if loader is not None:
            if backend in ('pt', 'transformers') and 'model_cls' not in resolved:
                # The served TransformersEngine must replay the family loader's construction, or
                # it falls back to AutoModelForCausalLM while the pinned SwiftTemplate is the family's.
                cls = type(loader)
                resolved.setdefault('model_loader', f'{cls.__module__}:{cls.__name__}')
        if backend == 'vllm':
            # A multimodal-family seq_cls checkpoint must load vLLM's multimodal architecture, not the
            # text backbone its suffix normalization would pick (weight names model.language_model.*).
            from swift.dev.builder.sampler import _route_multimodal_seq_cls, _route_vllm_arch_alias
            _route_multimodal_seq_cls(model_config, model_config.task_type or 'causal_lm', resolved)
            # Deploy builds its sampler here, not through build_sampler, so the family's isomorphic
            # architecture declaration needs applying here too; without it vLLM silently serves a
            # checkpoint it does not register through its generic Transformers wrapper.
            _route_vllm_arch_alias(model_config, loader, resolved)
    return resolved


def _device_spec(distributed_config: DistributedConfig, engine_args: Optional[Dict[str, Any]] = None) -> tuple:
    """``(device_group, device_mesh, card_count)`` dicts for the sampler deployment.

    ``gpus_per_worker`` is the engine's parallel width (tensor x pipeline); twinkle refuses a
    sampler group whose width disagrees with the engine's ``tensor_parallel_size``, and
    ``ranks`` must tile by it: one worker per ``width`` ranks. The group's card count is the
    run's: ``parallel_spec``, else every device the driver sees. The width is the spec's tp x pp
    when the layout names them, else the engine args'.
    """
    from twinkle import DeviceMesh, Platform

    nproc = distributed_config.world_size or 1
    engine_args = engine_args or {}
    axes = DeviceMesh.parse_spec(distributed_config.parallel_spec) if distributed_config.parallel_spec else {}
    tp = int(axes.get('tp_size') or engine_args.get('tensor_parallel_size') or 1)
    # SGLang spells its pipeline width pp_size.
    pp = int(axes.get('pp_size') or engine_args.get('pipeline_parallel_size') or engine_args.get('pp_size') or 1)
    width = tp * pp
    if width > 1 and nproc % width:
        raise ValueError(f'deploy with tensor_parallel_size={tp} and pipeline_parallel_size={pp} needs a '
                         f'card count that is a multiple of {width} (got {nproc}): each engine worker spans '
                         f'{width} GPUs. Adjust --parallel_spec, or set the parallel sizes so they divide it.')
    # The mesh must span every rank the group declares: twinkle's SamplerArgs validator requires
    # DeviceMesh.from_sizes(**device_mesh).world_size == ranks. A pure tp/pp layout has
    # data_world_size == 1 (build_parallel_mesh(none_if_single_rank=True) even returns None there),
    # so a DP-only mesh drops the engine's tp/pp axes and the validator refuses the deployment.
    # Spell the axes out: dp replicas x tp x pp == nproc by the divisibility check above.
    dp_size = nproc // width
    device_group = {
        'name': 'sampler',
        'ranks': nproc,
        'device_type': Platform.get_platform().__name__,
        'gpus_per_worker': width,
    }
    device_mesh = {'dp_size': dp_size}
    if tp > 1:
        device_mesh['tp_size'] = tp
    if pp > 1:
        device_mesh['pp_size'] = pp
    return device_group, device_mesh, nproc


def _deployment(name: str, deploy_config: DeployConfig) -> Dict[str, Any]:
    """One Ray Serve deployment options block, from the scaling/concurrency knobs.

    The launcher strips ``name`` and applies the rest via ``.options(...)``, so ``num_replicas`` /
    ``max_ongoing_requests`` / ``autoscaling_config`` are Ray Serve's own deployment options.
    """
    options: Dict[str, Any] = {'name': name}
    if deploy_config.autoscaling:
        options['autoscaling_config'] = {
            'min_replicas': 1,
            'max_replicas': max(1, deploy_config.num_replicas or 1),
            'target_ongoing_requests': deploy_config.max_concurrency,
        }
    else:
        if deploy_config.num_replicas is not None:
            options['num_replicas'] = deploy_config.num_replicas
        options['max_ongoing_requests'] = deploy_config.max_concurrency
    return options


def _sampler_pool(deploy_config: DeployConfig) -> Dict[str, Any]:
    """Sampler-pool replica knobs for twinkle's ``SamplerController``.

    twinkle forces ``num_replicas=1`` on per-instance deployments, so the pool is sized by
    ``SamplerArgs.min_replicas``/``max_replicas``; the public ``--num_replicas``/``--autoscaling``
    knobs must be mapped there or they are silently dropped.
    """
    if deploy_config.num_replicas is None:
        return {}
    if deploy_config.num_replicas < 1:
        raise ValueError('deploy num_replicas must be >= 1')
    if deploy_config.autoscaling:
        return {
            'min_replicas': 1,
            'max_replicas': deploy_config.num_replicas,
            'target_ongoing_requests': deploy_config.max_concurrency,
        }
    return {
        'min_replicas': deploy_config.num_replicas,
        'max_replicas': deploy_config.num_replicas,
    }


def _merge_single_adapter(model_config: ModelConfig, template_config: TemplateConfig, adapter_mapping: Dict[str, str]):
    """Merge the one adapter into the base weights; returns the new config and an empty mapping."""
    from swift.dev.config import TunerConfig
    from swift.dev.recipe.export import run_merge_lora

    if len(adapter_mapping) > 1:
        raise ValueError(f'merge_lora=True cannot serve {len(adapter_mapping)} adapters: merging bakes one '
                         'adapter into the weights, after which per-request routing is impossible. Drop '
                         'merge_lora to route between them, or start one deployment per adapter.')
    adapter = next(iter(adapter_mapping.values()))
    merged = run_merge_lora(
        model_config, TunerConfig(adapters=[adapter]), template_config=template_config, device_map='cpu')
    logger.info(f'run_deploy: merged {adapter} into {merged}')
    return replace(model_config, model=merged), {}


def run_deploy_process(*args, port: int = 8000, timeout: float = 300.0, **kwargs):
    """Context manager that serves in a subprocess and yields the base URL once it answers.

    Spawn, not fork: forking a parent that already holds a CUDA context breaks the child later.
    """
    import multiprocessing
    from contextlib import contextmanager

    from swift.dev.config import DeployConfig

    deploy_config = kwargs.get('deploy_config') or DeployConfig()
    deploy_config = replace(deploy_config, port=port)
    kwargs['deploy_config'] = deploy_config
    scheme = _url_scheme(deploy_config)

    @contextmanager
    def _manager():
        process = multiprocessing.get_context('spawn').Process(target=run_deploy, args=args, kwargs=kwargs, daemon=True)
        process.start()
        try:
            # /models answers before the engine finishes loading; wait for one real 1-token
            # generation so the yielded endpoint can actually serve (its route is not reconstructible).
            model_config = args[0] if args else kwargs.get('model_config')
            ready_probe = None
            if model_config is not None:
                public_name = _public_name(deploy_config, model_config)
                ready_probe = (
                    f'{scheme}://127.0.0.1:{port}{deploy_config.route_prefix}/completions',
                    {
                        'model': public_name,
                        'prompt': 'hello',
                        'max_tokens': 1
                    },
                )
            _wait_until_accessible(
                port,
                timeout,
                process,
                deploy_config.route_prefix,
                scheme,
                api_key=deploy_config.api_key,
                ready_probe=ready_probe,
            )
            yield f'{scheme}://127.0.0.1:{port}{deploy_config.route_prefix}'
        finally:
            process.terminate()
            # The launcher's graceful teardown takes well over ten seconds; a short grace SIGKILLs
            # the child mid-teardown, orphaning the Serve controller/proxy and its bound listener.
            process.join(timeout=_DEPLOY_TEARDOWN_GRACE_S)
            if process.is_alive():
                logger.warning(f'deploy subprocess did not exit within {_DEPLOY_TEARDOWN_GRACE_S}s of SIGTERM; '
                               'forcing SIGKILL (Serve listener / detached controllers may leak).')
                process.kill()

    return _manager()


def _wait_until_accessible(
    port: int,
    timeout: float,
    process,
    route_prefix: str,
    scheme: str = 'http',
    api_key: Optional[str] = None,
    ready_probe: Optional[Tuple[str, Dict[str, Any]]] = None,
) -> None:
    """Poll ``{route_prefix}/models`` until it answers 200, failing fast if the child dies first.

    ``api_key`` must ride along as a Bearer header (an unauthenticated probe gets 401 forever).
    ``ready_probe`` is a ``(url, body)`` minimal generation request: /models answers long before
    the engine finishes loading, so a second phase waits for one real generation to return 200.
    """
    import json
    import ssl
    import time
    import urllib.error
    import urllib.request

    auth = {'Authorization': f'Bearer {api_key}'} if api_key else {}
    context = ssl._create_unverified_context() if scheme == 'https' else None
    deadline = time.time() + timeout

    def _poll(url: str, body: Optional[Dict[str, Any]]) -> None:
        data = json.dumps(body).encode() if body is not None else None
        headers = dict(auth)
        if data is not None:
            headers['Content-Type'] = 'application/json'
        while time.time() < deadline:
            if not process.is_alive():
                raise RuntimeError(f'deploy subprocess exited with code {process.exitcode} before the endpoint '
                                   "opened; its traceback is on this process's stderr.")
            try:
                request = urllib.request.Request(url, data=data, headers=headers)
                with urllib.request.urlopen(request, timeout=10.0, context=context) as response:
                    if response.status == 200:
                        return
            except (urllib.error.URLError, OSError, ValueError):
                pass
            time.sleep(1.0)
        raise TimeoutError(f'deploy did not become ready at {url} within {timeout}s.')

    _poll(f'{scheme}://127.0.0.1:{port}{route_prefix}/models', None)
    if ready_probe is not None:
        _poll(ready_probe[0], ready_probe[1])
