# Copyright (c) ModelScope Contributors. All rights reserved.

import ray  # noqa: E402
from twinkle_server import launch_server  # noqa: E402

from swift.dev.config import DeployConfig, DistributedConfig, ModelConfig, TemplateConfig  # noqa: E402
from swift.dev.recipe.infer.run_deploy import build_server_config  # noqa: E402


def build_configs():
    """Assemble the deployment Configs (the same knobs as ../vllm/deploy.sh).

    ``served_model_name`` is the model name clients pass; ``route_prefix`` must stay ``/api/v1`` for the
    token-in-token-out client to resolve; ``api_key=None`` serves unauthenticated.
    """
    model_config = ModelConfig(attn_impl='flash_attention_2', model='Qwen/Qwen3.5-4B', torch_dtype='bfloat16')
    # An empty TemplateConfig lets the template be resolved from the model; set ``template=`` to pin one.
    template_config = TemplateConfig()
    deploy_config = DeployConfig(
        host='0.0.0.0',
        port=8000,
        route_prefix='/api/v1',
        served_model_name='policy',
        api_key='EMPTY',
    )
    return model_config, template_config, deploy_config


def main() -> None:
    """Deploy in three steps: bring up Ray, build the twinkle-server ServerConfig, launch it.

    Use ``swift.dev.recipe.infer.run_deploy`` for the full validate + warn wrapper.
    """
    model_config, template_config, deploy_config = build_configs()
    distributed_config = DistributedConfig()

    # 1. Ray bring-up: start a local head if none is running; set mode='ray' (or
    #    deploy_config.ray_address='auto') to attach to an existing cluster and skip this.
    if not ray.is_initialized():
        ray.init(namespace=deploy_config.ray_namespace, ignore_reinit_error=True)

    # 2. dev Configs -> twinkle-server ServerConfig. engine_args are raw vLLM kwargs; generation knobs
    #    are per-request sampling params -- a server-side default would be silently ignored.
    config = build_server_config(
        model_config,
        template_config,
        backend='vllm',
        engine_args={
            'gpu_memory_utilization': 0.9,
            'max_model_len': 4096,
            'enforce_eager': True,
        },
        distributed_config=distributed_config,
        deploy_config=deploy_config,
    )

    # 3. Launch on Ray Serve. Blocks until interrupted; the launcher installs the signal handlers and calls
    #    serve.shutdown(). backend='vllm' picks the sampler engine ('sglang' / 'transformers' also work).
    launch_server(config=config, ray_namespace=deploy_config.ray_namespace)


if __name__ == '__main__':
    main()
