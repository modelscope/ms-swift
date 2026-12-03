# Copyright (c) ModelScope Contributors. All rights reserved.
from dataclasses import dataclass
from typing import Literal, Optional

from .base import Config


@dataclass
class DeployConfig(Config):
    """How the server starts, listens, authenticates, and identifies itself (generation is
    GenerationConfig's job, engine choice InferConfig's)."""

    # === Model startup ===
    merge_lora: bool = False  # merge a single adapter into the base weights before serving

    # === Address ===
    host: str = '0.0.0.0'
    port: int = 8000
    # Bearer token per request; None serves unauthenticated (only safe off-network).
    api_key: Optional[str] = None

    # === TLS ===
    # Both are needed for https; one alone leaves the server on plain http.
    ssl_keyfile: Optional[str] = None
    ssl_certfile: Optional[str] = None

    # === Identity in the OpenAI API ===
    # The name clients pass as ``model``; None falls back to the loaded model's own name.
    served_model_name: Optional[str] = None
    owned_by: str = 'swift'

    # === Response detail ===
    max_logprobs: int = 20  # ceiling on a request's top_logprobs
    max_concurrency: int = 64

    # === Ray Serve runtime ===
    # None/'local' starts an in-process local Ray head; 'auto' attaches to a reachable cluster.
    ray_address: Optional[str] = None
    ray_namespace: str = 'swift'
    # '/v1' reproduces the legacy OpenAI paths (/v1/chat/completions, /v1/completions, ...).
    # A gateway consumed through twinkle_client (--mode remote) needs
    # '/api/v1' instead: the client appends '/api/v1' to the base URL, so any other prefix
    # answers with 404 (train-side validate refuses such a server_base_url path).
    route_prefix: str = '/v1'
    # None derives from backend + enable_data_plane; only the *_async kinds can hand a rollout a
    # DataRef, so an explicit non-async sampler_type with enable_data_plane is rejected.
    sampler_type: Optional[Literal['mock', 'vllm', 'vllm_async', 'sglang', 'sglang_async', 'torch']] = None
    # Token-in-token-out over the data plane: adds a data_plane app the rollout can stream into.
    enable_data_plane: bool = False

    # === Scaling (forwarded to each application's deployment) ===
    num_replicas: Optional[int] = None  # None keeps Ray Serve's single-replica default
    autoscaling: bool = False

    # === Lifetime ===
    # Detached: the driver returns once the apps are up; the deployment lives on the Ray cluster
    # (Serve's controller is a detached actor) and survives this process. Attached (default):
    # the command blocks and serve.shutdown() runs on SIGINT/SIGTERM.
    detach: bool = False
    # Remove the deployment for this model name (see stop_deployment); with --detach/--stop the
    # command manages lifetime instead of serving.
    stop: bool = False
