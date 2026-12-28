# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional

from .base import Config


@dataclass
class RolloutConfig(Config):
    """Rollout/inference engine configuration, scheduling, and weight synchronization."""

    # === vLLM Engine Parameters ===
    # 0.8 rather than vLLM's own 0.9: under standalone placement with sampler tp>1 the sampler
    # actor shares its first card with the engine's TP0 worker and needs its own CUDA context
    # plus NCCL/IPC buffers (~7 GiB measured). vLLM reserves total*utilization without accounting
    # for a co-resident process, so 0.9 left too little to establish the checkpoint communicator.
    vllm_gpu_memory_utilization: float = 0.8
    vllm_tensor_parallel_size: int = 1
    vllm_pipeline_parallel_size: int = 1
    vllm_enable_expert_parallel: bool = False
    vllm_max_num_seqs: Optional[int] = None
    vllm_max_model_len: Optional[int] = None
    vllm_disable_custom_all_reduce: bool = True
    vllm_enforce_eager: bool = False
    vllm_limit_mm_per_prompt: Optional[Dict[str, int]] = None
    vllm_enable_prefix_caching: bool = True
    vllm_quantization: Optional[str] = None
    vllm_reasoning_parser: Optional[str] = None
    vllm_disable_cascade_attn: bool = False
    vllm_mm_processor_cache_gb: Optional[float] = None
    vllm_speculative_config: Optional[Dict[str, Any]] = None
    vllm_engine_kwargs: Dict[str, Any] = field(default_factory=dict)
    vllm_data_parallel_size: int = 1

    # === SGLang Engine Parameters ===
    # Parallel to the vLLM block, not shared: the engines name and scope these knobs differently.
    sglang_tp_size: int = 1
    sglang_pp_size: int = 1
    sglang_dp_size: int = 1
    sglang_ep_size: int = 1
    sglang_enable_ep_moe: bool = False
    sglang_enable_dp_attention: bool = False  # shard attention over the DP ranks too
    sglang_mem_fraction_static: Optional[float] = None  # fraction reserved up front; None = engine
    sglang_context_length: Optional[int] = None  # max seq len; None takes the model's own
    sglang_disable_cuda_graph: bool = False
    sglang_quantization: Optional[str] = None
    sglang_kv_cache_dtype: str = 'auto'
    # True unlike the vLLM side: SGLang's custom all-reduce has been the less reliable of the two.
    sglang_disable_custom_all_reduce: bool = True
    # Speculative decoding; the sizes below are read only once an algorithm is named.
    sglang_speculative_algorithm: Optional[str] = None
    sglang_speculative_num_steps: Optional[int] = None
    sglang_speculative_eagle_topk: Optional[int] = None
    sglang_speculative_num_draft_tokens: Optional[int] = None

    # === Rollout Mode ===
    # Trainer/sampler GPU placement: 'colocate' shares one DeviceGroup (CUDA-IPC); 'standalone'
    # uses disjoint GPUs (NCCL). None selects standalone placement.
    sampler_mode: Optional[Literal['standalone', 'colocate']] = None
    # Which engine backs the independent-process samplers; 'vllm' and 'sglang' are both wired
    # (weight-sync via CheckpointEngineManager). 'transformers' cannot be weight-synced.
    rollout_sampler: Literal['vllm', 'sglang'] = 'vllm'
    # The sampler's own layout (tp/pp/dp). None = under colocate every trainer card holds one
    # replica; without colocation it must be given (or the engine's own width knobs must be).
    sampler_parallel_spec: Optional[str] = None

    # === Async & Scheduling ===
    # How far the rollout may run ahead (off-policy degree); async_generate is the legacy alias.
    async_mode: Literal['none', 'one_step_off', 'fully_async'] = 'none'
    # LEGACY alias of async_mode='one_step_off'; process folds it in when async_mode is unset and
    # validate rejects setting both inconsistently. Prefer async_mode.
    async_generate: bool = False
    # How many policy versions an in-flight trajectory may lag (fully_async only; one_step_off pins
    # 1; 'none' pins 0 and refuses a non-default). A sync pauses running requests, then resumes them.
    max_staleness: int = 1
    # Weight-sync transport: 'full' ships the whole weight set; 'delta_sharded' ships bit-exact sparse
    # patches. Needs standalone placement and a vllm rollout sampler.
    weight_sync_backend: Literal['full', 'delta_sharded'] = 'full'
    # Bound in seconds on every weight-sync call; None takes the backend default (full: one hour;
    # delta_sharded: 300 s). Raise it for a multi-terabyte weight set on a slow link.
    weight_sync_timeout: Optional[int] = None
    # One weight publication every K recorded steps; 1 = every step (historical cadence), K > 1
    # publishes sparsely. Inert on the sync fallback.
    parameter_sync_step: int = 1
    # Colocate vLLM sleep: 0 resident, 1 offloads weights + discards KV cache, 2 discards both.
    # Ignored when not colocated; resource_mode=adaptive accepts 0 and 1 only.
    sleep_level: int = 0
    # Colocate only, independent: offload trainer weights / optimizer state between rollout and update.
    # Ignored when not colocated; resource_mode=adaptive refuses to start when both are false.
    offload_optimizer: bool = False
    offload_model: bool = False

    # === Resource Planning ===
    # 'manual' keeps every knob; 'estimate' applies one static plan; 'adaptive' moves replicas.
    resource_mode: Literal['manual', 'estimate', 'adaptive'] = 'manual'
    # Maximum physical GPUs available to the run; None derives from the cluster (manual ignores).
    resource_total_gpus: Optional[int] = None
    # Per-card memory override in GiB; None uses the smallest visible cluster GPU Ray reports.
    resource_gpu_memory_gib: Optional[float] = None
    # Disjoint GPUs reserved at initialization for runtime role changes.
    resource_flex_gpus: int = 0
    # How many weight syncs the adaptive ClusterAdapter averages each role's pressure over.
    resource_window_steps: int = 3
    # Weight syncs the adaptive ClusterAdapter waits after moving a replica before the next move.
    resource_min_hold_steps: int = 5
    # Explicit estimator overrides; keys validated against RLResourcePlan before actors are built.
    resource_overrides: Optional[Dict[str, Any]] = None

    # === Rollout workers ===
    # Ray CPU replicas the rollout runs on; episodes are routed to them by episode id.
    rollout_num_workers: int = 1

    # === Batch Control ===
    # Prompts per rollout round. None derives from the training batch so each batch fills whole
    # optimizer updates -- never the whole dataset.
    generation_batch_size: Optional[int] = None

    # === Tools & sandbox (multi-turn rollout) ===
    # Tools opt-in from 'tool' plugins; the env pool family is picked by sandbox_kind.
    tools: List[str] = field(default_factory=list)
    # Multi-turn is on iff max_turns is set; per-turn length is sampling max_tokens, and
    # max_trajectory_tokens caps the whole trajectory (independent knobs, either may be None).
    max_turns: Optional[int] = None
    max_trajectory_tokens: Optional[int] = None
    # Sandbox family: 'local' (default), 'agentenv' (needs sandbox_template; also inferred from it),
    # 'openenv' (needs sandbox_env_name), 'openenv_client' (also sandbox_api_url or OPENENV_BASE_URL).
    sandbox_kind: Literal['local', 'agentenv', 'openenv', 'openenv_client'] = 'local'
    # OpenEnv environment package name for sandbox_kind='openenv'/'openenv_client'
    # (e.g. 'coding_env' for OpenEnv's code environments: pip install openenv-<name>).
    sandbox_env_name: Optional[str] = None
    # Constructor kwargs for the OpenEnv environment class (e.g. '{"game_name": "blackjack"}'
    # for openspiel_env, whose default game is 'catch'). None builds the package's default env.
    sandbox_env_kwargs: Optional[Dict[str, Any]] = None
    # AgentENV template name/ID; None builds a local LocalEnv.
    sandbox_template: Optional[str] = None
    # Directory holding the LocalEnv sessions' workspaces; None uses a temp dir.
    sandbox_workspace_root: Optional[str] = None
    # How many episodes may hold a sandbox session at once, over all env replicas; must be >= 1.
    sandbox_num_envs: int = 1
    # Ray CPU replicas the sandbox env runs on; each holds ceil(sandbox_num_envs / sandbox_num_workers)
    # sessions.
    sandbox_num_workers: int = 1
    # Default seconds an env ``reset`` waits for a free session; the streaming admission loop overrides
    # with 0 per call. None waits forever; 0 makes even the batch path non-blocking.
    sandbox_session_wait: Optional[float] = 600.0
    # AgentENV control-plane base URL (sandbox_template set); None lets the SDK read E2B_API_URL.
    sandbox_api_url: Optional[str] = None
    # AgentENV sandbox idle timeout in seconds; None takes AgentEnv's own default.
    sandbox_timeout: Optional[int] = None
    # Default per-command timeout in seconds, for both LocalEnv and AgentEnv.
    sandbox_command_timeout: int = 60
    # Address-space cap per call for a LocalEnv; None does not cap.
    sandbox_memory_limit_gb: Optional[float] = 2.0
    # Compaction boundary: 'drop' (default) keeps only the final segment trainable (one row per
    # episode); 'collect' freezes each written-out segment into its own row sharing one outcome.
    segment_policy: Literal['drop', 'collect'] = 'drop'
    # Name of a 'harness' plugin that runs an external agent program per episode (codex,
    # ms_agent, or your own via --external_plugins); None rolls out with the built-in tool loop.
    harness: Optional[str] = None
    # Wall-clock seconds before the harness agent program is killed (the only bound on a harness
    # episode); None takes the CliAgent default (1800). Raise it for long trajectories (e.g. 128K).
    harness_timeout: Optional[float] = None
    # Which --orm reward slots are served to the sandbox over the rollout's endpoint, named by service
    # name (an adapter slot by its directory basename, a bare RM by its model id); a script run in the
    # sandbox POSTs {TWINKLE_BASE_URL}/rewards/<name> and gets the score back; the endpoint does not
    # tally -- the episode's reward is what the episode_end plugin returns. None serves nothing.
    # Rule rewards always stay on the driver. Needs --tools sandbox.
    sandbox_rewards: Optional[List[str]] = None
    # Name of an 'episode_end' plugin that runs when an episode ends, before its sandbox session closes
    # (your own via --external_plugins); None runs nothing there.
    episode_end: Optional[str] = None
    # Per-slot weights for the score vector the episode_end plugin returns; None weighs equally.
    # Length is checked against the returned vector at scoring time.
    sandbox_reward_weights: Optional[List[float]] = None
