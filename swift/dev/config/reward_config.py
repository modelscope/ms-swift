# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional

from .base import Config


@dataclass
class RewardConfig(Config):
    """The --orm/--prm reward channels, their models, and the rule plugins' hyperparameters.

    One shared surface for online RL (GRPO/PPO/RFT) and best-of-n synthesis, so neither business
    borrows the other's Config; rule plugins read their knobs off it (cls(args=config)).
    """

    # === Channels ===
    # Each item: a rule name, a plugin class/callable, or a reward-model id; weights align to the
    # typed order. A non-rule string is a frozen MODEL id (scalar-only online; judge on synthesis).
    orm: List[Any] = field(default_factory=list)
    orm_weights: Optional[List[float]] = None  # per-item weights; None = equal
    # LoRA for each MODEL id in orm (positional with the model subsequence). One entry with no model
    # id = reuse the sampler itself as a generative judge wearing that LoRA (synthesis path only).
    orm_adapters: Optional[List[str]] = None
    # model_type / model_revision / chat template per MODEL id in orm (positional, subsequence).
    orm_model_type: Optional[List[str]] = None
    # Task head to load each orm MODEL id as (positional, subsequence); overrides checkpoint task_type
    # inference -- 'seq_cls' loads a causal-LM checkpoint as a scalar (num_labels=1) reward model.
    orm_task_type: Optional[List[str]] = None
    orm_model_revision: Optional[List[str]] = None
    # A reward model often trains under a different template than the policy; wrong one = silent drift.
    orm_template: Optional[List[str]] = None
    # Parallel layouts for this channel's reward models, positional with the MODEL ids (a single
    # entry broadcasts to all of them). None takes the trainer's layout under colocate and must be
    # written without it.
    orm_parallel_spec: Optional[List[str]] = None
    # Process-reward channel, same grammar as orm: synthesis ranks with it as a second axis; GRPO
    # turns it into a per-token process reward blended by prm_orm_mix.
    prm: List[Any] = field(default_factory=list)
    prm_weights: Optional[List[float]] = None
    # LoRA for the MODEL id in prm, positional as orm_adapters; no model id = sampler-reuse judge.
    prm_adapters: Optional[List[str]] = None
    # model_type / model_revision / chat template for the MODEL id in prm (positional, as orm's).
    prm_model_type: Optional[List[str]] = None
    # Task head for the prm MODEL id, as orm_task_type (online RL places only a SCALAR frozen PRM).
    prm_task_type: Optional[List[str]] = None
    prm_model_revision: Optional[List[str]] = None
    prm_template: Optional[List[str]] = None
    # The PRM channel's layouts, same grammar (single entry broadcasts) and same None rule as
    # orm_parallel_spec.
    prm_parallel_spec: Optional[List[str]] = None
    # Which plugin segments the PRM steps: 'turn' or 'delimiter' (prm_step_delimiter closes a segment).
    # None picks 'turn' for multi-turn (max_turns set), 'delimiter' otherwise; only read with a --prm channel.
    prm_scorer: Optional[Any] = None
    # The 'delimiter' segmentation's step boundary in the decoded assistant text ('\n' default).
    prm_step_delimiter: Optional[str] = None
    # PRM/ORM fusion on every response token: mix*process + (1-mix)*orm; 0 = standard GRPO, 1 = pure
    # process. Must be in [0, 1]; only read when a --prm channel is active for rl_type=grpo.
    prm_orm_mix: float = 0.5
    # Weight of the env reward (session ``rewards.env``, which the episode_end plugin's score vector
    # folds into) in the reward fold. 1.0 adds it to training; 0.0 records it in metrics only.
    # Non-negative.
    env_reward_weight: float = 1.0
    # str.format judge prompt (prompt=/completion=); generative/api judges only, shared by RL and
    # synthesis so a judge renders verdicts identically wherever it scores.
    judge_template: Optional[str] = None
    # The model name an http(s) judge endpoint serves (its /chat/completions 'model'). Required for an
    # --orm/--prm entry that is a URL: the endpoint, not swift, owns the weights and their name.
    judge_model: Optional[str] = None
    # How this channel's generative judge verdict is read into a score: a 'reward_parser' plugin name,
    # class or callable(text) -> float|None. None reads the built-in 'Reward: <score>' convention.
    # Applies to every generative kind (sampler-reuse, own engine, http endpoint).
    orm_parser: Optional[Any] = None
    prm_parser: Optional[Any] = None

    # === Reward rule hyperparameters ===
    # Read by the cosine / repetition / soft-length rules off this config (cls(args=config)).
    cosine_min_len_value_wrong: float = -0.5
    cosine_max_len_value_wrong: float = 0.0
    cosine_min_len_value_correct: float = 1.0
    cosine_max_len_value_correct: float = 0.5
    cosine_max_len: Optional[int] = None
    repetition_n_grams: int = 3
    repetition_max_penalty: float = -1.0
    soft_max_length: Optional[int] = None
    soft_cache_length: Optional[int] = None

    # === Code Execution Reward (--orm code_execution) ===
    # Scores a generated program against the dataset's test_cases column; read off this config.
    code_language: str = 'python'
    code_timeout: int = 10
    code_max_concurrency: int = 8
    code_memory_limit_gb: Optional[float] = 2.0
    code_sandbox_template: Optional[str] = None
