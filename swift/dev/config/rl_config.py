# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Literal, Optional

from .base import Config

# The f-divergences DPO can stand in for the KL; validate derives its accepted set from this alias
# via typing.get_args, so the static type and the validator cannot drift apart.
F_DIVERGENCE_TYPE = Literal['reverse_kl', 'forward_kl', 'js_divergence', 'alpha_divergence']

# Recipe families: a new on-policy algorithm joins POLICY_RL_TYPES, not each validator gate.
POLICY_RL_TYPES = frozenset({'grpo', 'ppo', 'real'})
DISTILL_RL_TYPES = frozenset({'gkd'})
PREFERENCE_RL_TYPES = frozenset({'dpo', 'kto', 'cpo', 'orpo', 'simpo', 'rm'})
#: Algorithms that train against a separate reference model; the others fold the reference into
#: their loss (CPO/ORPO/SimPO) or use the adapter-disabled base under LoRA. process and validate read this.
RL_TYPES_USING_REF_MODEL = POLICY_RL_TYPES | frozenset({'dpo', 'kto'})
#: Of those, the ones whose only use of the reference is the KL term: beta=0 drops it, so no reference
#: is loaded even under full-parameter tuning.
RL_TYPES_DROPPING_REF_AT_BETA_ZERO = ('grpo', 'real')
#: Rollout + weight publish.
ONLINE_RL_TYPES = POLICY_RL_TYPES | DISTILL_RL_TYPES | frozenset({'rft'})
#: Online recipes that read the streaming resource plan (RFT's round loop does not).
STREAMING_RL_TYPES = POLICY_RL_TYPES | DISTILL_RL_TYPES


@dataclass
class RLConfig(Config):
    """RLHF algorithm hyperparameters for all supported rl_type variants."""

    # === Core ===
    # Which algorithm the RL command runs.
    rl_type: Literal['dpo', 'orpo', 'simpo', 'kto', 'cpo', 'rm', 'ppo', 'grpo', 'gkd', 'rft', 'real'] = 'dpo'
    ref_model: Optional[str] = None
    ref_adapters: List[str] = field(default_factory=list)
    ref_model_type: Optional[str] = None
    ref_model_revision: Optional[str] = None
    # Parallel layout for the reference model's DeviceGroup ('dp2'/'tp2'...). None takes the
    # trainer's layout under colocate and must be written without it. A LoRA/disable_adapter
    # reference ignores it. With --sync_ref_model the reference is kept in step with the policy
    # weight for weight, so its sharding has to be the policy's: None then always inherits the
    # policy layout, and a written layout has to equal it.
    ref_parallel_spec: Optional[str] = None
    # FSDP selector for the separately built frozen reference ('fsdp2' or a config file). None
    # inherits the trainer's --fsdp (and --fsdp_config); 'none'/'off' disables FSDP for this role.
    ref_fsdp: Optional[str] = None
    # dpo/kto only: move the separately built frozen reference (full tuning, or --ref_adapters) to
    # the CPU between its logps forwards. It shares the trainer's cards under --sampler_mode
    # colocate, so one card then holds the trainer plus one set of weights at a time.
    offload_ref_model: bool = False
    # Parallel layout for the critic's DeviceGroup ('dp2'/'tp2'...). None takes the trainer's layout
    # under colocate and must be written without it. The critic always plans its own group.
    critic_parallel_spec: Optional[str] = None
    # FSDP selector for the trainable PPO value critic ('fsdp2' or a config file). None inherits the
    # trainer's --fsdp (and --fsdp_config); 'none'/'off' disables FSDP for the critic.
    critic_fsdp: Optional[str] = None
    beta: Optional[float] = None
    max_completion_length: int = 512
    # Storage dtype of the online policy's parameters (transformers backend). Default 'float32' keeps
    # fp32 master weights for full-param; under an adapter an UNNAMED default uses the compute dtype.
    actor_param_dtype: Literal['float32', 'float16', 'bfloat16'] = 'float32'

    # === DPO ===
    label_smoothing: float = 0
    rpo_alpha: Optional[float] = None
    ld_alpha: Optional[float] = None
    discopop_tau: float = 0.05
    loss_type: Optional[List[str]] = None
    loss_weights: Optional[List[float]] = None
    cpo_alpha: float = 1.0
    simpo_gamma: float = 1.0

    # === KTO ===
    desirable_weight: float = 1.0
    undesirable_weight: float = 1.0

    # === PPO ===
    num_ppo_epochs: int = 4
    whiten_rewards: bool = False
    kl_coef: float = 0.05
    cliprange: float = 0.2
    vf_coef: float = 0.1
    cliprange_value: float = 0.2
    gamma: float = 1.0
    lam: float = 0.95
    # Length-adaptive GAE lambda (SAO): lambda_i = 1 - 1/(lam_alpha * response_len_i), clamped to
    # [0, 1]; None keeps the fixed lam.
    lam_alpha: Optional[float] = None

    # === GRPO ===
    num_generations: int = 8
    log_completions: bool = False
    num_iterations: int = 1
    epsilon: float = 0.2
    epsilon_high: Optional[float] = None
    delta: Optional[float] = None
    advantage_estimator: Optional[Literal[
        'grpo',
        'rloo',
        'reinforce_plus_plus',
        'reinforce_plus_plus_baseline',
        'remax',
        'opo',
        'gpg',
        'grpo_passk',
        'gae',
    ]] = None
    f_norm: float = 1.0  # GPG advantage normalization divisor; 1.0 disables
    # Discount of an earlier collected segment's broadcast advantage by the trainable tokens its
    # episode still generates after it (gamma ** N); 1.0 = uniform. Needs segment_policy='collect'.
    segment_discount: float = 1.0
    kl_in_reward: Optional[bool] = None
    scale_rewards: Optional[Literal['group', 'batch', 'none', 'gdpo']] = None
    importance_sampling_level: Literal['token', 'sequence', 'sequence_token'] = 'token'
    dynamic_sample: bool = False
    max_resample_times: int = 3
    overlong_filter: bool = False

    # === Additional policy-loss knobs (clip_cov / kl_cov / dppo / dro) ===
    dro_beta: float = 0.1  # DRO quadratic log-ratio penalty strength (loss_type='dro'); > 0
    # DPPO truncated IS weight bound; the divergence threshold reuses epsilon/epsilon_high (verl).
    clip_ratio_c: float = 20.0
    clip_cov_ratio: float = 0.0002  # Clip-Cov fraction of valid tokens zeroed out
    clip_cov_lb: float = 1.0
    clip_cov_ub: float = 5.0
    kl_cov_ratio: float = 0.0002  # KL-Cov fraction of valid tokens with the extra KL penalty
    ppo_kl_coef: float = 1.0
    # DIS (loss_type='dis'): stop-gradient through the IS weight; the trust interval reuses
    # epsilon / epsilon_high (unset epsilon_high keeps DIS's wide 5.0 upper bound).
    dis_detach_importance_weight: bool = True

    # === CHORD auxiliary SFT ===
    chord_sft_dataset: List[str] = field(default_factory=list)
    chord_sft_per_device_train_batch_size: Optional[int] = None
    chord_enable_phi_function: bool = False
    chord_mu_warmup_steps: Optional[int] = None
    chord_mu_decay_steps: Optional[int] = None
    chord_mu_peak: Optional[float] = None
    chord_mu_valley: Optional[float] = None

    # === Reference synchronization ===
    sync_ref_model: bool = False
    ref_model_sync_steps: int = 512
    ref_model_mixup_alpha: float = 0.6
    log_entropy: bool = False
    top_entropy_quantile: float = 1.0
    tau_pos: float = 1.0
    tau_neg: float = 1.05
    fipo_decay_rate: float = 32.0
    fipo_clip_range: Optional[float] = 0.2
    fipo_clip_high_only: bool = True
    fipo_safety_threshold: Optional[float] = 4.0
    teacher_kl_coef: float = 1.0

    # === RLSD / SDAR self-distillation ===
    advantage_reweight: Optional[Literal['rlsd']] = None
    rlsd_lambda: float = 0.5
    rlsd_reweight_clip_range: float = 0.2
    rlsd_lambda_warmup_steps: int = 0
    rlsd_lambda_decay_steps: int = 0
    rlsd_negative_only: bool = False
    sdar_loss_coef: float = 0.0
    sdar_gate_beta: float = 5.0

    rollout_importance_sampling_mode: Optional[Literal['token_truncate', 'token_mask', 'sequence_truncate',
                                                       'sequence_mask']] = None
    rollout_importance_sampling_threshold: float = 2.0
    log_rollout_offpolicy_metrics: bool = False
    off_policy_sequence_mask_delta: Optional[float] = None
    # Additive score-centering term over the sampler's top-k heads (GPG only).
    score_centering: bool = False
    score_centering_top_k: int = 8

    # === GKD ===
    sft_alpha: float = 0
    lmbda: float = 0.5
    gkd_logits_topk: Optional[int] = None

    # === RM ===
    center_rewards_coefficient: Optional[float] = None

    # === Teacher Model ===
    # Teacher scoring backend; sampler is the single-command default, model is required for full-vocab GKD.
    teacher_backend: Literal['sampler', 'model'] = 'sampler'
    # Always a list; multiple teachers are routed per sample by teacher_tags.
    teacher_model: Optional[List[str]] = None
    teacher_adapters: List[str] = field(default_factory=list)
    teacher_model_type: Optional[str] = None
    teacher_model_revision: Optional[str] = None
    teacher_deepspeed: Optional[str] = None
    # FSDP selector for the frozen model teacher ('fsdp2' or a config file). None inherits the
    # trainer's --fsdp (and --fsdp_config); 'none'/'off' disables FSDP for the teacher. An explicit
    # teacher_deepspeed takes precedence over an inherited --fsdp.
    teacher_fsdp: Optional[str] = None
    offload_teacher_model: bool = False
    # Per-teacher route tags, positional with teacher_model; required only for multiple teachers.
    teacher_tags: Optional[List[List[str]]] = None
    # Dataset column used to route each sample to exactly one teacher.
    teacher_tag_key: str = 'dataset'
    # Model-teacher training DeviceMesh; None inherits the policy layout. P0 requires identical layout.
    teacher_model_parallel_spec: Optional[str] = None
    # Sampler-teacher inference topology; only tp/dp are accepted and pipeline parallel is fixed to 1.
    teacher_sampler_parallel_spec: Optional[str] = None

    # === RFT / RAFT / ReST (rejection-sampling fine-tuning) ===
    # Completions sampled per prompt each iteration; None reuses num_generations.
    rft_num_samples: Optional[int] = None
    # How sampled completions are filtered: 'best_of_n' keeps the best per prompt, 'threshold'
    # keeps >= rft_threshold, 'top_k' keeps the rft_top_k best. Empty selection fails loudly.
    rft_select: Literal['best_of_n', 'threshold', 'top_k'] = 'best_of_n'
    rft_threshold: float = 0.0  # reward cutoff for rft_select='threshold'
    rft_top_k: int = 1  # per-prompt keep count for rft_select='top_k'
    # Rejection-sampling rounds (sample -> score -> filter -> SFT -> re-sync); 1 = one best-of-n pass.
    rft_iterations: int = 1
    # Hard cap on kept completions per prompt (a memory bound for 'threshold'); None keeps all.
    rft_max_samples_per_prompt: Optional[int] = None

    # Compute the KL term explicitly rather than folding it into the advantage; None = per-algorithm.
    calculate_KL: Optional[bool] = None
    f_divergence_type: F_DIVERGENCE_TYPE = 'reverse_kl'
    f_alpha_divergence_coef: float = 0.5  # only read when f_divergence_type='alpha_divergence'
    # Drop the reference model and score against a constant: removes a whole model from memory and
    # the anchor keeping the policy near where it started.
    reference_free: bool = False
    real_tau: float = 0.5  # temperature on the REAL objective's soft constraint
    # Replay the router's expert choices from the generating pass in the training pass, so an MoE
    # policy's log-probs are computed under the routing that produced the tokens.
    router_replay_mode: Literal['disabled', 'R2', 'R3'] = 'disabled'
    # Replay the sampler's per-token distribution in the training forward so the GRPO ratio is
    # measured against the exact support set (GRPO-only; no KL penalty, no multi-turn).
    enable_sampling_replay: bool = False
    # Private resolved state: an explicit teacher_model == model became a dynamic self-teacher.
    _teacher_dynamic_self: bool = False
    # LoRA dynamic self-teacher scores the adapter-disabled base view. Private.
    _teacher_use_disable_adapter: bool = False
