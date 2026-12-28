# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

from copy import copy
from inspect import signature
from twinkle.loss import GRPOLoss
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple, Type

from swift.dev.config.process import effective_temperature, policy_clip_range

if TYPE_CHECKING:
    from swift.dev.config import GenerationConfig, RLConfig, TrainConfig
    from swift.dev.model import TrainableModel

# Losses that read ``outputs['embeddings']`` (the pooled, L2-normalized sentence vector) rather
# than logits. Keys are swift loss names as they appear in TrainConfig.loss_type.
EMBEDDING_LOSS_TYPES = ('infonce', 'cosine_similarity', 'contrastive', 'online_contrastive')

# Reranker (cross-encoder) losses: score query-document pairs from logits, no pair interleaving.
RERANKER_LOSS_TYPES = ('pointwise_reranker', 'listwise_reranker')

# Sequence-classification problem types; picks the loss objective (MSE / CE / BCE).
PROBLEM_TYPES = ('regression', 'single_label_classification', 'multi_label_classification')


def liger_fused_ce_enabled(train_config: TrainConfig) -> bool:
    """True when the run asked for Liger's fused-linear-cross-entropy loss path.

    Both ``use_liger_kernel`` and ``liger_kernel_config['fused_linear_cross_entropy']`` must be on.
    It selects the loss only; the loss's ``fused_lm_head`` declaration makes twinkle's forward skip
    the lm_head GEMM.
    """
    return bool(
        train_config.use_liger_kernel and (train_config.liger_kernel_config or {}).get('fused_linear_cross_entropy'))


def resolve_supervised_loss(loss_type: str, builtin: Tuple[str, ...]) -> Type:
    """Resolve a supervised task's ``--loss`` name to a Loss *type*.

    Accepts the task's builtin names and any class registered under that name with ``register_loss``;
    other names (including the RL objectives, whose constructor contracts differ) are rejected with
    the builtin list.
    """
    from swift.dev.utils.naming import _DEV_LOSS_MAPPING, resolve_loss

    if loss_type in builtin:
        return resolve_loss(loss_type)
    cls = _DEV_LOSS_MAPPING.get(loss_type.lower())
    if cls is not None:
        return cls
    raise NotImplementedError(f'--loss {loss_type!r} is neither a builtin ({list(builtin)}) nor a class '
                              'registered under that name with register_loss.')


def configure_loss(
    model: TrainableModel,
    *,
    loss_type: str = 'cross_entropy',
    reduction: str = 'sum',
    enable_channel_loss: bool = False,
    dft: bool = False,
    fused_linear_cross_entropy: bool = False,
    **kwargs,
) -> None:
    """Set the SFT loss on ``model`` with an explicit reduction (default 'sum', GA-correct).

    ``loss_type`` is ``'cross_entropy'`` or a class registered via ``register_loss`` (RL objectives
    belong to :func:`configure_rl_loss`); the loss must accept ``reduction``/``dft``/``**kwargs``.
    ``enable_channel_loss``/``dft`` add channel-grouped / DFT-weighted aggregations;
    ``fused_linear_cross_entropy`` selects Liger's fused lm_head+CE loss.
    """
    from swift.dev.utils.naming import resolve_loss

    if fused_linear_cross_entropy:
        # The fused kernel computes CE itself, so the channel-grouped and DFT-weighted aggregations
        # do not apply -- refuse rather than silently drop them.
        if enable_channel_loss or dft:
            raise ValueError('fused_linear_cross_entropy replaces the standard CE path and cannot be combined '
                             'with enable_channel_loss or enable_dft_loss.')
        loss_cls = resolve_loss('liger_fused_linear_cross_entropy')
        model.set_loss(loss_cls(reduction=reduction, **kwargs))
        return
    loss_cls = resolve_loss('channel') if enable_channel_loss else resolve_supervised_loss(
        loss_type, ('cross_entropy', ))
    # A loss with a fixed objective contract (e.g. qwen3_tts) may not take the supervised knobs.
    # Pass only what its constructor accepts: a user-enabled option it cannot honor is an error,
    # while ``reduction`` is internal GA bookkeeping -- such a loss declares its own ``reduction``.
    parameters = signature(loss_cls.__init__).parameters
    accepts_var_kwargs = any(p.kind is p.VAR_KEYWORD for p in parameters.values())

    def accepts(name):
        return accepts_var_kwargs or name in parameters

    options = {'dft': dft, **kwargs}
    dropped = sorted(name for name, value in options.items() if value and not accepts(name))
    if dropped:
        raise ValueError(f'loss {loss_type!r} does not accept the enabled options {dropped}.')
    call_kwargs = {name: value for name, value in options.items() if accepts(name)}
    if accepts('reduction'):
        call_kwargs['reduction'] = reduction
    model.set_loss(loss_cls(**call_kwargs))


def configure_embedding_loss(model: TrainableModel,
                             *,
                             loss_type: str = 'infonce',
                             mrl_dims: Optional[Dict[int, float]] = None,
                             **kwargs) -> None:
    """Set the embedding (contrastive) loss on ``model``.

    Separate from :func:`configure_loss` (incompatible contracts). Applied on BOTH backends.
    ``mrl_dims`` is the Matryoshka ``{dim: weight}`` (None = full width); **kwargs forward to the
    loss constructor.
    """
    loss_cls = resolve_supervised_loss(loss_type, EMBEDDING_LOSS_TYPES)
    if mrl_dims is not None:
        kwargs['mrl_dims'] = mrl_dims
    model.set_loss(loss_cls(**kwargs))


def configure_reranker_loss(model: TrainableModel, *, loss_type: str = 'pointwise_reranker', **kwargs) -> None:
    """Set a reranker (cross-encoder) loss on ``model``; reads ``outputs['logits']``.

    Works on both backends (transformers num_labels=1 SequenceClassification head; Megatron bridge
    seq_cls head). ``loss_type`` is one of :data:`RERANKER_LOSS_TYPES`; **kwargs forward to the
    constructor.
    """
    loss_cls = resolve_supervised_loss(loss_type, RERANKER_LOSS_TYPES)
    model.set_loss(loss_cls(**kwargs))


def configure_seq_cls_loss(model: TrainableModel, *, problem_type: str, num_labels: int, **kwargs) -> None:
    """Set the sequence-classification loss on ``model``.

    ``problem_type`` is REQUIRED (not inferred): regression -> MSE, single_label -> CE,
    multi_label -> BCE, matching HF/legacy numerics. ``num_labels`` is the class count (1 for
    regression), used for the CE reshape and the MSE squeeze.
    """
    from swift.dev.utils.naming import resolve_loss

    if problem_type not in PROBLEM_TYPES:
        raise ValueError(f'problem_type must be one of {list(PROBLEM_TYPES)}, got {problem_type!r}. '
                         'It is required (not inferred) so the training objective is explicit.')
    loss_cls = resolve_loss('seq_cls')
    model.set_loss(loss_cls(problem_type=problem_type, num_labels=num_labels, **kwargs))


# Decision (typed-decision System-1 scoring) loss types;
DECISION_LOSS_TYPES = ('scoring', 'distill_rps', 'smooth_brier', 'ce_rps')


def configure_decision_loss(model: TrainableModel, *, loss_type: str = 'scoring', **kwargs) -> None:
    loss_cls = resolve_supervised_loss(loss_type, DECISION_LOSS_TYPES)
    model.set_loss(loss_cls(**kwargs))


def configure_decision_metric(model: TrainableModel) -> None:
    from twinkle.metric import Accuracy, LossMetric

    from swift.dev.metric.decision import DecisionEvalLossMetric, DecisionScoringMetric

    # remove_metric affects both statuses. Keep the original training loss metric.
    model.remove_metric(LossMetric)
    model.add_metric(LossMetric, is_training=True)
    model.add_metric(DecisionEvalLossMetric, is_training=False)
    model.add_metric(DecisionScoringMetric, is_training=None)
    # Strip the default token-Accuracy metric worker-side: remove_metric is @remote_function; reading
    # model.optimizer_group here would hit the driver's Ray proxy stub, which has no optimizer_group.
    model.remove_metric(Accuracy)


# RFT is absent on purpose -- it does plain cross-entropy SFT on the filtered set.
_RL_LOSS_NAME = {
    'grpo': 'grpo',
    'dpo': 'dpo',
    'cpo': 'cpo',
    'orpo': 'orpo',
    'simpo': 'simpo',
    'gkd': 'gkd',
    'rm': 'reward',
    'kto': 'kto',
    # The declared contract: a PPO policy trains with GRPOLoss (sequence-mean aggregation); twinkle's
    # by-name PPOLoss registration serves the webui loss component only.
    'ppo': 'grpo',
}


def configure_rl_loss(model: TrainableModel,
                      rl_config: 'RLConfig',
                      generation_config: Optional['GenerationConfig'] = None) -> None:
    """Set the RL loss on ``model`` from ``rl_config.rl_type`` and its hyperparameters.

    Maps the dev Config onto the twinkle loss constructor, forwarding only the fields each
    algorithm reads. The loss rides ``set_loss`` as the CLASS NAME + constructor kwargs -- the one
    form every transport takes (in-process, Ray, HTTP); the name must live in twinkle.loss, or a
    typo would be routed to the hub-plugin loader instead of failing.
    """
    from swift.dev.utils.naming import resolve_loss

    rl_type = 'grpo' if rl_config.rl_type == 'real' else rl_config.rl_type
    if rl_type not in _RL_LOSS_NAME:
        raise ValueError(f'Unknown rl_type={rl_type!r}; expected one of {sorted(_RL_LOSS_NAME)}.')

    loss_name = _RL_LOSS_NAME[rl_type]
    temperature = effective_temperature(generation_config) if rl_type == 'gkd' else None
    grpo_loss_type = 'real' if rl_config.rl_type == 'real' else 'grpo'
    if rl_type in ('grpo', 'ppo') and (rl_config.loss_type or rl_config.rl_type == 'real'):
        if rl_config.loss_type:
            grpo_loss_type = rl_config.loss_type[0]
        # dapo reuses BNPO's aggregation, fipo the plain GRPO surrogate (+future-KL weighting) --
        # both resolve to a base class here while the variant rides in via ``grpo_loss_type``.
        loss_name = {'dapo': 'bnpo', 'fipo': 'grpo'}.get(grpo_loss_type, grpo_loss_type)
    loss_cls = resolve_loss(loss_name)
    if rl_type in ('grpo', 'ppo') and rl_config.chord_sft_dataset:
        # CHORD mixes the policy gradient with a supervised CE term: BOTH must be registered under
        # their loss_keys, or the mixture silently degrades to plain GRPO.
        from twinkle.loss import CrossEntropyLoss

        model.set_loss(
            loss_cls.__name__,
            loss_key='grpo',
            **_rl_loss_kwargs(rl_type, rl_config, grpo_loss_type, temperature=temperature))
        model.set_loss(
            CrossEntropyLoss.__name__,
            loss_key='sft',
            reduction='sum',
            probability_weight=('p_one_minus_p' if rl_config.chord_enable_phi_function else None),
        )
        return
    model.set_loss(loss_cls.__name__, **_rl_loss_kwargs(rl_type, rl_config, grpo_loss_type, temperature=temperature))


def configure_ppo_value_loss(value_model: TrainableModel, rl_config: 'RLConfig') -> None:
    """Set PPO's clipped value-regression loss on the critic (a seq_cls num_labels=1 value model).

    Forwards ``cliprange_value`` and ``vf_coef``; the loop supplies ``returns``/``old_values`` per step.
    The CLASS NAME + kwargs form (see :func:`configure_rl_loss`) rides every transport alike.
    """
    from swift.dev.utils.naming import resolve_loss

    loss_cls = resolve_loss('ppo_value')
    value_model.set_loss(loss_cls.__name__, cliprange_value=rl_config.cliprange_value, vf_coef=rl_config.vf_coef)


def configure_rl_metrics(model: TrainableModel, rl_config: 'RLConfig', temperature: float = 1.0) -> None:
    """Register the algorithm-specific twinkle.metric component on ``model`` for this rl_type.

    Adds ONLY what the default ``LossMetric`` cannot express. MUST be called AFTER
    ``configure_optimizer``. The metric rides ``add_metric`` as the CLASS NAME + constructor
    kwargs; the name must live in twinkle.metric, or a typo would be routed to the hub-plugin
    loader instead of failing.
    """
    from twinkle.metric import CISPOMetric, DISMetric, DPOMetric, GRPOMetric, GSPOMetric, PPOMetric

    from swift.dev.config.process import policy_clip_range

    rl_type = 'grpo' if rl_config.rl_type == 'real' else rl_config.rl_type
    if rl_type == 'grpo' or (rl_type == 'ppo' and rl_config.loss_type):
        # Mirror configure_rl_loss's variant resolution: the metric's clip statistic must match the
        # loss's (GSPO clips a per-sequence geometric-mean ratio; CISPO/DIS count unconditionally).
        grpo_loss_type = rl_config.loss_type[0] if rl_config.loss_type else 'grpo'
        metric_cls = {'gspo': GSPOMetric, 'cispo': CISPOMetric, 'dis': DISMetric}.get(grpo_loss_type, GRPOMetric)
        # ``temperature`` recovers the T=1 report scale from sampler-temperature logps, so it must
        # match the generation temperature used by rollout.
        kwargs: Dict[str, Any] = {'epsilon': policy_clip_range(rl_config), 'temperature': temperature}
        if rl_config.epsilon_high is not None:
            kwargs['epsilon_high'] = rl_config.epsilon_high
        if rl_config.chord_sft_dataset:
            kwargs['loss_key'] = 'grpo'
        model.add_metric(metric_cls.__name__, is_training=True, **kwargs)
    elif rl_type == 'ppo':
        # PPO's policy loss is the shared clipped surrogate with clip range ``cliprange``; PPOMetric
        # reports the same token-level ratio/clip stats.
        model.add_metric(
            PPOMetric.__name__,
            is_training=True,
            epsilon=policy_clip_range(rl_config),
            temperature=temperature,
            **({
                'loss_key': 'grpo'
            } if rl_config.chord_sft_dataset else {}),
        )
    elif rl_type in ('dpo', 'cpo', 'orpo', 'simpo'):
        # Paired preference objectives: forward beta only when set so twinkle's default stands.
        kwargs = {'beta': rl_config.beta} if rl_config.beta is not None else {}
        model.add_metric(DPOMetric.__name__, is_training=True, **kwargs)
    # gkd / kto / rm: no algorithm-specific component (the training loss IS the teacher-student
    # divergence for gkd; kto is unpaired; rm is a score head).


def configure_ppo_value_metric(value_model: TrainableModel, rl_config: 'RLConfig') -> None:
    """Register ``PPOValueMetric`` on PPO's critic (peer of :func:`configure_ppo_value_loss`).

    Surfaces value_mean / return_mean / value_clip_ratio / explained_variance. MUST be called after
    the critic's ``configure_optimizer``; the NAME + kwargs wire form rides every transport alike.
    """
    from twinkle.metric import PPOValueMetric

    value_model.add_metric(PPOValueMetric.__name__, is_training=True, epsilon=rl_config.cliprange_value)


def configure_embedding_metric(model: TrainableModel) -> None:
    """Register twinkle's ``EmbeddingMetric`` on an embedding (InfoNCE/contrastive) model.

    Surfaces ``pos_sim`` (should RISE) and ``neg_sim`` (should stay flat or FALL). MUST be called
    AFTER ``configure_optimizer``; passed as a CLASS object, never a name string.
    """
    from twinkle.metric import EmbeddingMetric

    model.add_metric(EmbeddingMetric, is_training=True)


def _rl_loss_kwargs(rl_type: str,
                    rl_config: 'RLConfig',
                    grpo_loss_type: str = 'grpo',
                    temperature: Optional[float] = None) -> Dict[str, Any]:
    """The constructor kwargs for one rl_type's loss, forwarding only the fields it reads.

    ``grpo_loss_type`` is the resolved GRPO variant, whose own hyperparameters are read only by its
    loss subclass.
    """
    if rl_type in ('grpo', 'gkd', 'ppo'):
        return _online_loss_kwargs(rl_type, rl_config, grpo_loss_type, temperature=temperature)
    return _preference_loss_kwargs(rl_type, rl_config)


def _online_loss_kwargs(rl_type: str,
                        rl_config: 'RLConfig',
                        grpo_loss_type: str = 'grpo',
                        temperature: Optional[float] = None) -> Dict[str, Any]:
    """kwargs for the on-policy losses (GRPO/PPO clip params, GKD's temperature); grpo/gkd read beta."""
    kwargs: Dict[str, Any] = {}
    if rl_type == 'gkd':
        if rl_config.beta is not None:
            kwargs['beta'] = rl_config.beta
        assert temperature is not None
        kwargs['temperature'] = temperature
        # Auxiliary supervised CE mixed into the distillation loss on dataset-sourced rounds; 0
        # (default) keeps pure distillation (enabled per round via apply_sft_loss=True).
        kwargs['sft_alpha'] = rl_config.sft_alpha
        return kwargs
    if rl_type == 'ppo':
        policy_config = copy(rl_config)
        policy_config.epsilon = policy_clip_range(rl_config)
        if rl_config.advantage_estimator in (None, 'gae'):
            policy_config.beta = None
        kwargs = _online_loss_kwargs('grpo', policy_config, grpo_loss_type)
        defaults = signature(GRPOLoss.__init__).parameters
        return {
            key: value
            for key, value in kwargs.items()
            if key == 'epsilon' or key not in defaults or value != defaults[key].default
        }
    # grpo: KL is either folded into the reward or added by GRPOLoss, never both.
    calculate_kl = rl_config.calculate_KL is not False
    if (rl_config.advantage_estimator != 'gae' and rl_config.beta is not None and not rl_config.kl_in_reward
            and calculate_kl):
        kwargs['beta'] = rl_config.beta
    kwargs['epsilon'] = rl_config.epsilon
    if rl_config.epsilon_high is not None:
        kwargs['epsilon_high'] = rl_config.epsilon_high
    # Variant-only hyperparameters are read solely by their own loss subclass, so forward them only
    # for the matching variant -- the base GRPOLoss would drop them silently (dead-param trap).
    if grpo_loss_type == 'sapo':
        kwargs['tau_pos'] = rl_config.tau_pos
        kwargs['tau_neg'] = rl_config.tau_neg
    elif grpo_loss_type == 'dr_grpo':
        kwargs['max_completion_length'] = rl_config.max_completion_length
    elif grpo_loss_type == 'real':
        # REAL reduces each sequence to a scalar score and splits generation groups, so it needs the
        # group size to reshape the batch; its soft-constraint temperature is real_tau.
        kwargs['real_tau'] = rl_config.real_tau
        kwargs['num_generations'] = rl_config.num_generations
    elif grpo_loss_type == 'dro':
        # DRO's quadratic log-ratio penalty strength; read only by DROLoss (it validates >0).
        kwargs['dro_beta'] = rl_config.dro_beta
    elif grpo_loss_type in ('dppo_tv', 'dppo_kl'):
        # DPPO's divergence threshold IS the shared epsilon/epsilon_high, already forwarded above;
        # the only DPPO-specific knob is the truncated-IS stability bound.
        kwargs['clip_ratio_c'] = rl_config.clip_ratio_c
    elif grpo_loss_type == 'clip_cov':
        # Clip-Cov's covariance-window bounds and the fraction of tokens to zero; read only by ClipCovLoss.
        kwargs['clip_cov_ratio'] = rl_config.clip_cov_ratio
        kwargs['clip_cov_lb'] = rl_config.clip_cov_lb
        kwargs['clip_cov_ub'] = rl_config.clip_cov_ub
    elif grpo_loss_type == 'kl_cov':
        # KL-Cov's selected-token fraction and the extra KL coefficient; read only by KLCovLoss.
        kwargs['kl_cov_ratio'] = rl_config.kl_cov_ratio
        kwargs['ppo_kl_coef'] = rl_config.ppo_kl_coef
    elif grpo_loss_type == 'dis':
        # DIS's IS-weight stop-gradient switch; the trust interval is the shared epsilon/epsilon_high
        # forwarded above (an unset epsilon_high keeps DISLoss's wide 5.0 upper bound).
        kwargs['detach_importance_weight'] = rl_config.dis_detach_importance_weight
    # 'gpg' (pure REINFORCE, -logp*adv) and 'geo_mean' (sequence geometric mean) read no extra knobs
    # beyond the shared epsilon/epsilon_high/beta forwarded above, so they need no variant branch.

    # Advanced on-policy controls: twinkle GRPOLoss constructor knobs, forwarded for every GRPO
    # variant. Each defaults to "off"; twinkle owns the numerics and the variant guard.
    kwargs['loss_type'] = grpo_loss_type
    importance_sampling_level = rl_config.importance_sampling_level
    if grpo_loss_type == 'gspo' and importance_sampling_level == 'token':
        # GSPO is sequence-level IS by definition; promote an otherwise-default 'token' when another
        # control turns the configured pipeline on; an explicit 'sequence'/'sequence_token' stands.
        importance_sampling_level = 'sequence'
    kwargs['importance_sampling_level'] = importance_sampling_level
    kwargs['delta'] = rl_config.delta
    kwargs['top_entropy_quantile'] = rl_config.top_entropy_quantile
    kwargs['log_entropy'] = rl_config.log_entropy
    kwargs['overlong_filter'] = rl_config.overlong_filter
    kwargs['rollout_importance_sampling_mode'] = rl_config.rollout_importance_sampling_mode
    kwargs['rollout_importance_sampling_threshold'] = rl_config.rollout_importance_sampling_threshold
    kwargs['log_rollout_offpolicy_metrics'] = rl_config.log_rollout_offpolicy_metrics
    kwargs['off_policy_sequence_mask_delta'] = rl_config.off_policy_sequence_mask_delta
    if rl_config.score_centering:
        kwargs['score_centering'] = True
        kwargs['score_centering_top_k'] = rl_config.score_centering_top_k
    kwargs['fipo_decay_rate'] = rl_config.fipo_decay_rate
    kwargs['fipo_clip_range'] = rl_config.fipo_clip_range
    kwargs['fipo_clip_high_only'] = rl_config.fipo_clip_high_only
    kwargs['fipo_safety_threshold'] = rl_config.fipo_safety_threshold
    # SDAR slices the rollout batch and reads logits/logps around the policy loss. CHORD uses a
    # separate keyed cross-entropy loss and therefore does not alter GRPOLoss construction.
    kwargs['sdar_loss_coef'] = rl_config.sdar_loss_coef
    kwargs['sdar_gate_beta'] = rl_config.sdar_gate_beta

    if rl_config.enable_sampling_replay:
        # The base GRPOLoss validates beta==0 / entropy_coef==0 and switches its __call__ to require
        # the forward-replayed logps; the model forward reads the flag off this same loss instance.
        kwargs['enable_sampling_replay'] = True
    return kwargs


def _preference_loss_kwargs(rl_type: str, rl_config: 'RLConfig') -> Dict[str, Any]:
    """kwargs for the preference / pairwise losses (dpo/kto/simpo/cpo/orpo/rm)."""
    beta = rl_config.beta
    kwargs: Dict[str, Any] = {}
    # dpo/kto/simpo/cpo take beta straight through; orpo folds it into lambda_orpo and rm has none.
    if beta is not None and rl_type in ('dpo', 'kto', 'simpo', 'cpo'):
        kwargs['beta'] = beta
    if rl_type == 'kto':
        # KTO is the UNPAIRED objective (single completion + binary label, anchored on the detached
        # z_KL): reads beta and the two imbalance-correcting weights only, no reference_free form.
        kwargs['desirable_weight'] = rl_config.desirable_weight
        kwargs['undesirable_weight'] = rl_config.undesirable_weight
    elif rl_type == 'dpo':
        # DPOLoss takes a single variant OR a list combined as a weighted sum (MPO), so forward the
        # whole list; twinkle validates every item and the loss_weights alignment.
        kwargs['loss_type'] = rl_config.loss_type or ['sigmoid']
        kwargs['label_smoothing'] = rl_config.label_smoothing
        # DPO-family knobs the twinkle DPOLoss reads: the DiscoPOP gate temperature, the f-divergence
        # that reshapes the preference margin plus its alpha coefficient.
        kwargs['discopop_tau'] = rl_config.discopop_tau
        kwargs['f_divergence_type'] = rl_config.f_divergence_type
        kwargs['f_alpha_divergence_coef'] = rl_config.f_alpha_divergence_coef
        # ld_alpha (length-desensitization) and loss_weights (MPO) default to None; forward only when
        # set so twinkle's own defaults stand rather than being overwritten with None.
        if rl_config.ld_alpha is not None:
            kwargs['ld_alpha'] = rl_config.ld_alpha
        if rl_config.loss_weights is not None:
            kwargs['loss_weights'] = rl_config.loss_weights
        # ``reference_free`` is wired together with run_dpo._build_reference returning None;
        # ``rpo_alpha`` (RPO's NLL weight on the chosen response) maps onto twinkle's ``sft_weight``.
        kwargs['reference_free'] = rl_config.reference_free
        if rl_config.rpo_alpha:
            kwargs['sft_weight'] = rl_config.rpo_alpha
    elif rl_type == 'simpo':
        kwargs['gamma'] = rl_config.simpo_gamma
        # cpo_alpha > 0 means CPO-SimPO (SimPO + chosen-side NLL), which is legacy's default (1.0).
        # twinkle SimPOLoss takes the same bc_coef weight CPOLoss uses, so the default configs match.
        kwargs['bc_coef'] = rl_config.cpo_alpha
    elif rl_type == 'cpo':
        # twinkle CPOLoss names the behaviour-cloning weight bc_coef; dev keeps legacy's cpo_alpha.
        kwargs['bc_coef'] = rl_config.cpo_alpha
    elif rl_type == 'orpo' and beta is not None:
        # ORPO has no reference model and no beta: its single weight is lambda_orpo, which legacy/TRL
        # carry in the beta slot -- so the derived beta maps onto lambda_orpo here.
        kwargs['lambda_orpo'] = beta
    elif rl_type == 'rm' and rl_config.center_rewards_coefficient is not None:
        kwargs['center_rewards_coefficient'] = rl_config.center_rewards_coefficient
    return kwargs
