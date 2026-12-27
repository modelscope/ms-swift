# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

from twinkle.processor.tasks import get_task_spec
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional

from swift.dev.recipe.configs import RecipeConfigs
from swift.dev.recipe.offline import build_offline_objects
from swift.dev.recipe.supervised import run_supervised
from swift.dev.utils.logger import get_logger

if TYPE_CHECKING:
    from swift.dev.config import (CheckpointConfig, DatasetConfig, DistributedConfig, LoggingConfig, MegatronConfig,
                                  ModelConfig, MoEConfig, QuantizeConfig, TemplateConfig, TrainConfig, TunerConfig)

logger = get_logger()

#: twinkle's task name; selects the embedding pooling patch inside forward.
EMBEDDING_TASK = 'embedding'
#: twinkle's task name; the head produces logits, so forward installs no patch.
SEQ_CLS_TASK = 'seq_cls'
#: task_types the reranker recipe accepts; each threads to twinkle's forward as-is.
RERANKER_TASK_TYPES = ('reranker', 'generative_reranker')
DECISION_TASK = 'decision'


def _require_task_type(recipe: str, model_config: 'ModelConfig', task: str) -> None:
    resolved = model_config.task_type or task
    if resolved != task:
        raise ValueError(f'{recipe} requires ModelConfig.task_type={task!r}, got {resolved!r}.')
    model_config.task_type = resolved


def _supervised_micro_kwargs(task: str) -> Callable[..., Dict[str, Any]]:
    """The forward-kwargs factory the training loop and the val-loss eval share.

    Passes ``inputs`` plus the forward ``task``; ``micro_batch_size=None`` submits the whole unit
    as one forward, whether a task needs that is read from twinkle's task registry
    (``TaskSpec.micro_batchable``).
    """

    def micro_step_kwargs(unit, *, micro_batch_size: Optional[int]):
        kwargs = {'inputs': unit, 'task': task, 'gradient_accumulation_steps': 1}
        if micro_batch_size is not None and get_task_spec(task).micro_batchable:
            kwargs['micro_batch_size'] = micro_batch_size
        return kwargs

    return micro_step_kwargs


def _sft_loss_type(model_config: 'ModelConfig', train_config: 'TrainConfig') -> str:
    """``--loss``; else the loss the family requires; else the text default."""
    from swift.dev.loss import liger_fused_ce_enabled
    from swift.dev.model.loader.base import get_model_loader, match_model_type

    model_type = model_config.model_type or match_model_type(model_config.model)
    required = getattr(get_model_loader(model_type), 'loss_type', None) if model_type else None
    if required is None:
        return train_config.loss or 'cross_entropy'
    if train_config.loss not in (None, required):
        raise ValueError(f'--loss {train_config.loss!r} is not supported by model_type {model_type!r}: the '
                         f'family requires the {required!r} loss.')
    if liger_fused_ce_enabled(train_config):
        raise ValueError(f'model_type {model_type!r} requires the {required!r} loss; the fused '
                         'linear cross-entropy does not apply to it.')
    return required


def run_sft(
    model_config: 'ModelConfig',
    template_config: 'TemplateConfig',
    dataset_config: 'DatasetConfig',
    train_config: 'TrainConfig',
    distributed_config: 'DistributedConfig',
    checkpoint_config: 'CheckpointConfig',
    tuner_config: Optional['TunerConfig'] = None,
    logging_config: Optional['LoggingConfig'] = None,
    quantize_config: Optional['QuantizeConfig'] = None,
    megatron_config: Optional['MegatronConfig'] = None,
    moe_config: Optional['MoEConfig'] = None,
    *,
    output_dir: str = 'output',
    _save_final: bool = True,
) -> List[dict]:
    """Assemble and run causal-LM SFT from atomic Configs; returns the loss/grad_norm history.

    ``_save_final`` (internal) skips the final checkpoint for the loss-trajectory-only test path.
    """
    from swift.dev.loss import configure_loss, liger_fused_ce_enabled

    # Liger's fused-linear-CE is a loss choice, nothing more: the loss declares ``fused_lm_head``
    # and twinkle's forward skips the lm_head GEMM whenever that loss is the only logits consumer.
    fused_ce = liger_fused_ce_enabled(train_config)
    loss_type = _sft_loss_type(model_config, train_config)

    def sft_loss(model) -> None:
        configure_loss(
            model,
            loss_type=loss_type,
            enable_channel_loss=train_config.enable_channel_loss,
            dft=train_config.enable_dft_loss,
            fused_linear_cross_entropy=fused_ce,
            label_smoothing=train_config.label_smoothing_factor,
        )

    configs = RecipeConfigs(
        model=model_config,
        template=template_config,
        dataset=dataset_config,
        train=train_config,
        distributed=distributed_config,
        checkpoint=checkpoint_config,
        tuner=tuner_config,
        logging=logging_config,
        quantize=quantize_config,
        megatron=megatron_config,
        moe=moe_config,
    )
    cluster = build_offline_objects(configs, recipe='run_sft', configure_loss=sft_loss, output_dir=output_dir)
    return run_supervised(
        cluster,
        configs,
        micro_step_fn=_supervised_micro_kwargs(cluster.forward_task),
        output_dir=output_dir,
        _save_final=_save_final,
    )


def run_pt(
    model_config: 'ModelConfig',
    template_config: 'TemplateConfig',
    dataset_config: 'DatasetConfig',
    train_config: 'TrainConfig',
    distributed_config: 'DistributedConfig',
    checkpoint_config: 'CheckpointConfig',
    tuner_config: Optional['TunerConfig'] = None,
    logging_config: Optional['LoggingConfig'] = None,
    quantize_config: Optional['QuantizeConfig'] = None,
    megatron_config: Optional['MegatronConfig'] = None,
    moe_config: Optional['MoEConfig'] = None,
    *,
    output_dir: str = 'output',
    _save_final: bool = True,
) -> List[dict]:
    """Run causal-LM pretraining while enforcing the non-chat loss contract (a tightened run_sft)."""
    if model_config.task_type not in (None, 'causal_lm'):
        raise ValueError(f'PT requires task_type="causal_lm", got {model_config.task_type!r}.')
    if template_config.use_chat_template not in (None, False):
        raise ValueError('PT requires use_chat_template=false.')
    if template_config.loss_scale not in ('default', 'all'):
        raise ValueError('PT requires loss_scale="all".')
    model_config.task_type = 'causal_lm'
    template_config.use_chat_template = False
    template_config.loss_scale = 'all'
    return run_sft(
        model_config,
        template_config,
        dataset_config,
        train_config,
        distributed_config,
        checkpoint_config,
        tuner_config,
        logging_config,
        quantize_config,
        megatron_config,
        moe_config,
        output_dir=output_dir,
        _save_final=_save_final,
    )


def run_embedding(
    model_config: 'ModelConfig',
    template_config: 'TemplateConfig',
    dataset_config: 'DatasetConfig',
    train_config: 'TrainConfig',
    distributed_config: 'DistributedConfig',
    checkpoint_config: 'CheckpointConfig',
    tuner_config: Optional['TunerConfig'] = None,
    logging_config: Optional['LoggingConfig'] = None,
    quantize_config: Optional['QuantizeConfig'] = None,
    *,
    megatron_config: Optional['MegatronConfig'] = None,
    moe_config: Optional['MoEConfig'] = None,
    output_dir: str = 'output',
    _save_final: bool = True,
) -> List[dict]:
    """Assemble and run embedding training from atomic Configs; returns the loss/grad_norm history.

    The loss is chosen by ``TrainConfig.loss`` (default 'infonce') and Matryoshka aggregation by
    ``TrainConfig.mrl_dims``. ``_save_final`` has the same test-oriented meaning.
    """
    from swift.dev.loss import configure_embedding_loss, configure_embedding_metric

    def embedding_loss(model) -> None:
        # Runs on Megatron too: its scheduler pools the last stage's output and calls loss_instance
        # explicitly, with process_group bound to the DP group so the in-batch all-gather is safe.
        configure_embedding_loss(model, loss_type=train_config.loss or 'infonce', mrl_dims=train_config.mrl_dims)

    _require_task_type('run_embedding', model_config, EMBEDDING_TASK)
    configs = RecipeConfigs(
        model=model_config,
        template=template_config,
        dataset=dataset_config,
        train=train_config,
        distributed=distributed_config,
        checkpoint=checkpoint_config,
        tuner=tuner_config,
        logging=logging_config,
        quantize=quantize_config,
        megatron=megatron_config,
        moe=moe_config,
    )
    cluster = build_offline_objects(
        configs,
        recipe='run_embedding',
        configure_loss=embedding_loss,
        configure_metric=configure_embedding_metric,
        output_dir=output_dir,
    )
    return run_supervised(
        cluster,
        configs,
        micro_step_fn=_supervised_micro_kwargs(cluster.forward_task),
        output_dir=output_dir,
        _save_final=_save_final,
    )


def run_reranker(
    model_config: 'ModelConfig',
    template_config: 'TemplateConfig',
    dataset_config: 'DatasetConfig',
    train_config: 'TrainConfig',
    distributed_config: 'DistributedConfig',
    checkpoint_config: 'CheckpointConfig',
    tuner_config: Optional['TunerConfig'] = None,
    logging_config: Optional['LoggingConfig'] = None,
    quantize_config: Optional['QuantizeConfig'] = None,
    *,
    megatron_config: Optional['MegatronConfig'] = None,
    moe_config: Optional['MoEConfig'] = None,
    output_dir: str = 'output',
    _save_final: bool = True,
) -> List[dict]:
    """Assemble and run reranker training from atomic Configs; returns the loss/grad_norm history.

    Serves both ``reranker`` (num_labels=1 seq_cls head) and ``generative_reranker`` (CausalLM
    scored via the vocab head); the resolved task_type routes the template and the model head.
    """
    from swift.dev.loss import configure_reranker_loss

    task_type = model_config.task_type or 'reranker'
    if task_type not in RERANKER_TASK_TYPES:
        raise ValueError(
            f'run_reranker requires ModelConfig.task_type in {list(RERANKER_TASK_TYPES)} (or None), got {task_type!r}.')

    def reranker_loss(model) -> None:
        # Runs on Megatron too: under task='reranker' the Megatron scheduler reduces the per-token
        # head output to the last valid token and calls loss_instance explicitly.
        configure_reranker_loss(model, loss_type=train_config.loss or 'pointwise_reranker')

    model_config.task_type = task_type
    configs = RecipeConfigs(
        model=model_config,
        template=template_config,
        dataset=dataset_config,
        train=train_config,
        distributed=distributed_config,
        checkpoint=checkpoint_config,
        tuner=tuner_config,
        logging=logging_config,
        quantize=quantize_config,
        megatron=megatron_config,
        moe=moe_config,
    )
    cluster = build_offline_objects(configs, recipe='run_reranker', configure_loss=reranker_loss, output_dir=output_dir)
    return run_supervised(
        cluster,
        configs,
        micro_step_fn=_supervised_micro_kwargs(cluster.forward_task),
        output_dir=output_dir,
        _save_final=_save_final,
    )


def run_seq_cls(
    model_config: 'ModelConfig',
    template_config: 'TemplateConfig',
    dataset_config: 'DatasetConfig',
    train_config: 'TrainConfig',
    distributed_config: 'DistributedConfig',
    checkpoint_config: 'CheckpointConfig',
    tuner_config: Optional['TunerConfig'] = None,
    logging_config: Optional['LoggingConfig'] = None,
    quantize_config: Optional['QuantizeConfig'] = None,
    *,
    megatron_config: Optional['MegatronConfig'] = None,
    moe_config: Optional['MoEConfig'] = None,
    output_dir: str = 'output',
    _save_final: bool = True,
) -> List[dict]:
    """Assemble and run seq_cls training from atomic Configs; returns the loss/grad_norm history.

    ``ModelConfig.problem_type`` is REQUIRED -- it selects the training objective (regression -> MSE,
    single_label -> CE, multi_label -> BCE) and is not inferred; ``num_labels`` sizes the head.
    """
    from swift.dev.loss import configure_seq_cls_loss

    problem_type = model_config.problem_type
    if problem_type is None:
        raise ValueError('run_seq_cls requires ModelConfig.problem_type '
                         '(regression / single_label_classification / multi_label_classification).')
    num_labels = model_config.num_labels
    if num_labels is None:
        raise ValueError('run_seq_cls requires ModelConfig.num_labels.')

    def seq_cls_loss(model) -> None:
        # Runs on Megatron too: under task='seq_cls' the Megatron scheduler pools the last stage's
        # per-token head output to the last valid token and calls loss_instance explicitly.
        configure_seq_cls_loss(model, problem_type=problem_type, num_labels=num_labels)

    _require_task_type('run_seq_cls', model_config, SEQ_CLS_TASK)
    configs = RecipeConfigs(
        model=model_config,
        template=template_config,
        dataset=dataset_config,
        train=train_config,
        distributed=distributed_config,
        checkpoint=checkpoint_config,
        tuner=tuner_config,
        logging=logging_config,
        quantize=quantize_config,
        megatron=megatron_config,
        moe=moe_config,
    )
    cluster = build_offline_objects(configs, recipe='run_seq_cls', configure_loss=seq_cls_loss, output_dir=output_dir)
    return run_supervised(
        cluster,
        configs,
        micro_step_fn=_supervised_micro_kwargs(cluster.forward_task),
        output_dir=output_dir,
        _save_final=_save_final,
    )


#: task_types the decision recipe accepts: the typed-decision System-1 scoring task rides a
#: ``scoring_head``-patched backbone; the per-family templates pick the exact layout.
def run_decision(
    model_config: 'ModelConfig',
    template_config: 'TemplateConfig',
    dataset_config: 'DatasetConfig',
    train_config: 'TrainConfig',
    distributed_config: 'DistributedConfig',
    checkpoint_config: 'CheckpointConfig',
    tuner_config: Optional['TunerConfig'] = None,
    logging_config: Optional['LoggingConfig'] = None,
    quantize_config: Optional['QuantizeConfig'] = None,
    *,
    megatron_config=None,
    moe_config=None,
    output_dir: str = 'output',
    _save_final: bool = True,
) -> List[dict]:
    """Assemble and run decision (System-1 scoring) training from atomic Configs.

    The loss is chosen by ``TrainConfig.loss`` (default 'scoring'; 'distill_rps'/'smooth_brier'/
    'ce_rps' add calibration terms). Every checkpoint persists the head beside the adapter/model
    weights.
    """
    from swift.dev.loss import configure_decision_loss, configure_decision_metric

    # No twinkle patching needed here: 'decision' is a first-class forward task in twinkle's
    # task registry (twinkle.processor.tasks), so every worker process resolves it natively.

    # task_type='decision' defaults the temperature-calibration and head-checkpoint callbacks on;
    # both no-op unless the recipe binds them after assembly.
    callbacks = list(train_config.callbacks or [])
    for name in ('temperature_calibration', 'decision_checkpoint'):
        if name not in callbacks:
            callbacks.append(name)
    train_config.callbacks = callbacks

    def decision_loss(model) -> None:
        # Head re-activation after a peft wrap is owned by the backends (spec.reactivate in
        # both _patch_adapter tails); the recipe only configures the loss here.
        configure_decision_loss(model, loss_type=train_config.loss or 'scoring')

    _require_task_type('run_decision', model_config, DECISION_TASK)
    configs = RecipeConfigs(
        model=model_config,
        template=template_config,
        dataset=dataset_config,
        train=train_config,
        distributed=distributed_config,
        checkpoint=checkpoint_config,
        tuner=tuner_config,
        logging=logging_config,
        quantize=quantize_config,
        megatron=megatron_config,
        moe=moe_config,
    )
    cluster = build_offline_objects(
        configs,
        recipe='run_decision',
        configure_loss=decision_loss,
        configure_metric=configure_decision_metric,
        output_dir=output_dir,
    )
    micro_step_fn = _supervised_micro_kwargs(cluster.forward_task)

    def wire(handler) -> None:
        _bind_temperature_calibration(handler, cluster.template, cluster.model, cluster.eval_dataloader, micro_step_fn,
                                      train_config.eval_iters)
        # Meta-only: the head WEIGHTS ride the unified checkpoint (adapter modules_to_save keys for a
        # LoRA run, model state_dict for full finetune) via twinkle's save; the callback persists only
        # the scoring_head.json constructor/calibration metadata beside them.
        _bind_decision_checkpoint(handler, cluster.model, save_weights=False)

    return run_supervised(
        cluster,
        configs,
        micro_step_fn=micro_step_fn,
        output_dir=output_dir,
        _save_final=_save_final,
        wire_callbacks=wire,
    )


def _bind_temperature_calibration(handler, template, model, eval_dataloader, micro_step_fn, eval_iters: int) -> None:
    """Bind the decision temperature-calibration callbacks after the loop is assembled"""
    from swift.dev.callback import TemperatureCalibrationCallback

    targets = [cb for cb in handler.callbacks if isinstance(cb, TemperatureCalibrationCallback)]
    if not targets or eval_dataloader is None:
        return

    def eval_batches():
        try:
            for index, batch in enumerate(eval_dataloader):
                if eval_iters > 0 and index >= eval_iters:
                    break
                # Decision-only callback: whole-batch forward_only -- readout tasks cannot be
                # split at sample level, so len(batch) micro-batching would trip the readout guard.
                outputs = model.forward_only(**micro_step_fn(batch, micro_batch_size=None), return_logits=True)
                flat_batch = [row for item in batch for row in (item if isinstance(item, (list, tuple)) else [item])]
                rows = [{k: v for k, v in feat.items() if v is not None} for feat in flat_batch]
                inputs = template.finalize_batch(template.collate_media([template.pop_media(r) for r in rows]))
                yield inputs, outputs
        finally:
            try:
                model.calculate_metric(is_training=False)
            except NotImplementedError:
                pass

    for callback in targets:
        callback.bind(model, eval_batches)


def _bind_decision_checkpoint(handler, model, save_weights: bool) -> None:
    """Bind the decision head-checkpoint callback to the model, with the adapter/full choice fixed"""
    from swift.dev.callback import DecisionCheckpointCallback

    for callback in handler.callbacks:
        if isinstance(callback, DecisionCheckpointCallback):
            callback.bind(model, save_weights=save_weights)
