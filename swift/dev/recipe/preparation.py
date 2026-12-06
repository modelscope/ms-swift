# Copyright (c) ModelScope Contributors. All rights reserved.
"""Shared preparation stages over the existing builders and model handles."""

from __future__ import annotations
from typing import TYPE_CHECKING, Callable, Optional

from swift.dev.config.adapter_config import has_adapter

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase, ProcessorMixin
    from twinkle import DeviceMesh

    from swift.dev.builder.remote import RemoteModel
    from swift.dev.config import (
        ModelConfig,
    )
    from swift.dev.model import TrainableModel
    from swift.dev.recipe.configs import RecipeConfigs
    from swift.dev.template import Template

    TrainingModel = TrainableModel | RemoteModel
    ModelProcessor = PreTrainedTokenizerBase | ProcessorMixin


def prepare_template(
    configs: RecipeConfigs,
    *,
    task_type: Optional[str],
    output_dir: str,
    mode: Optional[str] = None,
) -> tuple[ModelProcessor, Template]:
    """Load the encoding side once and persist the run's resolved template metadata."""
    from swift.dev.builder import build_template, load_model_processor
    from swift.dev.recipe.utils import write_ckpt_args_json

    _, processor = load_model_processor(configs.model)
    template = build_template(configs.template, processor, **({"task_type": task_type} if task_type else {}))
    if mode is not None:
        template.set_mode(mode)
    write_ckpt_args_json(
        output_dir,
        processor,
        configs.model,
        configs.template,
        configs.tuner,
        configs.quantize,
        dataset_config=configs.dataset,
        task_type=task_type,
    )
    return processor, template


def actor_storage_dtype(
    parameter_dtype: Optional[str], tuner_config, rl_config
) -> Optional[str]:
    """The dtype the online actor's parameters are STORED in, for ``build_model(torch_dtype=...)``.

    The training strategy upcasts only the parameters that require grad to a float32 master weight, so
    a frozen base under an adapter gains nothing from float32 storage and merely doubles its footprint.
    An UNNAMED ``RLConfig.actor_param_dtype`` therefore stores that base in the compute dtype
    (``ModelConfig.torch_dtype``, handed over as None here); a full-parameter policy keeps the float32
    storage, and a named ``--actor_param_dtype`` always wins.
    """
    if parameter_dtype != "float32" or rl_config is None or not has_adapter(tuner_config):
        return parameter_dtype
    if "actor_param_dtype" in getattr(rl_config, "_explicit_fields", ()):
        return parameter_dtype
    return None


def prepare_training_model(
    configs: RecipeConfigs,
    template: Template,
    *,
    num_training_steps: int,
    configure_loss: Callable[[TrainingModel], None],
    configure_metric: Optional[Callable[[TrainingModel], None]] = None,
    device_mesh: Optional[DeviceMesh] = None,
    build_config: Optional[ModelConfig] = None,
    parameter_dtype: Optional[str] = None,
) -> TrainingModel:
    """Prepare parameters and loss before the optimizer; metrics attach after it."""
    from swift.dev.builder import apply_full_param_freeze, build_model
    from swift.dev.builder.adapter import apply_tuner
    from swift.dev.builder.optimizer import configure_optimizer
    from swift.dev.builder.remote import configure_remote_processor
    from swift.dev.processor import InputProcessor, input_processor_kwargs
    from swift.dev.config import TunerConfig

    model_config, template_config = configs.model, configs.template
    train_config, distributed_config, tuner_config = configs.train, configs.distributed, configs.tuner
    remote = distributed_config.mode == "remote"
    build_config = model_config if build_config is None else build_config
    enable_router_replay = configs.rl is not None and configs.rl.router_replay_mode != "disabled"
    parameter_dtype = actor_storage_dtype(parameter_dtype, tuner_config, configs.rl)
    # Full-parameter training reads the tower-freeze knobs off a full TunerConfig. The CLI folds a
    # default full config to None (select_tuner), so the same default is rebuilt here and every
    # full-path consumer below reads one config: the FSDP tower exclusion, the freeze, the dummy-image
    # switch. An adapter config is passed through untouched.
    full_tuner = tuner_config if tuner_config is not None else TunerConfig(tuner="full")
    model = build_model(
        build_config,
        distributed_config,
        train_config,
        full_tuner,
        device_mesh=device_mesh,
        quantize_config=configs.quantize,
        megatron_config=configs.megatron,
        moe_config=configs.moe,
        **({"torch_dtype": parameter_dtype} if parameter_dtype is not None else {}),
        **({"enable_router_replay": True} if enable_router_replay else {}),
    )
    if has_adapter(tuner_config):
        apply_tuner(
            model,
            tuner_config,
            gradient_accumulation_steps=1,
            task_type=template.task_type,
            **(
                {"model_config": model_config}
                if remote
                or configs.rl is None
                or configs.rl.rl_type not in ("dpo", "kto", "cpo", "orpo", "simpo", "rm")
                else {}
            ),
        )
    else:
        # Full-parameter training consumes freeze_llm / freeze_vit / freeze_aligner too (legacy
        # _init_multimodal_full): they are forwarded as freeze_towers and resolved against the
        # backend's OWN parameter names inside twinkle. The class defaults freeze vit + aligner.
        apply_full_param_freeze(model, train_config, full_tuner)
    if remote:
        configure_remote_processor(model, template_config, model_config, distributed_config)
    else:
        options = input_processor_kwargs(template, template_config, distributed_config, model_config)
        if configs.rl is None:
            from twinkle import Platform

            from swift.dev.processor import processor_cp_size

            # The dummy image keeps every rank's forward on the same modules while the towers are
            # sharded. Once the whole image path (towers and aligners) stays whole on every rank, a
            # text-only rank simply skips the tower and no dummy is injected.
            from swift.dev.builder.model import unsharded_multimodal_modules
            from swift.dev.model.loader import resolve_loader_cls

            model_loader = resolve_loader_cls(model_config.model_type, model_config.model)
            towers_whole = (
                full_tuner.freeze_vit and full_tuner.freeze_aligner
                and bool(unsharded_multimodal_modules(model_loader, full_tuner))
            )

            if (
                distributed_config.fsdp
                and distributed_config.backend != "megatron"
                and (distributed_config.nproc_per_node or Platform.get_world_size()) > 1
                and processor_cp_size(distributed_config) == 1
                and template.multimodal_graph_adapter is not None
                and not towers_whole
            ):
                options["uniform_multimodal_graph"] = True
        model.set_processor(InputProcessor, **options)
        model.set_template(template)
    configure_loss(model)
    configure_optimizer(
        model,
        train_config,
        num_training_steps=num_training_steps,
        distributed_config=distributed_config,
        tuner_config=tuner_config,
        plugin_config=None,
    )
    if configure_metric is not None:
        configure_metric(model)
    return model
