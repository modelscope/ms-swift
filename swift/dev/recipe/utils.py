# Copyright (c) ModelScope Contributors. All rights reserved.
# Shared recipe utilities: save / resume / step cadence (all families) + per-family assembly pieces.
from __future__ import annotations
import math
import os
import sys
from dataclasses import asdict, replace
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, List, NamedTuple, Optional, Sequence, Tuple

import json

from swift.dev.config.adapter_config import has_adapter
from swift.dev.utils.logger import get_logger
from swift.dev.utils.scoring import collect  # noqa: F401 -- the recipes import it from here

if TYPE_CHECKING:
    from twinkle import DeviceMesh
    from twinkle_agentic.async_rl import StreamingDriver
    from twinkle_agentic.async_rl.cluster_adapter import RLResourcePlan
    from twinkle_agentic.rollout import MultiTurnRollout

    from swift.dev.config import (
        CheckpointConfig,
        DatasetConfig,
        DistributedConfig,
        LoggingConfig,
        MegatronConfig,
        ModelConfig,
        MoEConfig,
        QuantizeConfig,
        RewardConfig,
        RLConfig,
        RolloutConfig,
        TemplateConfig,
        TrainConfig,
        TunerConfig,
    )
    from swift.dev.model import TrainableModel
    from swift.dev.recipe.configs import RecipeConfigs
    from swift.dev.recipe.online import RolloutSampler, WeightSync
    from swift.dev.recipe.resources import OnlineResources
    from swift.dev.recipe.preparation import TrainingModel
    from swift.dev.template import Template

logger = get_logger()


def close_driver_preserving_error(driver: StreamingDriver) -> Dict[str, Any]:
    """Return the driver's terminal statistics while preserving an in-flight training error."""
    primary_error = sys.exc_info()[0]
    try:
        return driver.close()
    except BaseException:
        if primary_error is None:
            raise
        logger.exception("Streaming driver close failed while preserving the original exception.")
        return {}


def finalize_rl_resources(
    state: StepState,
    *,
    model: Optional[TrainingModel] = None,
    sampler: Optional[RolloutSampler] = None,
    engine: Optional[WeightSync] = None,
    rollout: Optional[MultiTurnRollout] = None,
    remote_run: bool,
    auxiliary_closers: Sequence[tuple[str, int, Callable[[], None]]] = (),
    value_model: Optional[TrainingModel] = None,
    finish: Optional[Callable[[], None]] = None,
    driver: Optional[StreamingDriver] = None,
    companions: Sequence[Optional[WeightSync]] = (),
    recipe: str = "rl",
    resources: Optional["OnlineResources"] = None,
) -> None:
    """Teardown in fixed order; a cleanup error must not mask the in-flight training exception.

    ``resources`` is the family's resource bundle: it supplies the model / sampler / engine / rollout
    and the auxiliary closers (its ``owned()`` actors), so a hand-written loop passes one object.

    ``finish`` is the recipe's terminal metric record (it reads sys.exc_info() itself for the
    run status); it runs first so a later cleanup failure cannot skip it. On the success path a
    real teardown failure still surfaces; while a training exception is in flight it wins and
    cleanup errors stay logged.
    """
    from twinkle.perf import Perf

    if resources is not None:
        model, sampler, engine, rollout = resources.model, resources.sampler, resources.engine, resources.rollout
        auxiliary_closers = (*auxiliary_closers, *resources.closers())
    orig = sys.exc_info()
    errors = []

    def _guard(label, fn):
        try:
            fn()
        except BaseException as e:
            logger.warning("%s cleanup %s failed: %s", recipe, label, e, exc_info=True)
            errors.append(e)

    closed = set()

    def _close(label, resource):
        if isinstance(resource, (list, tuple)):
            for index, item in enumerate(resource):
                _close(f"{label}[{index}]", item)
            return
        if resource is None or id(resource) in closed:
            return
        close = getattr(resource, "close", None)
        if callable(close):
            closed.add(id(resource))
            _guard(f"{label}.close", close)

    if finish is not None:
        _guard("finish_metrics", finish)
    _close("driver", driver)
    _guard("Perf.shutdown", Perf.shutdown)
    _close("companions", companions)
    _close("engine", engine)
    _close("rollout", rollout)
    for label, identity, close in auxiliary_closers:
        if identity not in closed:
            closed.add(identity)
            _guard(f"{label}.close", close)
    _close("value_model", value_model)
    _close("model", model)
    # An HTTP sampler is server-owned; closing a training binding never stops that server.
    if not remote_run:
        _close("sampler", sampler)
    _guard("tracker.close", state.tracker.close)
    if orig[0] is None and errors:
        # Every failure was logged by _guard; the raise carries them ALL -- a plain
        # errors[0] would silently drop the rest of the teardown failures.
        raise BaseExceptionGroup(f"{recipe} teardown is incomplete", errors)


MODEL_GROUP = "model"
SAMPLER_GROUP = "sampler"
#: A separate frozen teacher (a GRPO RLSD/SDAR or a distillation teacher) is its own Ray DeviceGroup;
#: a disable_adapter / dynamic-self teacher reuses the policy actor and plans no group.
TEACHER_GROUP = "teacher"
#: A FULL-PARAMETER frozen reference is an independent weight copy: its own DeviceGroup. A LoRA /
#: disable_adapter reference reuses the policy's base and plans no group.
REF_GROUP = "ref"
#: The PPO critic is a second TRAINABLE model: its own optimizer state and gradients live beside the
#: policy's for the whole run, so it gets its own DeviceGroup instead of the policy's cards.
CRITIC_GROUP = "critic"


#: The console cadence when no LoggingConfig was supplied (legacy logging_steps=1: every step).
_FALLBACK_LOGGING_STEPS = 1


def rollout_metrics(
    *, prompt_lengths, response_lengths, timings, num_devices, wall_seconds, truncated=(), turns=()
):
    """Batch statistics as a pure function: twinkle's ThroughputMetric plus recipe-free extras."""
    from twinkle.metric import ThroughputMetric

    metric = ThroughputMetric()
    metric.accumulate(
        prompt_lengths=prompt_lengths, response_lengths=response_lengths, timings=timings, num_devices=num_devices
    )
    values = metric.calculate()
    values.update(
        {
            "perf/gpu_seconds": timings["step"] * num_devices,
            "observability/iteration_wall_seconds": wall_seconds,
            "observability/excluded_logging_seconds": max(0.0, wall_seconds - timings["step"]),
        }
    )
    if truncated:
        values["response/truncated_ratio"] = sum(truncated) / len(truncated)
    if turns and all(isinstance(turn, (int, float)) for turn in turns):
        values.update(
            {
                "rollout/assistant_turns/mean": sum(turns) / len(turns),
                "rollout/assistant_turns/min": min(turns),
                "rollout/assistant_turns/max": max(turns),
            }
        )
    return values


class SaveKnobs(NamedTuple):
    """One training run's checkpoint-writing settings (the dissolved CheckpointSaver half)."""

    output_dir: str
    no_save_optim: bool
    no_save_rng: bool
    safe_serialization: bool
    max_shard_size: str
    save_total_limit: Optional[int]
    #: Offloads the staged file I/O to a background writer; the final save is always synchronous.
    async_save: bool
    #: output_dir/initial_model for a base-modifying LoRA init (pissa ...), else None.
    initial_adapter_dir: Optional[str]
    #: Uploads one checkpoint to the hub (None when pushing is off); 'end' defers to the final.
    hub_pusher: Optional[Callable[..., None]]
    hub_strategy: str
    #: mode='remote': the server owns the checkpoint store (save returns a twinkle:// URI), so
    #: the local-dir branches (converted adapter, async writer) are off and the hub push uploads
    #: through the model handle. Derived from DistributedConfig.mode -- backend identity is read
    #: off the config, never the model.
    remote: bool = False


def build_save_knobs(
    checkpoint_config: Optional["CheckpointConfig"],
    dataset_config: Optional["DatasetConfig"],
    distributed_config: "DistributedConfig",
    tuner_config: Optional["TunerConfig"],
    *,
    output_dir: str,
) -> SaveKnobs:
    """Collect CheckpointConfig's writer knobs plus the derived adapter / hub faces into one bundle."""
    ckpt = checkpoint_config
    return SaveKnobs(
        output_dir=output_dir,
        no_save_optim=bool(ckpt and (ckpt.no_save_optim or ckpt.save_only_model)),
        no_save_rng=bool(ckpt and (ckpt.no_save_rng or ckpt.save_only_model)),
        safe_serialization=ckpt.safe_serialization if ckpt else True,
        max_shard_size=ckpt.max_shard_size if ckpt else "5GB",
        save_total_limit=ckpt.save_total_limit if ckpt else None,
        async_save=bool(ckpt and ckpt.async_save),
        initial_adapter_dir=initial_adapter_dir(tuner_config, distributed_config, output_dir),
        hub_pusher=build_hub_pusher(ckpt, dataset_config, distributed_config=distributed_config),
        hub_strategy=ckpt.hub_strategy if ckpt else "every_save",
        remote=distributed_config.mode == "remote",
    )


def is_main_process() -> bool:
    """True on the rank that owns single-instance side effects (the converted adapter, the hub push).

    Under torchrun every rank drives its own copy of the loop, so an unguarded push would run once
    per rank; under ray the loop runs only on the driver, where ``dist`` is not initialized.
    """
    import torch.distributed as dist

    return not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0


def initial_adapter_dir(
    tuner_config: Optional["TunerConfig"], distributed_config: "DistributedConfig", output_dir: str
) -> Optional[str]:
    """``output_dir/initial_model`` when a base-modifying LoRA init rewrites the base weight.

    A base-modifying init (pissa ...) makes every saved checkpoint need the initial-adapter snapshot
    plus a converted copy; a plain init needs neither, so the knob stays None.
    """
    from swift.dev.builder import is_megatron_backend
    from swift.dev.builder.adapter import is_base_modifying_init

    if not has_adapter(tuner_config) or not is_base_modifying_init(tuner_config.init_weights):
        return None
    if distributed_config.mode == "remote":
        # The client handle has no save_initial_adapter (the snapshot lives in the server's
        # store); a base-modifying init is refused at validate time rather than half-wired here.
        return None
    if is_megatron_backend(distributed_config):
        logger.warning(
            "base-modifying LoRA init %r on the megatron backend: checkpoint conversion "
            "(converted/default) is not wired there; only the raw adapter is saved.",
            tuner_config.init_weights,
        )
        return None
    return os.path.join(output_dir, "initial_model")


def snapshot_initial_adapter(model: Any, initial_adapter_dir: Optional[str]) -> None:
    """Snapshot a base-modifying LoRA init once, before any training step touches it.

    Idempotent: an existing snapshot (a resumed run already made one) is left as is, because the
    injection re-runs deterministically from the same base checkpoint but re-running it here would
    be a second, needless SVD pass. Main-process only: under torchrun every rank drives this path.
    """
    if initial_adapter_dir is None or not is_main_process():
        return
    from swift.dev.utils.storage import Storage

    # Probed on the dir's own medium (a local path or an oss:// / s3:// one); the model's
    # save_initial_adapter creates the dir and writes through to its medium.
    marker = os.path.join(initial_adapter_dir, "adapter_config.json")
    if Storage.from_url(marker).exists(marker):
        return
    model.save_initial_adapter(initial_adapter_dir)


def build_hub_pusher(
    checkpoint_config: Optional["CheckpointConfig"],
    dataset_config: Optional["DatasetConfig"],
    *,
    distributed_config: Optional["DistributedConfig"] = None,
) -> Optional[Callable[..., None]]:
    """A callable that uploads one checkpoint to the hub, or None when pushing is off.

    ``push(checkpoint_dir, model=None)``. A local directory goes through twinkle's
    ``HubOperation`` rather than ``TrainableModel.upload_to_hub``: the latter hardcodes
    ``private=True`` and never passes a revision, so it would silently ignore
    ``hub_private_repo`` / ``hub_revision``. A ``twinkle://`` checkpoint (mode='remote': the
    server owns the store and there is no local directory) is uploaded by the server through the
    model handle, once at the end of the run, which is always private and on master.
    ``hub_model_id`` may be empty only there: the server then names the repo after the caller's
    own namespace and the trained base. ``HubOperation`` dispatches ModelScope vs HF off the
    repo_id prefix (``hf://`` / ``ms://``).
    """
    cfg = checkpoint_config
    if cfg is None or not cfg.push_to_hub:
        return None
    remote = distributed_config is not None and distributed_config.mode == "remote"
    if not cfg.hub_model_id and not remote:
        raise ValueError(
            "CheckpointConfig.push_to_hub is set but hub_model_id is empty, so there is no "
            "target repo to upload to. Pass --hub_model_id <repo_id>."
        )
    from twinkle.hub import HubOperation

    token = dataset_config.hub_token if dataset_config is not None else None
    repo_id = cfg.hub_model_id
    private = cfg.hub_private_repo
    revision = cfg.hub_revision or "master"
    # hub_always_push blocks until each upload lands, for a run where a dropped push would go
    # unnoticed; off by default so uploads run on a background thread and do not stall training.
    async_upload = not cfg.hub_always_push

    def push(checkpoint_dir: str, model: Any = None) -> None:
        if checkpoint_dir.startswith("twinkle://"):
            # An empty id lets the server name the repo; without a token the server uses the
            # request's own credential.
            model.upload_to_hub(checkpoint_dir=checkpoint_dir, hub_model_id=repo_id or "", hub_token=token)
            return
        push_kwargs = dict(
            repo_id=repo_id,
            folder_path=checkpoint_dir,
            token=token,
            private=private,
            revision=revision,
            commit_message=f"Upload {os.path.basename(checkpoint_dir.rstrip('/'))} from swift.dev training",
        )
        if async_upload:
            HubOperation.async_push_to_hub(**push_kwargs)
        else:
            HubOperation.push_to_hub(**push_kwargs)

    return push


def write_ckpt_args_json(
    ckpt_dir: str,
    processor: Any,
    model_config: "ModelConfig",
    template_config: "TemplateConfig",
    tuner_config: Optional["TunerConfig"] = None,
    quantize_config: Optional["QuantizeConfig"] = None,
    dataset_config: Optional["DatasetConfig"] = None,
    *,
    task_type: Optional[str] = None,
) -> None:
    """Write the self-describing args.json ``swift infer`` reads back from the checkpoint.

    Legacy dumped the full argument dict; the read side (cli/parser.py) consumes only force-load
    keys (always applied), load keys (applied when the reader's value is empty) and --load_data_args
    fields. Those key sets live once in config/checkpoint_config.py and this writer iterates them,
    so a key the reader expects is written here the day it is declared. ``plugin_config`` is not
    threaded into the recipes (plugins load at the CLI layer), so ``external_plugins`` is the one
    read-side key this writer never emits.
    """
    import json
    import torch.distributed as dist

    # Master-only: the checkpoint dir exists on the master rank alone (twinkle's save_pretrained
    # guards on Platform.is_master()), so an unguarded open() elsewhere raised under multi-GPU DDP.
    if dist.is_available() and dist.is_initialized() and dist.get_rank() != 0:
        return

    from swift.dev.config.checkpoint_config import (
        CHECKPOINT_DATA_FIELDS,
        CHECKPOINT_FORCE_LOAD_FIELDS,
        CHECKPOINT_LOAD_FIELDS,
    )
    from swift.dev.utils.version import __version__ as swift_version

    model_meta = getattr(processor, "model_meta", None)
    configs = {
        "model_config": model_config,
        "quantize_config": quantize_config,
        # A full-parameter run (None or tuner='full') writes no tuner_config: exactly what a
        # full-parameter checkpoint must read back as, whichever surface spelled the setting.
        "tuner_config": tuner_config if has_adapter(tuner_config) else None,
        "template_config": template_config,
    }
    args: Dict[str, Any] = {
        # swift_version gates model_type loading in BaseArguments.load_args_from_ckpt
        # (model_type is only honored when swift_version >= 4.0.0.dev); must be present.
        "swift_version": swift_version,
    }
    # force-load keys: the reader applies these regardless of its current value.
    for config_name, names in CHECKPOINT_FORCE_LOAD_FIELDS.items():
        config = configs.get(config_name)
        if config is None:
            continue
        for entry in names:
            key, field_name = entry if isinstance(entry, tuple) else (entry, entry)
            value = getattr(config, field_name, None)
            if value is not None:
                args[key] = value
    # load keys: the reader applies these only when its own value is None/empty.
    for config_name, names in CHECKPOINT_LOAD_FIELDS.items():
        config = configs.get(config_name)
        if config is None:
            continue
        for name in names:
            value = getattr(config, name, None)
            if value is not None:
                args[name] = value
    # --load_data_args fields (restored onto the reader's DatasetConfig verbatim).
    if dataset_config is not None:
        for name in CHECKPOINT_DATA_FIELDS:
            value = getattr(dataset_config, name, None)
            if value is not None:
                args[name] = value
    # Resolved metadata and portable ids win over the CLI spellings captured above: the model id
    # re-resolves on any machine, and the template the run actually built (possibly the meta default
    # rather than the user's) is what reproduces this checkpoint.
    args["model"] = getattr(model_config, "_model_id_or_path", None) or model_config.model
    if getattr(model_meta, "model_type", None) is not None:
        args["model_type"] = model_meta.model_type
    args["template"] = template_config.template or getattr(model_meta, "template", None)
    args["task_type"] = model_config.task_type or task_type
    if "tuner_type" not in args:
        # tuner_config is absent exactly on full-parameter runs, whose checkpoints infer must read
        # back as full too (the reader force-loads tuner_type over its own default 'lora').
        args["tuner_type"] = "full"
    args = {key: value for key, value in args.items() if value is not None}
    # write_dir takes the local dir directly; an oss:// / s3:// ckpt_dir stages, uploads
    # and drops the staging copy, so run-level metadata reaches the store too.
    from swift.dev.utils.storage import write_dir

    with write_dir(ckpt_dir) as local:
        with open(os.path.join(local, "args.json"), "w", encoding="utf-8") as f:
            json.dump(args, f, ensure_ascii=False, indent=2)


#: Component-state keys of the online recipe, spelled as twinkle's own cookbook spells them, so a
#: checkpoint written by either side resumes on the other.
DRIVER_STATE_KEY = "streaming_driver"
MANAGER_STATE_KEY = "checkpoint_manager"


def streaming_driver_state(driver: Any, *, trained_rows: int = 0) -> Optional[dict]:
    """The driver's component state, or ``None`` when it cannot be read.

    ``collect='first'`` normally materializes the single worker's dict; once the driver is closed
    the dispatch hands back the raw per-worker list, and after an actor failure the call itself
    raises. A caller running inside a ``finally`` must not let that second error replace the
    training error, so the failure is reported, not raised.
    """
    try:
        state = driver.state_dict(trained_rows=trained_rows)
    except Exception:
        logger.exception("The streaming driver's state could not be read; it is left out of this checkpoint.")
        return None
    return state if isinstance(state, dict) else None


def rollout_component_states(driver: Any, engine: Any, *, trained_rows: int = 0,
                              final_driver_state: Optional[dict] = None) -> Dict[str, dict]:
    """What an online recipe saves beside the training state: the rollout's own resume state.

    ``StreamingDriver.state_dict`` holds the prompt stream as the driver sees it -- the dataloader
    cursor inside its actor, the rows drawn but not yet trained and the queries not yet handed
    out -- and the weight manager's logical version is saved with it (twinkle refuses to resume a
    driver state without it). The recipe's own client dataloader is never iterated (the driver
    runs a serialized copy), so it has no position of its own to save. ``final_driver_state`` is
    the snapshot taken before ``fit_rollout`` closed the driver. An engine without a
    ``state_dict`` (the remote weight sync) carries no version: then neither is saved.
    ``trained_rows`` is how many rows of the delivery being trained the checkpoint already covers
    (``RolloutGeometry.trained_rows``); the driver records it only while a delivery is unacknowledged.
    """
    manager_state = getattr(engine, "state_dict", None)
    if not callable(manager_state):
        return {}
    driver_state = final_driver_state if final_driver_state is not None else streaming_driver_state(driver, trained_rows=trained_rows)
    if driver_state is None:
        return {}
    return {DRIVER_STATE_KEY: driver_state, MANAGER_STATE_KEY: manager_state()}


def restore_rollout_state(
    component_states: Dict[str, dict], *, engine: Any, ignore_data_skip: bool = False
) -> Optional[dict]:
    """Restore the weight manager's version; return the driver state for ``fit_rollout`` to apply.

    The driver state is NOT applied here: ``StreamingDriver.load_state_dict`` re-submits every
    saved query as a fresh rollout, so it must run once the restored weights are published to the
    sampler. ``None`` for a fresh run, for ``ignore_data_skip``, or for a checkpoint written
    without it.
    """
    driver_state = component_states.get(DRIVER_STATE_KEY)
    if ignore_data_skip or driver_state is None:
        return None
    manager_state = component_states.get(MANAGER_STATE_KEY)
    if manager_state is None:
        raise ValueError(
            "the checkpoint holds a streaming-driver state but no weight-manager state; the two are "
            "saved together and the driver state alone cannot be resumed safely")
    engine.load_state_dict(manager_state)
    return driver_state


def save_training_step(
    model: Any,
    handler: Any,
    name: str,
    knobs: SaveKnobs,
    *,
    consumed_train_samples: int = 0,
    component_states: Optional[Dict[str, dict]] = None,
    is_final: bool = False,
    requantize_source: Optional[str] = None,
) -> str:
    """One training checkpoint: the twinkle-native write, the converted adapter, the hub push.

    ``consumed_train_samples`` / ``component_states`` carry the data position: the offline family
    reads them off its dataloader; an online recipe passes its step count plus what
    ``rollout_component_states`` returns.
    Returns the checkpoint dir (twinkle's save result is a deferred handle under ray, so the dir is
    the only portable return).
    """
    if knobs.remote:
        # The server owns the store: model.save returns a twinkle:// URI (the portable handle the
        # loop treats as "the checkpoint dir"), and the local-dir side effects below (converted
        # adapter, args.json copy) have no directory to act on; the hub push uploads that URI from
        # the server. save is synchronous on the client (_await_task blocks to the terminal
        # state), so no wait_async_saves either. No component state rides the call: SaveRequest has
        # no field for it. The cumulative consumed_train_samples counter DOES ride the call, and
        # resume rebuilds the client dataloader pass/offset from it (skip_consumed_samples); only
        # state beyond that counter is lost (announced below and at resume).
        if component_states:
            logger.warning(
                "remote save does not transmit component_states (SaveRequest has no field for them): "
                "the full dataloader state in %s is not stored server-side. Resume falls back to the "
                "transmitted consumed_train_samples counter (skip_consumed_samples); any position "
                "beyond that cumulative counter is NOT restored.",
                sorted(component_states),
            )
        response = model.save(
            name, save_optimizer=not knobs.no_save_optim, consumed_train_samples=consumed_train_samples
        )
        path = getattr(response, "twinkle_path", name)
        # The URI reaches the log on purpose: it is the resume handle, and its run-id segment is
        # what the webui executor parses to drive the server-side training-run APIs.
        logger.info(f"remote checkpoint saved: {path}")
        # The remote push waits for the upload to land (the server-side call blocks), so it runs
        # once, on the final checkpoint: the task ends with the LoRA already on the hub.
        if knobs.hub_pusher is not None and is_final and is_main_process():
            knobs.hub_pusher(path, model)
        return path

    component_states = dict(component_states or {})
    component_states["training"] = {"micro_step": handler.state.micro_step}
    save_training_checkpoint(
        model,
        name,
        output_dir=knobs.output_dir,
        consumed_train_samples=consumed_train_samples,
        component_states=component_states,
        no_save_optim=knobs.no_save_optim,
        no_save_rng=knobs.no_save_rng,
        safe_serialization=knobs.safe_serialization,
        max_shard_size=knobs.max_shard_size,
        save_total_limit=knobs.save_total_limit,
        # dev's CheckpointSaver gate: the final save is synchronous, every earlier one may hand its
        # file I/O to the background writer (async_save x save_total_limit is rejected upstream).
        async_save=knobs.async_save and not is_final,
        # A background writer may still be flushing shards; only the synchronous saves can
        # be re-quantized in place.
        requantize_source=requantize_source if (is_final or not knobs.async_save) else None,
    )
    from swift.dev.utils.storage import to_local

    ckpt_dir = os.path.join(knobs.output_dir, name)
    if knobs.initial_adapter_dir is not None and is_main_process():
        # The portable form of a base-modifying adapter: fold the init factor back out, so a
        # consumer merges the converted copy instead of the residual-base-only raw one.
        model.save_converted_adapter(os.path.join(ckpt_dir, "converted", "default"), knobs.initial_adapter_dir)
    handler.on_save(checkpoint_dir=ckpt_dir)
    # 'end' pushes only the final checkpoint; the push-on-save strategies push every one.
    if knobs.hub_pusher is not None and (knobs.hub_strategy != "end" or is_final) and is_main_process():
        handler.on_push_begin(checkpoint_dir=ckpt_dir)
        # The pusher takes a local directory: to_local passes locals through and reads a
        # remote checkpoint from its local cache.
        knobs.hub_pusher(to_local(ckpt_dir))
    return ckpt_dir


def _restore_training(
    model: Any,
    checkpoint_config: Optional["CheckpointConfig"],
    distributed_config: "DistributedConfig",
    megatron_config: Optional["MegatronConfig"],
    tuner_config: Optional["TunerConfig"],
) -> dict:
    """Restore the trainable model and return twinkle's training-progress state ({} when no resume).

    Weights / optimizer / scheduler / RNG are restored here; the caller then seeds its loop counters
    and the data position from the returned state. Full-parameter checkpoints always provide the
    model weights (build_model redirected the model id); a tuned run keeps the original base and
    reloads its adapter through the ``adapter_name`` path below.
    """
    from swift.dev.builder import is_megatron_backend
    from swift.dev.utils.storage import Storage

    path = checkpoint_config.resume_from_checkpoint if checkpoint_config is not None else None
    if not path:
        return {}
    resume_kwargs = {"resume_only_model": bool(checkpoint_config and checkpoint_config.resume_only_model)}
    if distributed_config.mode == "remote":
        # A twinkle:// URI names a checkpoint in the SERVER's store; the handle restores weights,
        # optimizer, scheduler and progress state in one call, so the local trainer_state.json
        # probe below (and the megatron kwargs) do not apply.
        if has_adapter(tuner_config):
            resume_kwargs["adapter_name"] = "default"
        return model.resume_from_checkpoint(path, **resume_kwargs)
    if checkpoint_config is not None and is_megatron_backend(distributed_config):
        resume_kwargs.update(
            no_load_optim=checkpoint_config.no_load_optim,
            no_load_rng=checkpoint_config.no_load_rng,
            data_parallel_random_init=bool(megatron_config and megatron_config.data_parallel_random_init),
        )
    adapter_name = "default" if has_adapter(tuner_config) else None
    if adapter_name is not None:
        resume_kwargs["adapter_name"] = adapter_name

    trainer_state_path = os.path.join(path, "trainer_state.json")
    # Probed on the checkpoint's own medium: a local isfile misreads every oss:// one.
    if not Storage.from_url(path).exists(trainer_state_path):
        if not resume_kwargs["resume_only_model"]:
            raise FileNotFoundError(
                f"{trainer_state_path} is missing, so this model-only checkpoint cannot resume "
                "optimizer, scheduler, RNG, or progress state. Set --resume_only_model true to start "
                "a new run from its weights, or resume from a checkpoint saved without "
                "--no_save_optim/--save_only_model."
            )
        # No trainer state means a new run at step 0: only the adapter weights need loading (the
        # full-parameter model was already constructed from ``path`` by build_model).
        if adapter_name:
            model.load(path, adapter_name=adapter_name)
        return {"cur_step": 0, "consumed_train_samples": 0}
    return model.resume_from_checkpoint(path, **resume_kwargs)


def training_progress(state: dict) -> Tuple[int, int]:
    """Read completed optimizer updates and an optional micro-batch statistic."""
    global_step = int(state.get("cur_step", 0))
    progress = state.get("component_states", {}).get("training", {})
    return global_step, int(progress.get("micro_step", 0))


def _seed_counters(state: dict, *, dataloader: Any, ignore_data_skip: bool) -> Tuple[int, int, int]:
    """Restore update/micro counters and the independent dataloader position."""
    global_step, micro_step = training_progress(state)
    component_states = state.get("component_states", {})
    if not ignore_data_skip and dataloader is not None:
        if "dataloader" in component_states:
            dataloader.load_state(component_states["dataloader"])
        else:
            # Remote resume: SaveRequest carries consumed_train_samples but NOT component_states, so
            # the full dataloader state never crossed the wire. The cumulative counter did, and
            # twinkle's DataLoader rebuilds the pass/offset from it (skip_consumed_samples). Without
            # this a remote resume replays data from row 0 while global_step continues, so the first
            # resumed step's loss does not connect with the uninterrupted run of the same config.
            consumed = int(state.get("consumed_train_samples", 0) or 0)
            skip = getattr(dataloader, "skip_consumed_samples", None)
            if consumed > 0 and skip is not None:
                skip(consumed)
    if ignore_data_skip or dataloader is None:
        return global_step, micro_step, 0
    get_state = getattr(dataloader, "get_state", None)
    start_epoch = int((get_state() if get_state is not None else {}).get("epoch", 0))
    return global_step, micro_step, start_epoch


class ResumeProgress(NamedTuple):
    global_step: int
    micro_step: int
    start_epoch: int
    #: The checkpoint's ``component_states`` (``{}`` for a fresh run): what a recipe hands back to
    #: its own components, e.g. the streaming driver's.
    component_states: Dict[str, dict]


def resume_training(
    model: Any,
    *,
    checkpoint_config: Optional["CheckpointConfig"],
    distributed_config: "DistributedConfig",
    megatron_config: Optional["MegatronConfig"],
    tuner_config: Optional["TunerConfig"],
    dataloader: Any = None,
    ignore_data_skip: bool = False,
) -> Tuple[int, int, int]:
    """Restore the trainable model, then seed the loop counters and the data position.

    Returns :class:`ResumeProgress`. The offline family passes its dataloader (its saved component
    state restores the read position); an online recipe reads ``component_states`` off the result
    to hand the streaming driver its own state back (``restore_rollout_state``).
    """
    state = _restore_training(model, checkpoint_config, distributed_config, megatron_config, tuner_config)
    if not state:
        return ResumeProgress(0, 0, 0, {})
    component_states = dict(state.get("component_states") or {})
    if (
        distributed_config.mode == "remote"
        and dataloader is not None
        and not ignore_data_skip
        and "dataloader" not in component_states
        and DRIVER_STATE_KEY not in component_states
        and not int(state.get("consumed_train_samples") or 0)
    ):
        consumed = int(state.get("consumed_train_samples", 0) or 0)
        if consumed > 0 and getattr(dataloader, "skip_consumed_samples", None) is not None:
            logger.info(
                "remote resume: component_states did not cross the wire at save (SaveRequest has no "
                "field for them); restoring the client dataloader position from the transmitted "
                f"consumed_train_samples={consumed} via skip_consumed_samples, so the data cursor "
                "continues where the checkpoint stopped instead of replaying from the beginning."
            )
        else:
            logger.warning(
                "remote resume restored weights/optimizer/step progress but NOT the client dataloader "
                "position: component_states did not cross the wire at save (SaveRequest has no field) "
                "and no usable consumed_train_samples counter came with it, so this run replays data "
                "from the beginning while global_step continues. The step counter and the data "
                "cursor are now out of sync."
            )
    global_step, micro_step, start_epoch = _seed_counters(state, dataloader=dataloader, ignore_data_skip=ignore_data_skip)
    return ResumeProgress(global_step, micro_step, start_epoch, component_states)


def _log_line(record: dict, loss: float) -> str:
    """The default console step line: loss plus grad_norm, lr, the MTP channel and any loss_* channels.

    ``lr`` is read from the TrainMetric key ``learning rate`` (a display string like '5.000000e-05'
    once the tracker has formatted it, or a float before that).
    """

    def _fmt(value, spec=".4f"):
        # A console head must never crash the training loop: coerce, fall back to the value as-is.
        try:
            return format(float(value), spec)
        except (TypeError, ValueError):
            return str(value)

    gn = record.get("grad_norm")
    # The tracker hands over the metric's own string; reformatting it with .4f rounded a small
    # nonzero norm (already printed in scientific notation by the metric) back to 0.0000.
    gn_str = f"  grad_norm={_fmt(gn, '.6g')}" if gn is not None else ""
    # TrainMetric names single-group lr 'learning rate' and multi-group 'learning rate(param group N)'
    # (LoRA runs have several optimizer groups); the head line shows the first group's lr.
    lr = record.get("learning rate")
    if lr is None:
        for key in sorted(record):
            if key.startswith("learning rate"):
                lr = record[key]
                break
    lr_str = f"  lr={_fmt(lr, '.6e')}" if lr is not None else ""
    mtp = record.get("mtp_loss")
    mtp_str = f"  mtp_loss={_fmt(mtp)}" if mtp is not None else ""
    channel_str = "".join(f"  {key}={_fmt(value)}" for key, value in record.items() if key.startswith("loss_"))
    # The legacy rollout_correction diagnostics, when the loop computed them: the signed KL is
    # the acceptance number for a freshly synced sampler (target < 1e-2).
    correction_str = "".join(
        f"  {label}={_fmt(record[key], '.3g')}"
        for label, key in (
            ("rollout_kl", "rollout_correction/kl"),
            ("rollout_k3_kl", "rollout_correction/k3_kl"),
            ("rollout_logp_absdiff", "rollout_correction/log_ppl_abs_diff"),
        )
        if isinstance(record.get(key), (int, float))
    )
    return f"step {record.get('step')}  loss={loss:.4f}{lr_str}{gn_str}{mtp_str}{channel_str}{correction_str}"


def _mtp_metrics(model: Any) -> Dict[str, float]:
    """Per-depth MTP loss (and acceptance rate, on megatron >= 0.19) for this step, or {}.

    Kept out of ``calculate_metric``: megatron accumulates the MTP loss in a module-level tracker of
    its own rather than through twinkle's Metric objects, and it must be drained each step or the
    reported value grows without bound. Absent on transformers and whenever MTP is off.
    """
    pop = getattr(model, "pop_mtp_metrics", None)
    if pop is None:
        return {}
    return {key: float(value) for key, value in (pop() or {}).items()}


class StepState:
    """The training loop's step cadence, shared by EVERY recipe family (online and offline).

    Owns the global/micro step counters, the per-step metric record (``model.calculate_metric`` +
    the megatron MTP drain, coerced to numeric scalars), the ``RunTracker`` write, the console line,
    the callback fan-out (``on_log`` per record), the CallbackState publication, and the step-end
    tail (the boundary save / eval cadence, ``on_step_end``, the transient control flags).
    """

    def __init__(
        self,
        model: TrainingModel,
        train_config: "TrainConfig",
        *,
        gradient_accumulation_steps: int,
        max_steps: int,
        max_grad_norm: float,
        logging_config: Optional["LoggingConfig"],
        output_dir: str,
        save_steps: Optional[int] = None,
        eval_steps: Optional[int] = None,
        eval_delay: int = 0,
        manual_gc: bool = False,
        manual_gc_steps: int = 0,
        empty_cache_steps: Optional[int] = None,
        extra_metrics_fn: Optional[Callable[[], Dict[str, Any]]] = None,
        log_formatter: Optional[Callable[[Dict[str, Any], float], str]] = None,
        padding_free: bool = False,
        dp_balance: bool = False,
        extra_metrics_granularity: str = "step",
    ):
        # The tracker initializes its reporters as a construction side effect (validation ran above).

        from swift.dev.callback import build_callbacks
        from swift.dev.callback.handler import CallbackHandler

        self.model = model
        self.dp_balance = dp_balance
        self.padding_free = padding_free
        self.ga = gradient_accumulation_steps
        self.max_steps = max_steps
        self.max_grad_norm = max_grad_norm
        self.save_steps = save_steps
        self.eval_steps = eval_steps
        self.eval_delay = int(eval_delay or 0)
        self.manual_gc = manual_gc
        self.manual_gc_steps = manual_gc_steps
        self.empty_cache_steps = empty_cache_steps
        self._logging_config = logging_config
        self._extra_metrics_fn = extra_metrics_fn
        self._extra_metrics_granularity = extra_metrics_granularity
        self._log_formatter = log_formatter
        self.global_step = 0
        self.micro_step = 0
        # The offline family advances these from its epoch loop / eval cadence; publish_state reads
        # them onto the shared CallbackState.
        self.epoch = 0
        self.best_metric: Optional[float] = None
        self.history: List[dict] = []
        self.stream_stats: Dict[str, Any] = {}
        # Run-level logs (metrics_raw / summary / metrics.jsonl, reporter dirs) are appended in
        # place, so an oss:// / s3:// output_dir keeps them on local disk; checkpoint callbacks
        # still get the real output_dir.
        from swift.dev.utils.storage import local_run_dir

        self._output_dir = local_run_dir(output_dir)
        if self._output_dir != output_dir:
            logger.info(f"Run logs for {output_dir} are written locally to {self._output_dir}.")
        self.tracker = RunTracker(logging_config, self._output_dir)
        self.handler = CallbackHandler(build_callbacks(train_config), output_dir=output_dir)

    def reached_max(self) -> bool:
        return self.max_steps > 0 and self.global_step >= self.max_steps

    def publish_state(self, *, loss: Optional[float] = None, metrics: Optional[dict] = None) -> None:
        """Publish the loop position onto the shared CallbackState before an event fires.

        ``loss`` / ``metrics`` are only overwritten when supplied, so a step event keeps the last
        training record while an eval event publishes its own.
        """
        state = self.handler.state
        state.global_step = self.global_step
        state.micro_step = self.micro_step
        state.epoch = self.epoch
        state.best_metric = self.best_metric
        if loss is not None:
            state.loss = loss
        if metrics is not None:
            state.metrics = metrics

    def record(self, *, extra_metrics: Optional[Dict[str, Any]] = None) -> dict:
        """Count one optimizer step: metrics, tracker write, console line, the on_log fan-out.

        Reads the NORMALIZED per-token loss (+ every algorithm metric) via the driver-callable
        ``model.calculate_metric`` (works for transformers + Ray-remote Megatron): the raw
        ``forward_backward`` loss under ``reduction='sum'`` is a token-sum, not comparable across
        steps. The periodic save / eval / ``on_step_end`` tail is :meth:`step_tail`'s, not this's.
        """

        from twinkle.perf import Perf

        self.global_step += 1
        collect_manual_gc(self.manual_gc, self.manual_gc_steps, self.global_step)
        collect_empty_cache(self.model, self.empty_cache_steps, self.global_step)
        # Tick every registered actor's profiler step counter once per optimizer step (non-blocking).
        Perf.advance_step()
        metrics = self.model.calculate_metric(is_training=True)
        loss = float(metrics["loss"]) if metrics.get("loss") is not None else float("nan")
        if self._logging_config is not None:
            due = self.tracker.should_log(self.global_step)
        else:
            due = self.global_step % _FALLBACK_LOGGING_STEPS == 0
        should_log = due or self.handler.control.should_log
        # twinkle.metric is the single source of every algorithm metric: merge the WHOLE component
        # output, coercing display strings to numbers but keeping the values that are genuinely
        # textual; ``loss`` is re-pinned as the normalized float.
        #
        # This used to be coerce_metric_scalars, which drops every non-numeric entry, and that
        # silently lost TrainMetric's 'total time elapse' and 'speed' -- they are formatted strings,
        # so no sft run persisted a per-step training speed at all, while the eval path (which keeps
        # non-numeric values verbatim) did persist eval_speed. The reporter routes non-numeric values
        # to attributes.non_numeric_values rather than to the numeric table, and the tracker's writer
        # path re-coerces with _coerce_scalar, so carrying them is what makes the timing visible
        # without breaking any consumer that reads the record as numbers.
        record = {"step": self.global_step}
        record.update(normalize_metric_values(metrics))
        record["loss"] = loss
        record.update(_mtp_metrics(self.model))
        extra: Dict[str, Any] = {}
        if self._extra_metrics_fn is not None:
            extra = normalize_metric_values(self._extra_metrics_fn())
            record.update(extra)
        if extra_metrics is not None:
            record.update(normalize_metric_values(extra_metrics))
        if should_log:
            # Fold the window's merged per-rank perf summary in only on a logging step: the
            # perf_dump fan-out is blocking, so keeping it off every step leaves it off the hot path.
            record.update(Perf.collect_step_summary())
        # defect53: a rollout recipe's extra aggregates (advantage, reward, policy_version, staleness)
        # are measured once per rollout batch and stay constant across the ga window's optimizer steps,
        # yet they sit in the same step-keyed record as the genuinely per-step loss/grad_norm/lr. Without
        # a label a reader cannot tell an iteration-level constant from a fresh per-step measurement. Tag
        # provenance only when the recipe declares its extra iteration-level (GRPO); the default 'step'
        # recipes (SFT, and PPO/RFT whose extra mixes per-step critic objectives) emit no map, so no
        # field is mislabeled and their schema is unchanged.
        if self._extra_metrics_granularity != "step" and extra:
            granularity = {key: "step" for key in record if key not in ("step", "metric_granularity")}
            for key in extra:
                granularity[key] = self._extra_metrics_granularity
            record["metric_granularity"] = granularity
        from twinkle.perf import default_recorder

        # '_logging' on the shared recorder: the excluded band rollout_iteration_metrics carves
        # out of its phase windows (same name the GRPO recipe's own logging spans use).
        with default_recorder.span("_logging"):
            record = self.tracker.log(record, self.global_step)
            self.history.append(record)
            self.publish_state(loss=loss, metrics=record)
            if should_log:
                # A recipe's own head signal (PPO's value_loss / reward / explained_variance line).
                line = self._log_formatter(record, loss) if self._log_formatter is not None else _log_line(record, loss)
                logger.info(line)
                self.handler.on_log(logs=record)
                self._write_metrics_jsonl(record)
        return record

    def _write_metrics_jsonl(self, record: Dict[str, Any]) -> None:
        """Append the step record as one JSON line to ``<output_dir>/metrics.jsonl``.

        The machine-readable curve source for monitors (the webui tail-loads it instead of
        parsing the console line); main-process only, best-effort: a metrics write must
        never kill a training step.
        """
        if not is_main_process():
            return
        try:
            with open(os.path.join(self._output_dir, "metrics.jsonl"), "a") as f:
                f.write(json.dumps(record, default=str) + "\n")
        except OSError:
            logger.debug("metrics.jsonl write failed", exc_info=True)

    def should_stop(self) -> bool:
        """Whether a callback (early stop / graceful exit) asked the loop to break."""
        return self.handler.control.should_training_stop

    def _eval_due(self) -> bool:
        """Whether the current optimizer step should trigger a periodic evaluation pass."""
        if not self.eval_steps:
            return False
        if self.global_step % self.eval_steps != 0:
            return False
        return self.global_step > self.eval_delay

    def step_tail(
        self, save: Optional[Callable[[str], Any]] = None, evaluate: Optional[Callable[[], Any]] = None
    ) -> None:
        """The end-of-optimizer-step tail: periodic save, periodic eval, on_step_end, its requests.

        The order is the old loop's save branch followed by its post-step tail: the save_steps
        checkpoint first, then a due eval, then ``on_step_end`` (where EarlyStop / GracefulExit
        raise their flags), then honour + clear the transient ``should_save`` / ``should_evaluate``
        / ``should_log`` flags so a one-shot request does not repeat on every subsequent step.
        """
        if save is not None and self.save_steps and self.global_step % self.save_steps == 0:
            save(f"checkpoint-{self.global_step}")
        if evaluate is not None and self._eval_due():
            evaluate()
        self.handler.on_step_end()
        control = self.handler.control
        if control.should_save and save is not None:
            save(f"checkpoint-{self.global_step}")
        if control.should_evaluate and evaluate is not None:
            evaluate()
        control.should_save = False
        control.should_evaluate = False
        control.should_log = False

    def begin_step(self, batch_count: int) -> None:
        """Open one optimizer step: count its micro-batches, publish the loop position, fire on_step_begin."""
        self.micro_step += batch_count
        self.publish_state()
        self.handler.on_step_begin()

    def before_optimizer_step(self) -> None:
        """Between forward_backward and the optimizer step: fire on_pre_optimizer_step."""
        self.handler.on_pre_optimizer_step()

    def end_step(
        self,
        save: Optional[Callable[[str], Any]] = None,
        evaluate: Optional[Callable[[], Any]] = None,
        extra_metrics: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Close one optimizer step: on_optimizer_step, the step record (plus ``extra_metrics``), the step tail."""
        self.handler.on_optimizer_step()
        self.record(extra_metrics=extra_metrics)
        self.step_tail(save=save, evaluate=evaluate)

    def finish_metrics(self, *, stream_stats=None, status: str = "completed") -> None:
        """Emit the terminal run record, which is what takes the persisted summary out of 'running'.

        The reducer advances its run status only on a ``stage='run'`` record
        (``twinkle/metric/reporting.py``: ``if record.stage == 'run': self.run_status = record.status``)
        and the reporter writes ``summary.json`` from that status when it closes. The rollout family
        emits such a record from :meth:`RolloutStepState.finish_rollout_metrics`; the offline family
        closed the tracker without ever emitting one, so every sft run's ``summary.json`` reported
        ``status='running'`` however it ended. A completed run was then indistinguishable from an
        abandoned one, and anything that treats a non-terminal status as "still in flight" -- a stop
        gate, a dashboard, a reaper -- reported finished runs as running. Measured on three chains that
        all wrote ``exit_code=0`` and a full 30 steps: NRA120, NRA100 and NRA66 each stayed at
        ``status='running'``.

        Kept separate from ``finish_rollout_metrics`` rather than folded into ``RunTracker.close``:
        the rollout record carries that family's own counters, and a second ``stage='run'`` record
        emitted by ``close`` would overwrite the ``run_status`` and ``result`` the rollout totals just
        set. Each family states its own terminal record, the way each already states its own steps.
        """
        from twinkle.metric import MetricRecord

        values = {
            "train_steps": self.global_step,
            "micro_steps": self.micro_step,
            "max_steps": self.max_steps,
        }
        # The remote RL run states its terminal record here; the driver's stream totals travel with
        # it the same way they do in ``RolloutStepState.finish_rollout_metrics``.
        values.update(
            {f"stream/{key}": value for key, value in (stream_stats or {}).items() if isinstance(value, (int, float))}
        )
        self.tracker.record(
            MetricRecord(
                stage="run",
                optimizer_step=self.global_step,
                values=values,
                status="failed" if status == "failed" else "completed",
                attributes={"step_unit": "run_summary", "loop_status": status},
            )
        )


class RolloutStepState(StepState):
    """A :class:`StepState` for the recipes that train on a streaming driver (GRPO / PPO, distillation).

    It is also what carries the driver's resume state and the pre-close snapshot (``fit_rollout``
    refuses any other state), so every recipe that calls ``fit_rollout`` builds this class even when
    it does not set up the iteration metrics below.

    Adds the iteration-level statistics layer on top of the step cadence. The split of labour:
    TIMING lives in twinkle.perf (the dispatch layer auto-spans every remote call on the
    driver's default recorder; ``fold_iteration_metrics`` reads that recorder's window
    reduction), THROUGHPUT formulas live in twinkle.metric.ThroughputMetric, and only the
    recipe-specific facts (sample lengths, turns, visit accounting) live here. The module-level
    ``rollout_*`` functions are back-compat shims onto these methods.

    The rollout fields are always initialised (even before ``setup_rollout_metrics``), so the
    observe/record calls in a loop that never set up metrics are harmless no-ops -- the same
    contract the free functions had via ``getattr(state, ..., None)``.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._metric_context: Dict[str, Any] = {}
        self._run_metric: Any = None
        self._completed_batches = 0
        self._batch_wall_ns = 0
        self._rollout_groups = 0
        self._trained_samples = 0
        self._stream_previous: Dict[str, float] = {}
        self._iteration_started_ns: Optional[int] = None
        self._iteration_facts: Optional[Dict[str, Any]] = None
        self._memory_rows: Optional[List[Dict[str, Any]]] = None
        # The streaming driver's resume state: what ``restore_rollout_state`` read off the checkpoint
        # (``fit_rollout`` applies it after the first weight publication) and what the final save
        # persists (captured before the driver is closed -- close releases its actor pool, after
        # which ``state_dict`` is unreadable).
        self.resume_driver_state: Optional[dict] = None
        self.final_driver_state: Optional[dict] = None

    # ------------------------------------------------------------- lifecycle

    def setup_rollout_metrics(
        self, device_groups, *, mode="colocate", parameter_sync_step=1, num_generations=1, attributes=None
    ) -> None:
        """Enable per-iteration rollout accounting; the shared perf recorder needs no init."""
        from twinkle.metric import ThroughputMetric

        self._metric_context = {
            "device_groups": device_groups,
            "mode": mode,
            "parameter_sync_step": parameter_sync_step,
            "num_generations": num_generations,
            **(attributes or {}),
        }
        self._run_metric = ThroughputMetric()
        self._completed_batches, self._batch_wall_ns = 0, 0
        self._rollout_groups = self._trained_samples = 0
        self._stream_previous = {}
        self._iteration_started_ns = None
        self._iteration_facts = None

    def begin_rollout_iteration(self) -> None:
        """Mark the window start; timing itself is the dispatch layer's auto-spans."""
        from twinkle.perf import default_recorder

        if self._run_metric is not None:
            # The recorder's clock, matching fold_iteration_metrics' end stamp (one clock
            # end to end, or the window would select the wrong spans).
            self._iteration_started_ns = default_recorder.now_ns()
            self._iteration_facts = {
                "lengths": [],
                "truncated": [],
                "turns": [],
                "trained_indices": set(),
                "sample_visits": 0,
                "policy_versions": [],
            }
            self._memory_rows = None

    def observe_rollout_batch(self, summary: Dict[str, Any]) -> None:
        """Attach this iteration's rollout facts (lengths / truncation / turns), off the light summary.

        The facts are the driver's row-level batch summary -- reading them off the trajectories
        would mean materialising a whole rollout batch for its metadata."""
        from twinkle.perf import default_recorder

        batch = self._iteration_facts
        if batch is None:
            return
        batch["lengths"] = list(zip(summary.get("prompt_lengths") or (), summary.get("response_lengths") or ()))
        batch["truncated"] = [bool(flag) for flag in (summary.get("truncated") or ())]
        batch["turns"] = list(summary.get("turns") or ())
        # The admission version of every sample in the batch, which both summary producers carry
        # (``streaming_driver._sample_facts`` and ``processor.trajectory.batch_summary``). Kept as the
        # whole delivered batch rather than narrowed to the rows ``record_rollout_training`` later
        # keeps: the anchor is stamped as a minimum, and a minimum over a superset is never larger
        # than over the kept subset, so this stays on the conservative side without needing an
        # index-to-version mapping the summary does not provide.
        batch["policy_versions"] = [
            int(version) for version in (summary.get("policy_versions") or ()) if version is not None
        ]
        # When the batch arrived -- the 'gen' fallback window end when no gen span exists.
        batch["received_ns"] = default_recorder.now_ns()

    def record_rollout_training(self, indices) -> None:
        """Count successful sample visits without duplicating generated tokens on replay."""
        batch = self._iteration_facts
        if batch is not None:
            batch["sample_visits"] += len(indices)
            batch["trained_indices"].update(indices)

    def rollout_memory_metrics(self) -> Dict[str, float]:
        """Aggregate worker memory once per iteration; returns {} when uninstrumented."""
        from twinkle.metric import memory_metrics

        if self._iteration_facts is None:
            return {}
        rows = self._memory_rows
        if rows is None:
            rows = self.model.memory_stats(synchronize=True)
            rows = [dict(rows)] if isinstance(rows, dict) else [dict(row) for row in rows]
            self._memory_rows = rows
        return memory_metrics(rows)

    # ------------------------------------------------------------- accounting

    def fold_iteration_metrics(
        self, *, stream_stats=None, resource_metrics=None, terminal=False, publications=0
    ) -> Dict[str, Any]:
        """Fold one consumed rollout iteration into the shared metric pipeline.

        Returns the per-iteration values dict (also recorded through the run tracker).
        """
        from twinkle.metric import MetricRecord
        from twinkle.perf import default_recorder

        started_ns = self._iteration_started_ns
        batch = self._iteration_facts
        if started_ns is None or batch is None or not batch["lengths"]:
            return {}
        # The recorder's OWN clock (not a second perf_counter_ns site): window bounds and
        # span stamps must come from one clock or the window would select the wrong spans.
        ended_ns = default_recorder.now_ns()

        # Phase timings from the driver recorder: every remote call in the window was
        # auto-spanned by name; fold to union-of-intervals and carve out the logging band.
        # 'step' is the old contract: the window's wall time MINUS that excluded band.
        raw = (
            default_recorder.phase_totals(exclude=("_logging",), window=(started_ns, ended_ns))
            if default_recorder.enabled
            else {}
        )
        timings = {name: seconds for name, seconds in raw.items() if name != "window"}
        timings["step"] = raw.get("window", (ended_ns - started_ns) / 1e9)

        stats = stream_stats or {}
        for name in ("publish_time", "publishes"):
            if name in stats:
                delta = stats[name] - self._stream_previous.get(name, 0)
                if name == "publish_time":
                    timings["update_weights"] = delta
                else:
                    publications = delta
                self._stream_previous[name] = stats[name]

        # The disaggregated branch has no 'gen' span on the driver (generation happens on the
        # sampler behind the driver's pull), so fall back to iteration-start -> samples-received,
        # exactly the old rollout_phase_times contract.
        received_ns = batch.get("received_ns")
        if "gen" not in timings and received_ns is not None:
            timings["gen"] = max(0.0, (received_ns - started_ns) / 1e9)

        groups = self._metric_context["device_groups"]
        num_devices = len({rank for _, ranks in groups for rank in ranks})
        prompt_lengths = [p for p, _ in batch["lengths"]]
        response_lengths = [r for _, r in batch["lengths"]]
        inputs = {
            "prompt_lengths": prompt_lengths,
            "response_lengths": response_lengths,
            "timings": timings,
            "num_devices": num_devices,
        }
        self._run_metric.accumulate(**inputs)
        values = rollout_metrics(
            **inputs, wall_seconds=(ended_ns - started_ns) / 1e9, truncated=batch["truncated"], turns=batch["turns"]
        )
        values.update(
            {
                "training/optimizer_step": self.global_step,
                "training/weight_publications_this_iteration": publications,
                "training/sample_visits": batch["sample_visits"],
                "training/unique_samples_trained": len(batch["trained_indices"]),
                "training/samples_not_trained": len(batch["lengths"]) - len(batch["trained_indices"]),
            }
        )
        values.update(self.rollout_memory_metrics())
        values.update(resource_metrics or {})

        self._completed_batches += 1
        self._rollout_groups += len(batch["lengths"]) // self._metric_context["num_generations"]
        self._trained_samples += batch["sample_visits"]
        self._batch_wall_ns += ended_ns - started_ns
        self.tracker.record(
            MetricRecord(
                stage="rollout",
                optimizer_step=self.global_step,
                # The version anchor of the batch this iteration actually trained: the minimum over
                # its samples, which is the conservative reading ("every row is at least this
                # stale") and the one the reporter folds into the run summary's per-context
                # ``policy_version``. Reporting it only as a metric value -- which is what the step
                # log does -- leaves that summary field permanently None, so a completed run cannot
                # say which policy version it ended on even though every step logged one.
                policy_version=(min(batch["policy_versions"]) if batch["policy_versions"] else None),
                values=values,
                attributes={
                    "scope": "iteration",
                    "step_unit": "rl_iteration",
                    "iteration": self._completed_batches,
                    "iteration_scope": "one_consumed_rollout_batch",
                    **self._metric_context,
                    "parameter_sync_step_unit": "optimizer_update",
                    "terminal": terminal,
                },
            )
        )
        logger.info(
            "[perf] iteration=%s step=%s seconds=%.3f tokens=%s tok/s/GPU=%.3f",
            self._completed_batches,
            self.global_step,
            timings["step"],
            values.get("perf/total_num_tokens", 0),
            values.get("perf/throughput", 0.0),
        )
        self._iteration_started_ns = None
        self._iteration_facts = None
        return values

    def finish_rollout_metrics(self, *, stream_stats=None, status="completed") -> None:
        """Write terminal run totals through the existing metric reporter."""
        from twinkle.metric import MetricRecord

        if self._run_metric is None:
            return
        metrics = self._run_metric.calculate()
        values = {
            "completed_iterations": self._completed_batches,
            "optimizer_step": self.global_step,
            "rollout_groups": self._rollout_groups,
            "rollout_samples": metrics.get("perf/num_samples", 0),
            "trained_samples": self._trained_samples,
            "wall_time_s": self._batch_wall_ns / 1e9,
            "total_num_tokens": metrics.get("perf/total_num_tokens", 0),
            "sum_iteration_seconds": metrics.get("perf/time_per_step", 0),
            "throughput": metrics.get("perf/throughput"),
        }
        values.update(
            {f"stream/{key}": value for key, value in (stream_stats or {}).items() if isinstance(value, (int, float))}
        )
        self.tracker.record(
            MetricRecord(
                stage="run",
                optimizer_step=self.global_step,
                values=values,
                status="failed" if status == "failed" else "completed",
                attributes={"step_unit": "run_summary", "loop_status": status},
            )
        )


# Optimizer updates each derived rollout batch covers. Colocate pays a sleep/wake + weight-sync
# handover per batch, so a batch covering a single update makes that overhead dominate; a horizon
# in the usual 4-32 range keeps it amortized while the first batch still finishes in minutes.
_STEPS_PER_ROLLOUT_BATCH = 8


def resolve_generation_batch_size(
    generation_batch_size: Optional[int],
    *,
    num_prompts: int,
    num_generations: int,
    num_iterations: int,
    train_batch_size: int,
    gradient_accumulation_steps: int,
) -> int:
    """Resolve the rollout batch size (in prompts) an online-RL round generates in one go.

    An explicit ``generation_batch_size`` passes through unchanged. The derived default fills
    whole optimizer updates: ``train_batch_size * gradient_accumulation_steps`` samples = that
    many completions = ``global_batch / num_generations`` prompts, times ``num_iterations``
    replays and ``_STEPS_PER_ROLLOUT_BATCH`` updates, capped at the prompt pool (a batch cannot
    draw more prompts than the dataset holds). The previous fallback -- the whole dataset in the
    first batch -- turned any sizeable dataset into hours of generation before the first training
    log line, indistinguishable from a hang.
    """
    if generation_batch_size is not None:
        return generation_batch_size
    global_batch_size = train_batch_size * max(1, gradient_accumulation_steps)
    prompts_per_update = math.ceil(global_batch_size / max(1, num_generations))
    derived = prompts_per_update * _STEPS_PER_ROLLOUT_BATCH * max(1, num_iterations)
    # A generation batch draws prompts from the dataset, so the derived default must not exceed the
    # prompt pool: a larger batch is degenerate (the dataloader cannot fill it) and, under colocate,
    # ``stream_batch_size`` rounds the delivery batch UP to ``generation_batch_size * num_generations``
    # -- beyond the rows the whole run can deliver, so the StreamingDriver never hands out a batch and
    # the recipe silently trains zero steps (the 64258f47e regression). ``rollout_step_budget`` already
    # caps at ``num_prompts``; capping here keeps the batch and the budget consistent. An explicit
    # ``generation_batch_size`` still passes through unchanged.
    return max(1, min(num_prompts, derived))


def stream_batch_size(
    *,
    colocate: bool,
    generation_batch_size: int,
    num_generations: int,
    train_batch_size: int,
    gradient_accumulation_steps: int,
) -> int:
    """Rows of one streaming-driver batch: whole groups and whole optimizer updates.

    Disaggregated hands out the smallest such batch, ``lcm(train_batch_size * GA, num_generations)``.
    Colocate pays a sleep / wake / weight sync per batch, so its batch is the generation batch
    (``generation_batch_size`` prompts) rounded up to that quantum, amortizing the hand-over.
    """
    quantum = math.lcm(train_batch_size * max(1, gradient_accumulation_steps), num_generations)
    if not colocate:
        return quantum
    return max(1, math.ceil(generation_batch_size * num_generations / quantum)) * quantum


def rollout_step_budget(
    *,
    num_prompts: int,
    num_generations: int,
    train_batch_size: int,
    gradient_accumulation_steps: int,
    num_train_epochs: float,
    generation_batch_size: Optional[int] = None,
    num_iterations: int = 1,
    stream_batch_rows: Optional[int] = None,
) -> int:
    """Count full optimizer updates after dropping unusable rollout samples.

    ``train_batch_size`` is B * DP, so GBS = train_batch_size * gradient_accumulation_steps.
    Each generation batch repeats ``num_iterations`` times before its last incomplete update
    is dropped. With ``stream_batch_rows`` (see :func:`stream_batch_size`), the streaming driver
    combines generation batches and drops its own delivery tail before replay.
    """
    # Count the samples actually generated by each batch, including smaller epoch tails.
    prompt_batch_size = min(generation_batch_size or num_prompts, num_prompts)
    batches_per_epoch = math.ceil(num_prompts / prompt_batch_size)
    total_batches = max(1, math.ceil(num_train_epochs * batches_per_epoch))
    sample_counts = []
    for batch_index in range(total_batches):
        batch_in_epoch = batch_index % batches_per_epoch
        remaining_prompts = num_prompts - batch_in_epoch * prompt_batch_size
        actual_prompt_count = min(prompt_batch_size, remaining_prompts)
        sample_counts.append(actual_prompt_count * num_generations)

    global_batch_size = train_batch_size * gradient_accumulation_steps
    # The driver drops before delivery; a round loop instead drops after replaying each batch.
    if stream_batch_rows:
        sample_counts = [(sum(sample_counts) // stream_batch_rows) * stream_batch_rows]

    optimizer_steps = 0
    for num_samples in sample_counts:
        optimizer_steps += (num_samples * max(1, num_iterations)) // global_batch_size

    return optimizer_steps


class RolloutGeometry(NamedTuple):
    """What one streaming rollout run derives from its configs before anything is built."""
    #: The data-parallel width the training ranks form.
    dp: int
    #: Rows one optimizer update trains: per_device_train_batch_size x dp.
    train_batch_size: int
    #: Prompts (x generations) one generation batch holds; fills whole optimizer updates.
    generation_batch_size: int
    #: Rows the streaming driver hands out per delivery (colocate amortizes the hand-over).
    batch_size: int
    #: Whole passes over the prompt set the driver makes.
    epochs: int
    #: The optimizer-step budget, i.e. the LR scheduler horizon.
    max_steps: int
    #: Optimizer updates one delivered batch fills.
    steps_per_batch: int

    def trained_rows(self, global_step: int) -> int:
        """Rows of the delivery being trained that ``global_step`` optimizer steps already cover.

        Every delivery fills exactly ``steps_per_batch`` updates, so the offset inside the current
        one is ``global_step % steps_per_batch`` and each update consumes ``batch_size //
        steps_per_batch`` rows (``train_batch_size`` x GA). A remainder of 0 is a batch tail: the
        whole delivery is trained.
        """
        steps = global_step % self.steps_per_batch
        return self.batch_size if steps == 0 else steps * (self.batch_size // self.steps_per_batch)


def rollout_batch_geometry(
    configs: "RecipeConfigs",
    *,
    resource_plan,
    num_prompts: int,
    num_generations: int,
    num_iterations: int,
    recipe: str,
) -> RolloutGeometry:
    """Derive every batch size and the step budget of a streaming rollout run (policy / distill)."""
    from swift.dev.builder import resolve_rl_dp_size
    from swift.dev.builder.streaming import effective_colocate

    train, rollout = configs.train, configs.rollout
    assert train is not None and rollout is not None
    dp = resolve_rl_dp_size(configs.distributed, configs.template.sequence_parallel_size, configs.model)
    train_batch_size = train.per_device_train_batch_size * dp
    ga = train.gradient_accumulation_steps
    # One resolved value feeds BOTH the step budget and the prompt dataloader: the derived default
    # fills whole optimizer updates (never the whole dataset -- see resolve_generation_batch_size).
    generation_batch_size = resolve_generation_batch_size(
        rollout.generation_batch_size,
        num_prompts=num_prompts,
        num_generations=num_generations,
        num_iterations=num_iterations,
        train_batch_size=train_batch_size,
        gradient_accumulation_steps=ga,
    )
    batch_size = stream_batch_size(
        colocate=effective_colocate(rollout, resource_plan),
        generation_batch_size=generation_batch_size,
        num_generations=max(1, num_generations),
        train_batch_size=train_batch_size,
        gradient_accumulation_steps=ga,
    )
    epochs = math.ceil(train.num_train_epochs)
    # The driver combines all passes before dropping its delivery tail.
    budget = rollout_step_budget(
        num_prompts=num_prompts,
        num_generations=num_generations,
        train_batch_size=train_batch_size,
        gradient_accumulation_steps=ga,
        num_train_epochs=epochs,
        generation_batch_size=generation_batch_size,
        num_iterations=num_iterations,
        stream_batch_rows=batch_size,
    )
    return RolloutGeometry(
        dp=dp,
        train_batch_size=train_batch_size,
        generation_batch_size=generation_batch_size,
        batch_size=batch_size,
        epochs=epochs,
        max_steps=resolve_rollout_max_steps(train.max_steps, budget, recipe=recipe),
        steps_per_batch=max(1, batch_size * max(1, num_iterations) // (train_batch_size * ga)),
    )


def resolve_rollout_max_steps(explicit_max_steps: int, budget: int, *, recipe: str) -> int:
    """Explicit ``--max_steps`` wins; a non-positive budget fails loudly instead of a 0-step run."""
    if explicit_max_steps and explicit_max_steps > 0:
        return explicit_max_steps
    if budget <= 0:
        raise ValueError(
            f"{recipe}: derived {budget} training steps -- the rollout data cannot form an optimizer "
            "update under the configured training batch size and gradient accumulation policy. "
            "Enlarge the dataset, generation batch or num_generations, lower the training batch size or GA, or set "
            "--max_steps explicitly."
        )
    return budget


def resolve_driver_batch_budget(max_steps: int, steps_per_batch: int, *,
                                resume_driver_state: Optional[dict], global_step: int,
                                batch_size: int) -> int:
    """The StreamingDriver's budget in handed batches, resume-aware.

    A checkpoint taken inside a delivered batch records that batch as handed while the trainer has
    only run part of its optimizer steps. The driver's state already counts that batch as not
    handed (it replays the delivery and hands it out again), so the budget is the batches already
    handed PLUS the batches the remaining steps still need -- otherwise ``handed >=
    ceil(max_steps / steps_per_batch)`` holds at restore and the run resumes into zero updates with
    a clean exit.

    The replayed delivery is one of those batches, and it only carries the rows the checkpoint had
    not trained (``replay_skip_rows``), which cover part of the remaining updates by itself: the
    replayed delivery is counted once and only the updates beyond its rows ask for further
    deliveries. ``batch_size`` is the number of rows one delivery carries.
    """
    if resume_driver_state is None:
        return math.ceil(max_steps / steps_per_batch)
    handed = max(0, int(resume_driver_state.get('handed') or 0))
    remaining = max(0, max_steps - global_step)
    skip = int(resume_driver_state.get('replay_skip_rows') or 0)
    if 0 < skip < batch_size:
        rows_per_step = batch_size // steps_per_batch
        # The rows the replay still holds cover this many updates (a multiple of rows_per_step).
        replayed_steps = steps_per_batch - skip // max(rows_per_step, 1)
        handed += 1
        remaining = max(0, remaining - replayed_steps)
    return handed + math.ceil(remaining / steps_per_batch)


def plan_device_groups(
    nproc_per_node: int, sampler_mode: Optional[str], sampler_world_size: int, auxiliary: Sequence[Tuple[str, int]]
) -> Tuple[List[Tuple[str, List[int]]], bool]:
    """Plan the twinkle DeviceGroups for an online-RL run (pure: no twinkle import).

    Colocate overlays separate trainer and sampler groups on the same GPUs (independent rank
    spaces); anything else appends a disjoint sampler group, and each auxiliary entry is appended
    last, disjoint, in order. Returns ``(groups, colocate)``.
    """
    if nproc_per_node is None or nproc_per_node < 1:
        raise ValueError(f"nproc_per_node must be >= 1 (the trainer GPU count), got {nproc_per_node!r}.")
    if sampler_world_size < 1:
        raise ValueError(f"sampler_world_size must be >= 1, got {sampler_world_size}.")
    if sampler_mode == "colocate":
        if sampler_world_size > nproc_per_node:
            raise ValueError(
                f"colocate needs the sampler ({sampler_world_size} GPUs) to fit within the trainer "
                f'GPUs ({nproc_per_node}). Use sampler_mode="disaggregated" for its own GPUs.'
            )
        # The overlay has its own worker-rank space; reusing MODEL_GROUP would inherit the trainer's
        # worker count and DeviceMesh, wrong as soon as sampler TP/PP is wider than one GPU.
        groups = [(MODEL_GROUP, list(range(nproc_per_node))), (SAMPLER_GROUP, list(range(sampler_world_size)))]
        colocate, next_rank = True, nproc_per_node
    else:
        total = nproc_per_node + sampler_world_size
        groups = [
            (MODEL_GROUP, list(range(nproc_per_node))),
            (SAMPLER_GROUP, list(range(nproc_per_node, total))),
        ]
        colocate, next_rank = False, total
    reserved = {MODEL_GROUP, SAMPLER_GROUP}
    for name, world_size in auxiliary:
        if world_size <= 0:
            continue
        if name in reserved:
            raise ValueError(
                f"auxiliary DeviceGroup name {name!r} collides with a reserved group "
                f"({sorted(reserved)}); each frozen model needs a unique name."
            )
        groups.append((name, list(range(next_rank, next_rank + world_size))))
        next_rank += world_size
    return groups, colocate


def auxiliary_mesh(group: str, spec: Optional[str], meshes: Optional[Dict[str, Any]]) -> Any:
    """The mesh one auxiliary builds with: the planned one, else re-derived from its (rewritten) spec.

    No spec means a SINGLE-RANK group, which is how the planner sizes it (`mesh.world_size if mesh
    else 1`). Returning None instead lets _apply_ray_placement synthesize the POLICY's DP mesh, and a
    one-worker group carrying a two-rank mesh makes slice_dp tile stride 2 over 1 worker: the
    `stride * length == world_size` check passes, so half the batch is silently never dispatched.
    """
    mesh = (meshes or {}).get(group)
    if mesh is not None:
        return mesh
    from twinkle import DeviceMesh

    return DeviceMesh.from_spec(spec) if spec else DeviceMesh.from_sizes(world_size=1, dp_size=1)


def initialize_rl_devices(
    configs: RecipeConfigs,
    *,
    output_dir: str = "output",
    prompt_rows: Sequence[Dict[str, Any]] = (),
    group_requests: Callable[[], List[Tuple[str, Optional[str]]]],
) -> Tuple[Template, Optional[RLResourcePlan], Dict[str, Optional[DeviceMesh]]]:
    """Prepare the configs, build the template, and initialize twinkle + perf for an online-RL run.

    Returns ``(template, resource_plan, auxiliary_meshes)``: the plan is the ClusterAdapter's (already
    APPLIED -- derived parallel sizes written back into the configs before twinkle.initialize reserves
    the GPUs) or ``None``; the meshes map each auxiliary group to the DeviceMesh its model shards with
    (empty under an estimate plan). ``group_requests`` supplies this recipe's own frozen-model groups.
    """
    import twinkle
    from twinkle import DeviceGroup, DeviceMesh, Platform
    from twinkle.perf import Perf
    from twinkle_agentic.async_rl import estimate_plan, resource_device_groups

    from swift.dev.builder import build_dp_mesh
    from swift.dev.builder.sandbox import SANDBOX
    from swift.dev.builder.streaming import CONTROL_GROUP, ENV_GROUP, ROLLOUT_GROUP
    from swift.dev.config import process_configs, validate_configs, validate_rollout_configs

    model_config, template_config, dataset_config = configs.model, configs.template, configs.dataset
    train_config, distributed_config, checkpoint_config = configs.train, configs.distributed, configs.checkpoint
    rollout_config, rl_config, reward_config = configs.rollout, configs.rl, configs.reward
    tuner_config, logging_config = configs.tuner, configs.logging
    quantize_config, megatron_config, moe_config = configs.quantize, configs.megatron, configs.moe
    assert rollout_config is not None and rl_config is not None
    process_configs(
        model_config,
        template_config,
        dataset_config,
        train_config,
        distributed_config,
        checkpoint_config,
        tuner_config,
        rl_config,
        rollout_config=rollout_config,
        reward_config=reward_config,
        quantize_config=quantize_config,
        plugin_config=None,
    )
    validate_configs(
        model_config,
        template_config,
        dataset_config,
        train_config,
        distributed_config,
        checkpoint_config,
        tuner_config,
        rl_config=rl_config,
        reward_config=reward_config,
        rollout_config=rollout_config,
        logging_config=logging_config,
        quantize_config=quantize_config,
        megatron_config=megatron_config,
        moe_config=moe_config,
    )
    # The CLI runs the rollout checks from process_and_validate_configs; this is the recipe path's
    # equivalent, so a config built in Python is rejected for the same contradictions as a parsed one.
    validate_rollout_configs(rollout_config, rl_config)
    from swift.dev.recipe.preparation import prepare_template

    _, template = prepare_template(
        configs,
        task_type=model_config.task_type or "causal_lm",
        output_dir=output_dir,
    )

    backend = rollout_config.rollout_sampler
    if backend not in ("vllm", "sglang"):
        raise ValueError(
            f"rollout_sampler={backend!r} cannot back an online-RL rollout: weight sync into the "
            "sampler needs a CheckpointEngineMixin engine. Use 'vllm' or 'sglang'."
        )
    if distributed_config.mode == "remote":
        # The single-process client run: no local twinkle runtime, DeviceGroups, or perf actors to
        # initialize -- the server owns the trainer and the sampler, and build_remote_model binds
        # the transport. The remote weight channel (save -> adapter_uri) needs no placement plan,
        # so no plan or estimate runs here. Only the vllm-served sampler has a client port today.
        if backend != "vllm":
            raise ValueError(
                f"--mode remote needs rollout_sampler='vllm': the served-sampler client face exists "
                f"for the vLLM serving stack only (got {backend!r})."
            )
        return template, None, {}
    requests = group_requests()
    # One mesh per auxiliary, built once so the group's rank count and the model's sharding cannot
    # drift; an estimate plan rewrites the specs, so the dict is dropped and re-derived at the build.
    auxiliary_meshes: Dict[str, Any] = {name: (DeviceMesh.from_spec(spec) if spec else None) for name, spec in requests}
    resource_plan = estimate_plan(
        model_config=model_config,
        distributed_config=distributed_config,
        rollout_config=rollout_config,
        template=template,
        prompt_rows=prompt_rows,
        auxiliary_groups=[(name, (mesh.world_size if mesh else 1)) for name, mesh in auxiliary_meshes.items()],
        max_completion_length=rl_config.max_completion_length,
    )
    if backend == "sglang":
        sampler_width = rollout_config.sglang_tp_size * rollout_config.sglang_pp_size
        sampler_replicas = rollout_config.sglang_dp_size
    else:
        sampler_width = rollout_config.vllm_tensor_parallel_size * rollout_config.vllm_pipeline_parallel_size
        sampler_replicas = rollout_config.vllm_data_parallel_size
    if resource_plan is None:
        groups, colocate = plan_device_groups(
            distributed_config.nproc_per_node,
            rollout_config.sampler_mode,
            sampler_width * sampler_replicas,
            [(name, (mesh.world_size if mesh else 1)) for name, mesh in auxiliary_meshes.items()],
        )
    else:
        groups = resource_device_groups(resource_plan)
        auxiliary_meshes = {}
        logger.info("RL resource plan:\n%s", resource_plan.describe())
    if distributed_config.mode != "ray":
        raise ValueError(
            "online RL requires DistributedConfig.mode='ray': the trainer and the rollout sampler "
            "are separate Ray actors that the driver drives and syncs weights between."
        )
    allocated = set()
    device_groups = []
    for group_name, ranks in groups:
        rank_set = set(ranks)
        shared = group_name != MODEL_GROUP and bool(rank_set) and rank_set.issubset(allocated)
        # A sampler group's workers each span the engine's parallel width; every other group is one
        # GPU per rank.
        sampler_group = group_name in (SAMPLER_GROUP,) or group_name.startswith("sampler_")
        width = sampler_width if sampler_group else 1
        device_groups.append(
            DeviceGroup(
                name=group_name,
                ranks=ranks,
                device_type=Platform.get_platform().__name__,
                gpus_per_worker=width,
                shared=shared,
            )
        )
        if not shared:
            allocated.update(rank_set)
    # The throughput denominator is the physical allocation, not the sum of
    # overlapping trainer/sampler worker counts or the currently active replicas.
    template.performance_device_groups = [(name, list(ranks)) for name, ranks in groups]
    # The CPU groups of the stream: rollout replicas, sandbox env replicas, and one rank for the
    # driver / checkpoint manager / scoring workers.
    cpu_groups = [
        DeviceGroup(name=ROLLOUT_GROUP, ranks=rollout_config.rollout_num_workers, device_type="CPU"),
        DeviceGroup(name=CONTROL_GROUP, ranks=1, device_type="CPU"),
    ]
    if SANDBOX in (rollout_config.tools or ()):
        cpu_groups.append(DeviceGroup(name=ENV_GROUP, ranks=rollout_config.sandbox_num_workers, device_type="CPU"))
    # An inference engine pins NCCL_CUMEM_ENABLE inside the actor process it starts in (sglang writes
    # 0 unless the variable is already set), while the trainer keeps NCCL's default of 1. A checkpoint
    # communicator spans both processes, and a cuMem / legacy-IPC mismatch leaves the broadcast source
    # waiting forever for a shareable fd that the peer never sends. Every actor inherits the driver's
    # environment, so pinning it here makes the two halves agree; an explicit user value still wins.
    os.environ.setdefault("NCCL_CUMEM_ENABLE", "0")
    twinkle.initialize(
        mode="ray",
        extra_torch_kwargs={
            "seed": train_config.seed,
            "full_determinism": train_config.full_determinism,
            "tf32": train_config.tf32,
        },
        global_device_mesh=build_dp_mesh(distributed_config, template_config.sequence_parallel_size),
        name=distributed_config.ray_exp_name,
        groups=[*device_groups, *cpu_groups],
    )
    logger.info("twinkle initialized with DeviceGroups: %s", [(g.name, g.ranks) for g in device_groups])
    Perf.initialize({})  # the cluster's actors register themselves once built (see the run_*)
    return template, resource_plan, auxiliary_meshes


def build_rl_sampler(
    *,
    model_config: "ModelConfig",
    rollout_config: "RolloutConfig",
    template: Any,  # noqa: C901
    resource_plan: Any = None,
    colocate: bool = False,
    enable_sampling_replay: bool = False,
    distributed_config: Optional["DistributedConfig"] = None,
    template_config: Optional["TemplateConfig"] = None,
) -> Any:
    """The weight-syncable rollout sampler: shaped engine args, then the planned or static build.

    The planned layout (estimate/adaptive) sizes the replica pool and stamps the elastic instance id;
    the static shape reads the rollout_config replica knobs (estimate's apply_plan already rewrote
    them, so the two agree). Colocate pins the sleep/save knob the borrow-and-return loop needs.
    Under ``distributed_config.mode='remote'`` the sampler is the client ROLLOUT face instead: an
    HTTPSampler over the server's served engine, so no engine args or replicas are built locally.
    The same dev TemplateSpec the model's processor was set with rebuilds the server-side
    template; the HTTPSampler wraps the served handle in the exact ``sample`` face
    MultiTurnRollout drives (the complete Trajectory and media in, twinkle SampleResponse out), so single-
    and multi-turn rollouts stay mode-blind.
    """
    if distributed_config is not None and distributed_config.mode == "remote":
        if rollout_config.rollout_sampler != "vllm":
            raise ValueError(
                f"--mode remote needs rollout_sampler='vllm': the served-sampler client face exists "
                f"for the vLLM serving stack only (got {rollout_config.rollout_sampler!r})."
            )
        if template_config is None:
            raise ValueError(
                "build_rl_sampler needs template_config under mode=remote: the client "
                "sampler rebuilds the dev Template server-side from its serialized spec."
            )
        from twinkle_client.rollout import HTTPSampler
        from twinkle_client.sampler import vLLMSampler as ClientSampler

        from swift.dev.builder.template import build_template_spec

        sampler = ClientSampler(model_config.model)
        spec = build_template_spec(template_config, model_config)
        sampler.set_template("SwiftTemplate", template_spec=spec)
        # The rollout drives the served engine through the HTTPSampler: it carries the episode's
        # complete Trajectory, stamps the synced adapter per call, and returns the twinkle
        # SampleResponse the rollout's type guards require (the bare handle speaks protocol models).
        return HTTPSampler(sampler, template)
    from twinkle import DeviceMesh

    from swift.dev.builder import build_engine_args, build_sampler

    backend = rollout_config.rollout_sampler
    sampler_engine_args = build_engine_args(backend, None, rollout_config)
    if backend == "vllm":
        # RL implements DP with independently dispatched sampler actors. Each actor owns
        # only one TP x PP replica; forwarding the outer DP size would make every vLLM
        # engine launch that many replicas again, outside its assigned device range.
        sampler_engine_args["data_parallel_size"] = 1
        # Every RL weight sync lands through twinkle's vLLM worker extension. Install the
        # quant-aware subclass so an FP8 / MXFP4 engine can absorb the trainer's BF16 stream;
        # it is a pass-through when the engine is not quantized. An explicit engine arg wins.
        from twinkle.sampler.vllm_sampler.quant_sync import QUANT_SYNC_WORKER_EXTENSION

        sampler_engine_args.setdefault("worker_extension_cls", QUANT_SYNC_WORKER_EXTENSION)
    if colocate:
        sampler_engine_args["enable_sleep_mode" if backend == "vllm" else "enable_memory_saver"] = True
    if enable_sampling_replay:
        sampler_engine_args["enable_sampling_replay"] = True
    if rollout_config.weight_sync_backend == "delta_sharded":
        # The delta lane needs its engine-side registration in place before the sampler starts:
        # vLLM builds a weight-transfer engine per worker from weight_transfer_config, and SGLang
        # resolves the delta loader (registered in custom_weight_loader) by per-request
        # load_format. The KV-release lane additionally needs the sleep/memory-saver knob on.
        if backend == "vllm":
            from twinkle import Platform

            wt_backend = "twinkle_delta_hccl" if Platform.get_platform().__name__ == "NPU" else "twinkle_delta_ipc"
            sampler_engine_args.setdefault("weight_transfer_config", {"backend": wt_backend})
            sampler_engine_args.setdefault("enable_sleep_mode", True)
        else:
            from twinkle.checkpoint_engine.delta.rollout.sglang_loader import LOADER_FQN

            loaders = list(sampler_engine_args.get("custom_weight_loader") or [])
            if LOADER_FQN not in loaders:
                loaders.append(LOADER_FQN)
            sampler_engine_args["custom_weight_loader"] = loaders
            sampler_engine_args.setdefault("enable_memory_saver", True)
    if resource_plan is not None:
        return build_sampler(
            model_config,
            backend=backend,
            engine_args=dict(sampler_engine_args),
            device_mesh=DeviceMesh.from_sizes(dp_size=resource_plan.sampler.replica_count),
            template=template,
            remote_group=SAMPLER_GROUP,
            instance_id="adaptive-sampler",
        )
    if backend == "sglang":
        replicas = rollout_config.sglang_dp_size
    else:
        replicas = rollout_config.vllm_data_parallel_size
    return build_sampler(
        model_config,
        backend=backend,
        engine_args=sampler_engine_args,
        device_mesh=DeviceMesh.from_sizes(dp_size=replicas),
        template=template,
        remote_group=SAMPLER_GROUP,
    )


def resolve_reward_scorers(
    channel: str,
    *,
    reward_config: Any,
    model_config: "ModelConfig",
    template_config: "TemplateConfig",
    distributed_config: "DistributedConfig",
    rollout_config: "RolloutConfig",
    backend: str,
    sampler: Any,
    worker_group: Optional[str] = None,
    quantize_config: Optional["QuantizeConfig"] = None,
) -> Tuple[List[Any], List[str]]:
    """One reward channel -> ``(scorer workers, metric names)``, one worker per ``--<channel>`` entry, in order.

    ``channel`` is 'orm' or 'prm': the merged ``--<channel>`` list resolves through
    ``resolve_channel``; each rule becomes a ``FunctionWorker`` and each reward MODEL goes through
    ``build_reward_model`` onto its own group (``reward_<i>`` / ``prm_<i>`` -- the SAME names the
    recipe's group plan allocated). Every worker sits on ``worker_group``. A PRM model must resolve
    SCALAR (online RL places only a seq_cls/reranker frozen PRM today).
    """
    from twinkle.reward import FunctionWorker

    from swift.dev.builder import build_reward_model
    from swift.dev.reward.reward import get_reward_funcs
    from swift.dev.reward.scorer import ChannelCompanions, resolve_channel

    plan = resolve_channel(
        list(getattr(reward_config, channel)),
        ChannelCompanions(
            adapters=getattr(reward_config, f"{channel}_adapters"),
            model_types=getattr(reward_config, f"{channel}_model_type"),
            task_types=getattr(reward_config, f"{channel}_task_type", None),
            model_revisions=getattr(reward_config, f"{channel}_model_revision"),
            template_names=getattr(reward_config, f"{channel}_template"),
            parallel_spec=getattr(reward_config, f"{channel}_parallel_spec"),
        ),
        channel=channel,
        sampler_model=model_config.model,
        backend=backend,
    )
    funcs, names = get_reward_funcs(plan.rules, reward_config)
    # instance_id per entry: ray names a worker after its construction call site, so every handle
    # built by this one comprehension would otherwise get the same actor name and the second
    # --orm entry would fail to start with ActorAlreadyExistsError.
    scorers = [
        FunctionWorker(func, remote_group=worker_group, instance_id=f"{channel}{index}")
        for index, func in enumerate(funcs)
    ]
    names = list(names)
    prefix = "reward" if channel == "orm" else channel
    for index, spec in enumerate(plan.specs):
        if channel == "prm" and spec.kind != "scalar":
            raise ValueError(
                f"--prm model {spec.model_id!r} resolves to a {spec.kind!r} reward, but online RL "
                "places only a SCALAR (seq_cls/reranker) frozen PRM today."
            )
        scorers.append(
            build_reward_model(
                spec,
                model_config=model_config,
                template_config=template_config,
                distributed_config=distributed_config,
                rollout_config=rollout_config,
                backend=backend,
                sampler=sampler,
                remote_group=f"{prefix}_{index}",
                worker_group=worker_group,
                judge_template=reward_config.judge_template,
                quantize_config=quantize_config,
                instance_id=f"{prefix}{index}",
            )
        )
        names.append(spec.display_name)
    return scorers, names


def teacher_group(index: int) -> str:
    """The DeviceGroup name for the ``index``-th frozen teacher when MOPD SPREADS its K apart.

    A spread placement gives each teacher its own group (a parallel ``forward_only``); the packed
    placement builds all K into the single shared :data:`TEACHER_GROUP` and scores them serially.
    """
    return f"teacher_{index}"


def _messages_under_system(messages: List[dict], system: Optional[str]) -> List[dict]:
    """``messages`` with ``system`` as their system turn -- it REPLACES one the row already has, the
    ``to_trajectory`` rule (two system messages is not a supported prompt shape for most templates).
    """
    if not system:
        return messages
    return [{"role": "system", "content": system}] + [m for m in messages if m.get("role") != "system"]


def load_prompt_rows(dataset_config: "DatasetConfig") -> Any:
    """The online-RL prompt rows as the loaded dataset (arrow-backed), never a Python list.

    The resource estimator samples prompt lengths from it by index and the prompt dataloader
    (:func:`swift.dev.builder.build_prompt_dataloader`) reads each row when it is drawn, so a
    dataset of any size costs no heap; ``load_prompt_only_rows`` refuses ``streaming=True`` (a stream has no
    row count for the batch geometry or the resume position).
    """
    from swift.dev.builder import load_prompt_only_rows

    rows = load_prompt_only_rows(dataset_config, None, split_dataset_ratio=0.0)
    if not len(rows):
        raise ValueError("online RL got an empty dataset. Set DatasetConfig.dataset with prompts to roll out on.")
    return rows


def prompt_rows_from_dataset(
    dataset_config: "DatasetConfig", system: Optional[str] = None
) -> Tuple[Any, List[List[dict]], List[Dict[str, Any]]]:
    """The loaded prompt rows with their prompt message views and non-message columns.

    Returns ``(rows, prompts, extras)``: ``rows`` is the loaded dataset (see :func:`load_prompt_rows`),
    ``prompts`` the message lists with any trailing assistant turn stripped, ``extras`` everything
    else (solution/target/teacher_prompt/...) keyed per prompt. ``prompts`` / ``extras`` ARE Python
    lists, one entry per row -- for a UI that indexes them; a training loop reads ``rows`` through a
    dataloader instead.

    ``system`` (``TemplateConfig.system``) is written into the messages of ``prompts``, so a prompt
    carries its system turn itself whichever sampler or template encodes it.
    """
    rows = load_prompt_rows(dataset_config)
    prompts: List[List[dict]] = []
    extras: List[Dict[str, Any]] = []
    for row in rows:
        messages = row.get("messages") if isinstance(row, dict) else None
        if not messages:
            continue
        messages = _messages_under_system(list(messages), system)
        if messages[-1].get("role") == "assistant":
            messages = messages[:-1]
        prompts.append(list(messages))
        extras.append({key: value for key, value in row.items() if key != "messages"})
    if not prompts:
        raise ValueError("online RL found no prompt messages in the dataset rows (expected a `messages` column).")
    return rows, prompts, extras


# The offline family's assembly pieces; each family's run file holds the loop that drives them.


class GenerativeEval(NamedTuple):
    """The resident generative-eval sampler plus the inputs its EvalScope run needs."""

    sampler: Any
    template: Any
    datasets: List[str]
    model_id: Optional[str]
    task_config: Optional[Dict[str, Any]]
    #: The colocate weight-sync + memory schedule bracketing each run (None on transformers-live).
    enter: Optional[Callable[[], None]]
    exit: Optional[Callable[[], None]]


def initialize_supervised_twinkle(
    distributed_config: "DistributedConfig",
    *,
    seed: int,
    full_determinism: bool,
    tf32: Optional[bool],
    auxiliary_groups: Sequence[Tuple[str, int]] = (),
) -> None:
    """Initialize twinkle for EVERY offline backend -- required for a DeviceMesh to reach the model.

    mode='ray' builds the 'model' DeviceGroup the workers hold (build_model targets it with
    remote_group='model'); everything else initializes 'local'. ``auxiliary_groups`` is one
    ``(name, world_size)`` per FULL-PARAMETER frozen auxiliary (the RLHF family's reference):
    a disjoint group appended after the 'model' ranks. The seed bundle re-seeds every ray worker.
    """
    import twinkle
    from twinkle import DeviceGroup, Platform

    extra_torch_kwargs = {"seed": seed, "full_determinism": full_determinism, "tf32": tf32}
    if distributed_config.mode == "ray":
        nproc = distributed_config.nproc_per_node
        if nproc is None:
            raise ValueError(
                "DistributedConfig.nproc_per_node is required in mode='ray' (it sizes the Ray "
                "'model' DeviceGroup). Pass it explicitly -- there is no default."
            )
        groups = [
            DeviceGroup(
                name="model", ranks=list(range(nproc)), device_type=Platform.get_platform().__name__, gpus_per_worker=1
            )
        ]
        next_rank = nproc
        planned = ["model"]
        for name, world_size in auxiliary_groups:
            if world_size < 0:
                raise ValueError(f"auxiliary DeviceGroup {name!r} world_size must be >= 0, got {world_size}.")
            if world_size == 0:
                continue
            if name in planned:
                raise ValueError(
                    f"auxiliary DeviceGroup name {name!r} collides with a reserved or already-planned "
                    f"group ({planned}); each frozen model needs a unique name."
                )
            groups.append(
                DeviceGroup(
                    name=name,
                    ranks=list(range(next_rank, next_rank + world_size)),
                    device_type=Platform.get_platform().__name__,
                    gpus_per_worker=1,
                )
            )
            planned.append(name)
            next_rank += world_size
        twinkle.initialize(
            mode="ray",
            extra_torch_kwargs=extra_torch_kwargs,
            # --ray_exp_name names this Ray run (the cluster/worker-name prefix); a local run has no
            # Ray experiment to name, so it is read only here. None keeps twinkle's default.
            name=distributed_config.ray_exp_name,
            groups=groups,
        )
    else:
        twinkle.initialize(mode="local", extra_torch_kwargs=extra_torch_kwargs)


def process_and_validate(
    model_config: "ModelConfig",
    template_config: "TemplateConfig",
    dataset_config: "DatasetConfig",
    train_config: "TrainConfig",
    distributed_config: "DistributedConfig",
    checkpoint_config: Optional["CheckpointConfig"],
    tuner_config: Optional["TunerConfig"],
    logging_config: Optional["LoggingConfig"],
    quantize_config: Optional["QuantizeConfig"],
    megatron_config: Optional["MegatronConfig"],
    moe_config: Optional["MoEConfig"],
    *,
    rl_config: Optional["RLConfig"] = None,
    reward_config: Optional["RewardConfig"] = None,
) -> None:
    """Process and validate the Configs before building anything heavy (idempotent per stage).

    ``rl_config`` / ``reward_config`` ride along when a family consumes them (the RLHF family).
    """
    from swift.dev.config import process_configs, validate_configs

    process_configs(
        model_config,
        template_config,
        dataset_config,
        train_config,
        distributed_config,
        checkpoint_config,
        tuner_config,
        rl_config,
        rollout_config=None,
        reward_config=reward_config,
        quantize_config=quantize_config,
        plugin_config=None,
    )
    validate_configs(
        model_config,
        template_config,
        dataset_config,
        train_config,
        distributed_config,
        checkpoint_config,
        tuner_config,
        rl_config,
        reward_config=reward_config,
        rollout_config=None,
        logging_config=logging_config,
        quantize_config=quantize_config,
        megatron_config=megatron_config,
        moe_config=moe_config,
    )


def _resolve_step_interval(value: Optional[float], total_steps: int, name: str) -> Optional[int]:
    """Resolve a checkpoint/eval interval after the optimizer-step budget is known.

    Values in (0, 1) are ratios of the total run and round up so a positive ratio can never become
    step zero. Values >= 1 are absolute intervals and must be integral.
    """
    if value is None:
        return None
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}.")
    if 0 < value < 1:
        return max(1, math.ceil(total_steps * value))
    if not float(value).is_integer():
        raise ValueError(f"{name}={value} is not a ratio in (0, 1) or an integer step interval.")
    return int(value)


def _resolve_eval_steps(train_config: "TrainConfig", total_steps: int) -> Optional[int]:
    """Turn ``eval_strategy`` into the optimizer-step interval the loop counts evals against.

    ``process_configs`` already chose the strategy (defaulting it to ``save_strategy`` and forcing
    'no' when the run has nothing to evaluate); 'epoch' maps to the per-epoch share of the budget,
    'steps' (or a bare ``--eval_steps``) to the configured interval.
    """
    strategy = train_config.eval_strategy
    if strategy == "no":
        return None
    if strategy == "epoch":
        epochs = train_config.num_train_epochs or 1.0
        return max(1, math.ceil(total_steps / epochs))
    return _resolve_step_interval(train_config.eval_steps, total_steps, "eval_steps")


def resolve_step_intervals(
    train_config: "TrainConfig", checkpoint_config: Optional["CheckpointConfig"], total_steps: int
) -> None:
    """Resolve the eval/save intervals into the concrete optimizer-step counts the loop uses."""
    train_config.eval_steps = _resolve_eval_steps(train_config, total_steps)
    if checkpoint_config is not None:
        checkpoint_config.save_steps = _resolve_step_interval(checkpoint_config.save_steps, total_steps, "save_steps")


def plan_supervised_steps(recipe: str, train_config: "TrainConfig", dataloader: Any) -> int:
    """The optimizer-step budget, with the zero-step fail-fast.

    ``N <= ga`` micro-batches yield 0 optimizer steps (the GA gate lags one step, so a dataset that
    never fills a full lagged window would run forward/backward but NEVER update the model); rather
    than silently run a no-op training, fail with an actionable message. Runs BEFORE build_model so
    we fail before loading heavy weights.
    """

    if train_config.max_steps and train_config.max_steps > 0:
        return train_config.max_steps
    ga = max(1, train_config.gradient_accumulation_steps)
    try:
        micro_per_epoch = len(dataloader)  # micro-batches (already /batch_size) per epoch
    except (TypeError, NotImplementedError):
        micro_per_epoch = 0  # IterableDataset: caller must set max_steps
    steps_per_epoch = math.ceil(micro_per_epoch / ga)
    total_opt_steps = math.ceil(steps_per_epoch * train_config.num_train_epochs)
    if total_opt_steps <= 0:
        raise ValueError(
            f"{recipe}: computed {total_opt_steps} optimizer steps -- the dataloader is too small for "
            f"gradient_accumulation_steps={train_config.gradient_accumulation_steps}, or it is a "
            f"streaming/iterable dataset with no max_steps. Set TrainConfig.max_steps explicitly, or "
            "provide enough data."
        )
    return total_opt_steps


def build_generative_eval(
    *,
    model: Any,
    template: Any,
    model_config: "ModelConfig",
    train_config: "TrainConfig",
    distributed_config: "DistributedConfig",
    template_config: "TemplateConfig",
    output_dir: str,
) -> Optional[GenerativeEval]:
    """Build the resident generative-eval sampler and its inputs; None when the run scores val-loss.

    Per ``TrainConfig.eval_sampler_backend``: 'transformers' (default) wraps the live training module
    (no second weight copy, no sync); 'vllm'/'sglang' place a co-resident engine in the trainer's
    'model' DeviceGroup and weight-sync it through a CheckpointEngineManager (ray mode only --
    validate refuses it otherwise), with the colocate hand-over bracketing each eval run.
    """
    if not train_config.predict_with_generate:
        return None
    from swift.dev.eval import build_task_config, model_name, validate_eval_datasets
    from swift.dev.utils.storage import local_run_dir

    cfg = train_config
    eval_datasets = validate_eval_datasets(cfg.eval_dataset)
    eval_model_id = model_name(model_config)
    # TrainConfig carries no eval_output_dir / eval_num_proc (those belong to ``swift eval``'s
    # EvalConfig): the work dir derives from output_dir, the concurrency is EvalScope's default.
    task_config = build_task_config(
        work_dir=os.path.join(local_run_dir(output_dir), "eval"),
        limit=cfg.eval_limit,
        dataset_args=cfg.eval_dataset_args,
        generation_config=cfg.eval_generation_config,
        extra_eval_args=cfg.extra_eval_args,
    )

    backend = cfg.eval_sampler_backend
    if backend == "transformers":
        from twinkle.sampler import TransformersSampler

        sampler = TransformersSampler(template=template, model=model)
        return GenerativeEval(
            sampler=sampler,
            template=template,
            datasets=eval_datasets,
            model_id=eval_model_id,
            task_config=task_config,
            enter=None,
            exit=None,
        )

    from twinkle.checkpoint_engine import CheckpointEngineManager

    from swift.dev.builder import build_dp_mesh, build_sampler

    # The hand-over sleeps the engine to free the GPU for the trainer, which each backend permits
    # only with its own memory-saver flag on (vLLM: enable_sleep_mode, sglang: enable_memory_saver).
    sleep_arg = "enable_sleep_mode" if backend == "vllm" else "enable_memory_saver"
    sampler = build_sampler(
        model_config,
        backend=backend,
        engine_args={sleep_arg: True},
        template=template,
        # Co-resident in the trainer's 'model' DeviceGroup, carrying the SAME mesh the training
        # model was placed with: an engine slicing inputs on another rank layout would be wrong.
        device_mesh=build_dp_mesh(distributed_config, template_config.sequence_parallel_size),
        remote_group="model",
    )
    # Eval has no RolloutConfig. Sleep at level 1 so the trainer still gets the device back; the
    # manager's colocate sync wakes the weights, pushes them, offloads the trainer and wakes the KV
    # cache (the RL rollout's own sequence, so it cannot drift).
    manager = CheckpointEngineManager(
        model=model,
        sampler=sampler,
        mode="colocate",
        sleep_level=1,
        offload_kwargs={"offload_model": True, "offload_optimizer": True},
    )

    def exit_eval() -> None:
        """Take the device back for the trainer: sleep the engine, then reload the trainer."""
        sampler.sleep(level=1)
        model.reload_to_gpu()

    return GenerativeEval(
        sampler=sampler,
        template=template,
        datasets=eval_datasets,
        model_id=eval_model_id,
        task_config=task_config,
        enter=manager.sync_weights,
        exit=exit_eval,
    )


# The absorbed training infrastructure: the loop cadence helpers, the tracker and the
# single-teacher resolver (was recipe/common).


def filter_perf_actors(candidates: Dict[str, Any]) -> Dict[str, Any]:
    """Keep only the genuine ``@remote_class`` actors from a ``label -> object`` candidate map.

    A dev assembly / loop owns a mix of remote actors and plain in-process objects (a local dataloader, the
    template). ``twinkle.infra`` injects the ``perf_on`` control handle onto every ``@remote_class`` and only
    those, so ``hasattr(handle, 'perf_on')`` is exactly the "is a profileable actor" test -- and
    ``Perf.initialize`` must be handed only actors. Nothing is lost by dropping a plain object: under local
    mode its ``@timed`` spans still land in the one shared driver recorder (labelled ``driver``), and under Ray
    only the actors that own worker ranks have per-rank timings to dump. ``None`` candidates are dropped too, so
    a caller can list every object it might have built without guarding each one.
    """
    return {label: handle for label, handle in candidates.items() if handle is not None and hasattr(handle, "perf_on")}


def flatten_evalscope_report(summary: Any) -> Dict[str, float]:
    """Flatten EvalScope report rows into a ``{metric_name: score}`` dict.

    ``summarize`` returns one report dict per benchmark (an ``evalscope.report.Report`` dump): its
    overall score is keyed by the benchmark ``name``, and each entry in ``metrics`` contributes its
    own name/score. ``metric_for_best_model`` on the generative path names one of these keys, so
    best-model tracking and ``on_evaluate`` read a flat mapping rather than the nested report.

    Rows are read back through ``Report.from_dict`` -- evalscope's single read path -- because the
    serialized shape is schema-versioned: report v2 (evalscope >= 1.11) stores ``metrics`` with
    ``identity`` plus a ``primary_metric_identity`` instead of the v1 convenience ``score``/``name``
    keys, and the model's compat properties (``Report.score``, ``Metric.name``) resolve both shapes.
    Hand-picking the v1 keys off a v2 dump silently yielded an EMPTY mapping, leaving best-model
    tracking blind on every Native eval.
    """
    from evalscope.report.report import Report

    flat: Dict[str, float] = {}
    for row in summary or []:
        if not isinstance(row, dict):
            continue
        report = Report.from_dict(row)
        if report.score is not None:
            flat[str(report.name)] = float(report.score)
        for metric in report.metrics:
            if metric.score is not None:
                flat[str(metric.name)] = float(metric.score)
    return flat


def evaluate_loss(
    model: Any,
    eval_dataloader: Any,
    *,
    eval_iters: int,
    manual_gc: bool,
    manual_gc_eval: bool,
    micro_step_kwargs: Callable[..., Dict[str, Any]],
    global_step: int,
    micro_batch_size: Optional[int] = 1,
    eval_group_size: int = 1,
) -> Optional[dict]:
    """Val-loss eval: the normalized per-token loss over eval_dataloader (None if there is none).

    Mirrors the train metric path on the eval side: each val batch runs ``forward_only`` (no grad)
    then ``calculate_loss`` (fills this batch's loss); a final ``calculate_metric(False)`` aggregates
    and resets. Megatron already produced the loss inside forward_only -- its ``calculate_loss``
    is a no-op returning inf; the metric state is already populated.

    ``eval_group_size`` batches N dataloader batches into one forward call (1 = the historic
    one-batch-per-call). N > 1 serves Megatron's VPP scheduler, which rejects a forward whose
    micro-batch count is below PP or not a multiple of it (each dataloader batch is one
    micro-batch here); training groups by GA, so GA is the batch count the schedule already
    proved schedulable. A trailing partial group cannot satisfy that floor and is dropped:
    eval is a sampled estimate, and padding would double-count the padded rows in the
    per-token loss.

    ``micro_batch_size=None`` submits each eval batch as one whole forward -- required for
    tasks the forward-only micro-batcher cannot split at sample level (record-level labels,
    one-record-to-many-sequence expansions) and for packed eval rows (the task set lives in
    ``supervised.py``'s ``_WHOLE_BATCH_EVAL_TASKS``).
    """
    if eval_dataloader is None:
        return None
    if manual_gc and manual_gc_eval:
        import gc

        gc.collect()

    def _forward(chunk: list) -> None:
        kwargs = micro_step_kwargs(chunk, micro_batch_size=micro_batch_size)
        model.forward_only(**kwargs)
        # Transformers computes the loss here from the recorded forward; Megatron reports
        # the loss its fused forward already produced. The return value is unused either way.
        # The loss INPUTS ride in the call kwargs, not in the recorded inputs/outputs: an offline
        # preference batch carries ref_logps (and KTO label/z_kl) alongside `inputs`.
        # forward_backward hands its own **kwargs to both forward and calculate_loss, so eval must
        # hand over the same ones -- calling calculate_loss() bare dropped ref_logps and every
        # offline DPO eval raised "DPO requires ref_logps unless reference_free=True".
        # What must NOT ride along is the forward's own shaping/planning: `task` selects the readout
        # and `micro_batch_size` plans the split (both added by sft's `_supervised_micro_kwargs`).
        # No loss consumes either -- locally they were passed through and ignored -- but the remote
        # calculate_loss body is an AdapterRequest, which declares neither and has no passthrough,
        # so mirroring them made every remote seq_cls/reranker eval raise
        # "AdapterRequest has no field 'task'/'micro_batch_size'".
        model.calculate_loss(
            **{k: v for k, v in kwargs.items() if k not in ("inputs", "task", "micro_batch_size")})

    group: list = []
    consumed = 0
    for index, batch in enumerate(eval_dataloader):
        if eval_iters > 0 and index >= eval_iters:
            break
        group.extend(batch)
        consumed += 1
        if consumed == eval_group_size:
            _forward(group)
            group, consumed = [], 0
    if group:
        if eval_group_size > 1:
            logger.warning(
                f"Dropped {len(group)} trailing eval sample(s): a partial group of "
                f"{consumed} batch(es) cannot fill the {eval_group_size}-micro-batch forward "
                "that the megatron VPP schedule requires."
            )
        else:
            _forward(group)
    metrics = model.calculate_metric(is_training=False)
    result = {"step": global_step}
    if metrics.get("loss") is not None:
        result["eval_loss"] = float(metrics["loss"])
    for key, value in metrics.items():
        if key.startswith("loss_"):
            result[f"eval_{key}"] = float(value)
        elif key != "loss":
            # Non-loss metrics (decision's acc/record_acc/ece, or a task head's own component)
            # pass through under an eval_ prefix. Values that are already numeric stay numeric so
            # best-model tracking can compare them; formatted strings ('0.9000', '-') ride along
            # verbatim -- forcing them through float() would crash the eval loop.
            try:
                result[f"eval_{key}"] = float(value)
            except (TypeError, ValueError):
                result[f"eval_{key}"] = value
    if manual_gc and manual_gc_eval:
        import gc

        gc.collect(0)
    return result


def evaluate_generate(generative: Optional[GenerativeEval], *, global_step: int) -> Optional[dict]:
    """Generative eval: run an EvalScope benchmark over the resident sampler (None if unwired).

    Only rank 0 drives EvalScope (a single process owns the report files); the other ranks wait at a
    barrier so the next training step stays collective-safe. ``enter``/``exit`` bracket the run with
    the weight-sync + memory schedule for a co-resident vllm/sglang engine; they run on every rank
    (under ray the driver drives the remote workers, under torchrun they are collective).
    """
    if generative is None:
        return None
    import torch.distributed as dist

    from swift.dev.eval import run_evaluator

    distributed = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    is_main = (not distributed) or dist.get_rank() == 0
    result: Dict[str, Any] = {"step": global_step}
    if generative.enter is not None:
        generative.enter()
    try:
        if is_main:
            summary = run_evaluator(
                generative.sampler,
                generative.template,
                datasets=generative.datasets,
                model_id=generative.model_id,
                task_config=generative.task_config,
            )
            result.update(flatten_evalscope_report(summary))
            result["eval_report"] = summary
        if distributed:
            dist.barrier()
    finally:
        if generative.exit is not None:
            generative.exit()
    return result


def track_best(
    metrics: dict,
    best: Tuple[Optional[float], int, Optional[str]],
    *,
    metric_for_best_model: Optional[str],
    greater_is_better: bool,
    global_step: int,
    output_dir: str,
) -> Tuple[Optional[float], int, Optional[str]]:
    """Update the ``(best_metric, best_step, best_ckpt)`` triple when the watched metric improves."""
    best_metric, best_step, best_ckpt = best
    if not metric_for_best_model:
        return best
    value = metrics.get(metric_for_best_model)
    if value is None:
        logger.warning(
            f"metric_for_best_model={metric_for_best_model!r} was not produced by this eval "
            f"(got {sorted(key for key in metrics if key != 'step')}); best-model tracking "
            "skipped for this pass."
        )
        return best
    value = float(value)
    improved = best_metric is None or (value > best_metric if greater_is_better else value < best_metric)
    if improved:
        return value, global_step, os.path.join(output_dir, f"checkpoint-{global_step}")
    return best


def load_best_model(
    model: Any,
    best_ckpt: Optional[str],
    *,
    metric_for_best_model: Optional[str],
    best_metric: Optional[float],
    best_step: int,
    adapter_name: Optional[str],
) -> None:
    """Reload the best checkpoint at train end (the caller gates on load_best_model_at_end)."""
    if not best_ckpt:
        logger.warning(
            "load_best_model_at_end is set but no eval produced metric_for_best_model; keeping the final weights."
        )
        return
    if not os.path.isdir(best_ckpt):
        raise FileNotFoundError(
            f"load_best_model_at_end wants {best_ckpt} (best {metric_for_best_model}="
            f"{best_metric} at step {best_step}), but it does not exist: save_steps must align "
            "with eval_steps so the best step is checkpointed, and save_total_limit must not have "
            "pruned it."
        )
    logger.info(
        f"load_best_model_at_end: reloading best checkpoint {best_ckpt} "
        f"({metric_for_best_model}={best_metric} at step {best_step})."
    )
    # LoRA checkpoints reload through their adapter group, so load() targets it rather than the
    # full-parameter weights.
    kwargs = {"adapter_name": adapter_name} if adapter_name else {}
    model.load(best_ckpt, **kwargs)


def num_optimizer_steps(num_micro_batches: int, gradient_accumulation_steps: int) -> int:
    """Optimizer-update count for a given number of micro-batches under twinkle GA.

    twinkle's do_grad_sync fires at cur_step = ga, 2*ga, ... (every COMPLETE accumulation window;
    the one-micro-step lag was removed in twinkle ad08e5b1, #361 "synchronize gradients on completed
    accumulation steps"), so over N micro-batches the number of optimizer steps is floor(N/ga).
    Used to size the LR scheduler's num_training_steps so it matches the actual number of steps taken.

    No production caller today: every recipe runs ga=1 and sizes the scheduler horizon via
    plan_supervised_steps / the rollout step budget instead. The contract only bites at
    MODEL-LEVEL ga>1, and this function stays as that contract's oracle (the alignment tests
    pin configure_optimizer's num_training_steps against it).
    """
    ga = max(1, gradient_accumulation_steps)
    return num_micro_batches // ga


def backend_owns_gradient_accumulation(model) -> bool:
    """True when the backend's ``forward_backward`` internalizes gradient accumulation.

    The webui train_step component forks on exactly this axis: most backends (transformers) leave
    the micro-batch schedule to the caller -- one micro-batch per ``forward_backward``, the
    optimizer stepped every ga-th call -- while a backend that owns its own schedule needs the
    caller to instead group the ga batches and call ``forward_backward`` once per optimizer step;
    in dev that is Megatron, whose 1F1B pipeline derives GA from the length of the micro-batch
    LIST it is handed. A future such backend (e.g. torchtitan/veomni running pipeline parallelism)
    is recognized HERE, so the dispatch stays a two-way fork on this capability rather than
    growing a branch per backend name. (The recipe loops moved this fork down into twinkle with
    the micro-batch rework; this copy serves the webui component, which still schedules
    driver-side -- see webui/components/training.py.)
    """
    try:
        from twinkle.model.megatron import MegatronModel
    except Exception:
        return False
    return isinstance(model, MegatronModel)


def is_grad_sync_boundary(micro_step: int, gradient_accumulation_steps: int) -> bool:
    """Whether ``micro_step`` is an optimizer-update boundary, computed driver-side.

    Replicates twinkle's ``OptimizerGroup.do_grad_sync`` (a pure function of ``cur_step`` and the
    accumulation size: boundary when ga==1, else at every complete window cur_step = ga, 2ga, ...;
    the one-micro-step lag was removed in twinkle ad08e5b1) using the caller's own ``micro_step``
    as ``cur_step``. Module-level because the optimizer group lives on the WORKERS: under Ray the
    driver-side model is a proxy with no such attribute, so the webui component's loop must derive
    the boundary here instead of reaching into the proxy.
    """
    ga = gradient_accumulation_steps
    return ga == 1 or (micro_step > 0 and micro_step % ga == 0)


def start_manual_gc(enabled: bool) -> Optional[bool]:
    """Disable automatic GC for a training loop and perform one full collection."""
    if not enabled:
        return None
    import gc

    was_enabled = gc.isenabled()
    gc.disable()
    gc.collect()
    return was_enabled


def collect_manual_gc(enabled: bool, interval: int, step: int) -> None:
    """Run the configured periodic full collection after an optimizer step."""
    if enabled and interval and step % interval == 0:
        import gc

        gc.collect()


def collect_empty_cache(model: "TrainableModel", interval: Optional[int], step: int) -> None:
    """Release the device caching allocator every ``interval`` optimizer steps (torch_empty_cache_steps).

    A remote model call, not a driver-local ``torch.cuda.empty_cache()``: under Ray the loop runs on the
    driver while the tensors live on the workers, so the release has to be dispatched to them (the model
    method is ``dispatch='all'``). None/0 disables it.
    """
    if interval and step % interval == 0:
        model.empty_cache()


def finish_manual_gc(was_enabled: Optional[bool]) -> None:
    """Restore the interpreter's automatic-GC state after a loop exits."""
    if was_enabled:
        import gc

        gc.enable()


def save_training_checkpoint(
    model: "TrainableModel",
    name: str,
    *,
    output_dir: str,
    consumed_train_samples: int = 0,
    component_states: Optional[Dict[str, dict]] = None,
    no_save_optim: bool = False,
    no_save_rng: bool = False,
    safe_serialization: bool = True,
    max_shard_size: str = "5GB",
    save_total_limit: Optional[int] = None,
    async_save: bool = False,
    requantize_source: Optional[str] = None,
) -> str:
    """Save one trainable model, then retain only the newest numbered/final checkpoints."""
    kwargs = {
        "consumed_train_samples": consumed_train_samples,
        "component_states": component_states or {},
        "safe_serialization": safe_serialization,
        "max_shard_size": max_shard_size,
        "save_total_limit": save_total_limit,
        # TransformersModel accepts extra save kwargs; MegatronModel consumes this one.
        "no_save_rng": no_save_rng,
        "async_save": async_save,
    }
    model.save(name, output_dir=output_dir, save_optimizer=not no_save_optim, **kwargs)
    ckpt_dir = os.path.join(output_dir, name)
    if requantize_source is not None:
        # A full-parameter BF16 export of a packed source is not loadable by the packed
        # rollout engine (DeepSeek-V4's FlashMLA o_proj reads FP8 weight_scale_inv).
        # Restore the source's packed format in place, using the trained weights.
        from twinkle.sampler.vllm_sampler.quant_sync.requantize import requantize_checkpoint

        requantize_checkpoint(ckpt_dir, requantize_source)
    return ckpt_dir


_SUPPORTED_REPORTERS = frozenset({"tensorboard", "wandb", "swanlab"})


_SECRET_FIELDS = {"swanlab_token", "swanlab_secret", "swanlab_webhook_url"}


def _coerce_scalar(value: Any) -> Optional[float]:
    """Coerce one metric value to a finite number for scalar logging, or None when it is not numeric.

    twinkle.metric components format many of their outputs as fixed-precision strings -- LossMetric's
    ``loss``/``grad_norm``, DPOMetric's ``rewards/*`` and ``logps/*``, EmbeddingMetric's ``pos_sim`` -- so a
    plain ``isinstance(value, (int, float))`` filter would drop every one of them from the scalar backends.
    This reuses twinkle's own numeric parser (it already handles int/float/numeric-string/``tensor(...)``)
    and strips a trailing ``%`` so DPOMetric's ``rewards/accuracies`` (``'85.0%'``) logs as ``85.0``.
    """
    from twinkle.metric.reporting import _finite_number

    if isinstance(value, str):
        text = value.strip()
        if text.endswith("%"):
            text = text[:-1]
        return _finite_number(text)
    return _finite_number(value)


def normalize_metric_values(metrics: Dict[str, Any]) -> Dict[str, Any]:
    """Coerce display strings to numbers, keeping genuinely textual values.

    A recipe's extra metrics are a mixed dict: PPO's critic objective arrives as LossMetric's display
    string ``'0.89551'`` beside genuinely textual telemetry such as ``speed='0.36 iters/s'``, and a
    component's own dict carries the same mix -- ``TrainMetric`` formats both ``total time elapse`` and
    ``speed`` as strings. Dropping the non-numeric half would silently lose that telemetry, so anything
    that is not a pure number passes through untouched; the reporter files it under
    ``attributes.non_numeric_values`` instead of the numeric table. Without this the persisted
    ``metrics.jsonl`` carries the SAME conceptual quantity as a float under one key (the policy's
    ``loss``, re-pinned by the loop) and as a string under another (``value_loss``), which breaks any
    consumer that reads the file as a numeric table.
    """
    result: Dict[str, Any] = {}
    for key, value in metrics.items():
        number = _coerce_scalar(value)
        result[key] = value if number is None else number
    return result


def _raw_metric_value(value: Any) -> Any:
    """Adapt legacy percentages; leave all other normalization to Twinkle."""
    if isinstance(value, str) and value.strip().endswith("%"):
        number = _coerce_scalar(value)
        if number is not None:
            return number
    return value


class RunTracker:
    """Own tracker setup, metric writes, and teardown for one training loop."""

    def __init__(self, config: Optional["LoggingConfig"], output_dir: str):
        self.config = config
        self.output_dir = output_dir
        self._writers: Dict[str, Any] = {}
        self._loss_total = 0.0
        self._loss_count = 0
        self._logged_prompts = set()
        import uuid

        from twinkle.metric import create_metrics_reporter

        self.run_id = uuid.uuid4().hex
        self._metric_reporter = (
            create_metrics_reporter(
                {
                    "jsonl": {
                        "path": os.path.join(output_dir, "metrics_raw.jsonl"),
                        "summary_path": os.path.join(output_dir, "summary.json"),
                        "append": True,
                        "batch_size": 1,
                    }
                },
                run_id=self.run_id,
            )
            if _is_main_process()
            else None
        )
        if config is None or not _is_main_process():
            return
        reporters = {name.lower() for name in config.report_to}
        reporters.discard("none")
        unknown = reporters - _SUPPORTED_REPORTERS
        if unknown:
            raise ValueError(
                f'Unsupported report_to values: {sorted(unknown)}. Supported: {sorted(_SUPPORTED_REPORTERS)} or "none".'
            )
        for reporter in sorted(reporters):
            getattr(self, f"_setup_{reporter}")()

    def should_log(self, step: int, *, epoch_end: bool = False) -> bool:
        if self.config is None or self.config.logging_strategy == "no":
            return False
        if self.config.logging_strategy == "epoch":
            return epoch_end
        return bool(
            (self.config.logging_first_step and step == 1)
            or (self.config.logging_steps and step % self.config.logging_steps == 0)
        )

    def record(self, record) -> None:
        """Send a typed observation through the existing metric output pipeline."""
        if self._metric_reporter is not None:
            if record.context_key is None:
                record = replace(record, context_key=self.run_id)
            self._metric_reporter.record(record)

    def log(
        self, metrics: Dict[str, Any], step: int, *, epoch_end: bool = False, persist: bool = True, stage: str = "train"
    ) -> Dict[str, Any]:
        """Filter and write one metric record; returns the record actually emitted.

        ``persist=False`` fans the record out to the console and the tensorboard/wandb/swanlab writers
        without writing it to the metric reporter again. The epoch-end call needs exactly that: with
        ``logging_strategy='epoch'`` it is the only point where ``should_log`` is true, so it is what
        emits the epoch-boundary line, but the observation it carries was already persisted by the step
        that produced it. Persisting it a second time wrote a byte-identical duplicate at the final
        optimizer step of every run, which made that step's interval ambiguous and so made segmented
        timing unjudgeable from the persisted metrics.

        Declaring the re-emission at the call site is what makes this safe: no deduplication key is
        needed, and none would work. Two train observations at the same ``optimizer_step`` (a
        re-emission and a genuinely new one) are indistinguishable by step, and comparing values would
        be worse still: two steps whose metrics happen to be equal are a legitimate outcome, not a
        duplicate. Evaluation observations carry ``stage='evaluation'`` so they never masquerade as
        train records in the persisted stream.
        """
        filtered = self._filter_metrics(metrics)
        if self._metric_reporter is not None and persist:
            from twinkle.metric import MetricRecord

            # Twinkle normalizes scalars and preserves other raw observations in
            # attributes. Only percentage strings need Swift's legacy conversion.
            raw = {key: _raw_metric_value(value) for key, value in metrics.items()}
            self.record(
                MetricRecord(stage=stage, optimizer_step=step, values=raw, attributes={"step_unit": "optimizer_update"})
            )
        if not self.should_log(step, epoch_end=epoch_end):
            return filtered
        scalars = {}
        for key, value in filtered.items():
            if key == "step":
                continue
            number = _coerce_scalar(value)
            if number is not None:
                scalars[key] = number
        writer = self._writers.get("tensorboard")
        if writer is not None:
            for key, value in scalars.items():
                writer.add_scalar(key, value, step)
        writer = self._writers.get("wandb")
        if writer is not None:
            writer.log(scalars, step=step)
        writer = self._writers.get("swanlab")
        if writer is not None:
            writer.log(scalars, step=step)
        return filtered

    @property
    def logs_prompts(self) -> bool:
        """Whether :meth:`log_prompts` writes anything (W&B unique-prompt logging is on)."""
        return bool(self.config and self.config.wandb_log_unique_prompts and self._writers.get("wandb") is not None)

    def log_prompts(self, rows: Iterable[Tuple[Any, str]], step: int) -> None:
        """Log each distinct ``(prompt, completion)`` pair once when W&B prompt logging is enabled."""
        if not self.logs_prompts:
            return
        writer = self._writers["wandb"]
        table = []
        for prompt, completion in rows:
            prompt_key = json.dumps(prompt, ensure_ascii=False, sort_keys=True, default=str)
            if prompt_key in self._logged_prompts:
                continue
            self._logged_prompts.add(prompt_key)
            table.append([prompt_key, completion])
        if table:
            writer.log({"completions": writer.Table(columns=["prompt", "completion"], data=table)}, step=step)

    def close(self) -> None:
        if self._metric_reporter is not None:
            self._metric_reporter.close()
        writer = self._writers.get("tensorboard")
        if writer is not None:
            writer.close()
        writer = self._writers.get("wandb")
        if writer is not None:
            writer.finish()
        writer = self._writers.get("swanlab")
        if writer is not None:
            finish = getattr(writer, "finish", None)
            if finish is not None:
                finish()
        self._writers.clear()

    def _filter_metrics(self, metrics: Dict[str, Any]) -> Dict[str, Any]:
        result = dict(metrics)
        loss = result.get("loss")
        if isinstance(loss, (int, float)):
            if math.isfinite(loss):
                self._loss_total += float(loss)
                self._loss_count += 1
            elif self.config is not None and self.config.logging_nan_inf_filter and self._loss_count:
                result["loss"] = self._loss_total / self._loss_count
        return result

    def _setup_tensorboard(self) -> None:
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError as exc:
            raise ImportError("report_to includes tensorboard; install tensorboard to enable it.") from exc
        config = self.config
        log_dir = config.tensorboard_dir or config.logging_dir or os.path.join(self.output_dir, "runs")
        self._writers["tensorboard"] = SummaryWriter(log_dir=log_dir, max_queue=config.tensorboard_queue_size)

    def _setup_wandb(self) -> None:
        try:
            import wandb
        except ImportError as exc:
            raise ImportError("report_to includes wandb; install wandb to enable it.") from exc
        config = self.config
        wandb.init(
            dir=config.logging_dir or self.output_dir,
            name=config.wandb_exp_name or config.run_name,
            project=config.wandb_project,
            config=_public_config(config),
        )
        self._writers["wandb"] = wandb

    def _setup_swanlab(self) -> None:
        try:
            import swanlab
        except ImportError as exc:
            raise ImportError("report_to includes swanlab; install swanlab to enable it.") from exc
        config = self.config
        if config.swanlab_token:
            swanlab.login(config.swanlab_token)
        _register_swanlab_notification(swanlab, config)
        swanlab.init(
            project=config.swanlab_project,
            workspace=config.swanlab_workspace,
            experiment_name=config.swanlab_exp_name or config.run_name,
            logdir=config.logging_dir or self.output_dir,
            mode=config.swanlab_mode,
            config=_public_config(config),
        )
        self._writers["swanlab"] = swanlab


def _is_main_process() -> bool:
    return int(os.environ.get("RANK", "0")) == 0


def _public_config(config: "LoggingConfig") -> Dict[str, Any]:
    return {key: value for key, value in asdict(config).items() if key not in _SECRET_FIELDS}


def _register_swanlab_notification(swanlab: Any, config: "LoggingConfig") -> None:
    method = config.swanlab_notification_method
    if method is None:
        return
    from swanlab.plugin.notification import (
        DingTalkCallback,
        DiscordCallback,
        EmailCallback,
        LarkCallback,
        SlackCallback,
        WXWorkCallback,
    )

    callbacks = {
        "dingtalk": DingTalkCallback,
        "discord": DiscordCallback,
        "email": EmailCallback,
        "lark": LarkCallback,
        "slack": SlackCallback,
        "wxwork": WXWorkCallback,
    }
    callback_cls = callbacks.get(method)
    if callback_cls is None:
        raise ValueError(f"Unsupported swanlab_notification_method: {method!r}. Supported: {sorted(callbacks)}.")
    if method == "email":
        required: Iterable[Optional[Any]] = (
            config.swanlab_sender_email,
            config.swanlab_receiver_email,
            config.swanlab_smtp_server,
            config.swanlab_smtp_port,
        )
        if not all(required):
            raise ValueError(
                "SwanLab email notification requires sender_email, receiver_email, smtp_server, and smtp_port."
            )
        callback = callback_cls(
            sender_email=config.swanlab_sender_email,
            receiver_email=config.swanlab_receiver_email,
            password=config.swanlab_secret,
            smtp_server=config.swanlab_smtp_server,
            port=config.swanlab_smtp_port,
            language=config.swanlab_email_language,
        )
    else:
        callback = callback_cls(webhook_url=config.swanlab_webhook_url, secret=config.swanlab_secret)
    swanlab.register_callbacks([callback])


def single_teacher_id(teacher_model: Optional[List[str]], *, algo: str) -> Optional[str]:
    """Resolve the one teacher id a single-teacher algorithm distils from, or ``None`` for no teacher.

    ``RLConfig.teacher_model`` is a list (shared with MOPD, which distils from K teachers); GKD/OPSD and
    GRPO's RLSD/SDAR take exactly one. ``None``/empty passes through so the caller applies its own
    no-teacher semantics (self-distillation, or its own error); more than one is rejected here rather than
    silently training on the first and ignoring the rest.
    """
    if not teacher_model:
        return None
    if len(teacher_model) != 1:
        raise ValueError(
            f"{algo} distils from a single teacher but RLConfig.teacher_model has "
            f"{len(teacher_model)} entries ({list(teacher_model)}); pass exactly one, or use "
            "--rl_type mopd to distil from multiple teachers."
        )
    return teacher_model[0]


def save_final_checkpoint(model: Any, save: Callable[..., str], *, enabled: bool) -> Optional[str]:
    """Flush asynchronous writes before the optional synchronous final checkpoint."""
    if enabled:
        # The final save is synchronous, and its args.json must land after every earlier
        # checkpoint's background write finished. The remote handle has no background writer
        # (each client save blocks to the terminal state), so the wait is a no-op there.
        wait_async = getattr(model, "wait_async_saves", None)
        if callable(wait_async):
            wait_async()
        return save("checkpoint-final", is_final=True)
    return None


class Checkpointer:
    """One run's checkpoint writes for a hand-written loop.

    Binds the save knobs, the model and the ``StepState`` once, so the loop only hands ``ckpts.save``
    to :meth:`StepState.end_step` and never re-derives them. The data position saved with every
    checkpoint comes from ``component_states`` when given (the online family), else from the
    dataloader's own state (the offline family).
    """

    def __init__(
        self,
        model: Any,
        state: "StepState",
        checkpoint_config: Optional["CheckpointConfig"],
        dataset_config: Optional["DatasetConfig"],
        distributed_config: "DistributedConfig",
        tuner_config: Optional["TunerConfig"],
        *,
        output_dir: str,
        dataloader: Any = None,
        component_states: Optional[Callable[[], Dict[str, dict]]] = None,
    ) -> None:
        self.model, self.state = model, state
        self.knobs = build_save_knobs(
            checkpoint_config, dataset_config, distributed_config, tuner_config, output_dir=output_dir
        )
        self._dataloader = dataloader
        self._component_states = component_states

    def save(self, name: str, is_final: bool = False) -> str:
        """One training checkpoint: the twinkle-native write, the converted adapter, the hub push."""
        state = self.state
        state.publish_state()
        if self._component_states is not None:
            consumed, components = state.global_step, self._component_states()
        else:
            # Under ray the dataloader is a proxy: its position is only readable via the remote call.
            get_state = getattr(self._dataloader, "get_state", None)
            dataloader_state = get_state() if get_state is not None else {}
            consumed = int(dataloader_state.get("consumed_train_samples", 0))
            components = {"dataloader": dataloader_state}
        return save_training_step(
            self.model,
            state.handler,
            name,
            self.knobs,
            consumed_train_samples=consumed,
            component_states=components,
            is_final=is_final,
        )

    def snapshot_initial_adapter(self) -> None:
        """Before any training step: a base-modifying LoRA init (pissa ...) needs its initial snapshot."""
        snapshot_initial_adapter(self.model, self.knobs.initial_adapter_dir)

    def final(self, enabled: bool = True) -> Optional[str]:
        """The synchronous final checkpoint, after every asynchronous write is flushed."""
        return save_final_checkpoint(self.model, self.save, enabled=enabled)
