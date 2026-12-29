#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Qwen3.6-27B Swift/MSM aligned training bridge.

Transparent framework bridge:
  * ms-swift supplies SftArguments / HF Seq2SeqTrainer control loop.
  * MindSpeed-MM supplies the model, seven-class FSDP2 plan, optimizer,
    scheduler, dataset/dataloader, loss, recompute/activation-offload and
    AscendC operator path.
The purpose is a per-step performance comparison where data, model, FSDP2,
optimizer, schedule and recompute policy are the same.  This is deliberately
not a stock Swift training recipe; report it as an aligned framework bridge.

Run under torchrun; the launcher supplies RANK/WORLD_SIZE/LOCAL_RANK.  A dry
run (ALIGNED_DRY_RUN=1) parses both sides and prints their effective settings
without building either trainer.
"""
import gc
import json
import os
import random
import sys
import time

import numpy as np


# ---------------------------------------------------------------------------
# Optional measurement basis.  Tokens/step depends on the dataset and the
# collator, so it is not defaulted here.  When ALIGNED_TOKENS_PER_STEP and
# ALIGNED_N_PARAM are both set, each step log also reports tokens/s and a 6ND
# MFU approximation.  The peak values are the Cube+Vector reference peaks of
# the validated Ascend 950DT setup and are unused otherwise.
# ---------------------------------------------------------------------------
TOKENS_PER_STEP = float(os.environ.get("ALIGNED_TOKENS_PER_STEP", "0") or "0")
N_LM = int(os.environ.get("ALIGNED_N_PARAM", "0") or "0")
PEAK_MIX = 486.354e12
PEAK_CUBE = 432.0e12
RANK = int(os.environ.get("RANK", "0"))
_PHASE_DIAG = os.environ.get("ALIGNED_PHASE_DIAG", "0") == "1"


def log0(*args, **kwargs):
    if RANK == 0:
        print(*args, flush=True, **kwargs)


def log(*args, **kwargs):
    print(f"[rank{RANK}]", *args, flush=True, **kwargs)


def _diag_reset(tr):
    """Start a per-step phase breakdown; no-op unless ALIGNED_PHASE_DIAG=1."""
    if not _PHASE_DIAG:
        return
    tr._aligned_phase = {}
    try:
        torch.npu.synchronize()
    except Exception:
        pass
    tr._aligned_phase["_last"] = time.perf_counter()


def _diag_tick(tr, phase):
    """Close one phase interval; sync makes device work visible to host time."""
    if not _PHASE_DIAG:
        return
    try:
        torch.npu.synchronize()
    except Exception:
        pass
    now = time.perf_counter()
    d = tr._aligned_phase
    last = d.get("_last")
    if last is not None and phase:
        d[phase] = d.get(phase, 0.0) + (now - last)
    d["_last"] = now


# Environment has to be set before importing Swift / MSM.
os.environ.setdefault("NON_MEGATRON", "true")
os.environ.setdefault("ACCELERATE_BYPASS_DEVICE_MAP", "true")
os.environ.setdefault("HCCL_IF_BASE_PORT", "20000")
os.environ.setdefault("HCCL_CONNECT_TIMEOUT", "500")
os.environ.setdefault("PYTHONUNBUFFERED", "1")
# This example uses the v4 SftArguments / Seq2SeqTrainer control loop.
os.environ["USE_SWIFT_V5"] = "0"


def _require_env(name):
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f"{name} must be set")
    return value


_SWIFT_ROOT = os.environ.get("SWIFT_ROOT") or os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../../../..")
)
_MSM_ROOT = _require_env("MSM_ROOT")
for _p in (_SWIFT_ROOT, _MSM_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _env_positive_int(name, default):
    value = int(os.environ.get(name, str(default)))
    if value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value}")
    return value


BRIDGE_MBS = _env_positive_int("MBS", 2)
BRIDGE_GA = _env_positive_int("GA", 1)
TRAIN_STEPS = _env_positive_int("STEPS", 10)
MAX_SEQ = _env_positive_int("SEQ", 16384)
WORLD_SIZE = _env_positive_int("WORLD_SIZE", 1)


def _argv():
    model = _require_env("MODEL")
    dataset = _require_env("DATASET")
    out_dir = _require_env("OUTPUT_DIR")
    steps = TRAIN_STEPS
    seq = MAX_SEQ
    fsdp_json = os.environ.get(
        "FSDP_CONFIG",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "aligned_fsdp2.json"),
    )
    return [
        "--model", model,
        "--dataset", dataset,
        "--output_dir", out_dir,
        "--max_steps", str(steps),
        "--max_length", str(seq),
        "--truncation_strategy", "right",
        "--max_pixels", "262144",
        "--fsdp", fsdp_json,
        "--max_grad_norm", "0.0",
        "--optim", "adamw_torch_fused",
        "--dataloader_num_workers", "0",
        "--dataloader_pin_memory", "false",
        "--dataloader_drop_last", "true",
        "--dataset_num_proc", "1",
        "--dataset_shuffle", "true",
        "--train_dataloader_shuffle", "true",
        "--gradient_checkpointing", "false",
        "--load_from_cache_file", "false",
        "--template", "qwen3_5",
        "--tuner_type", "full",
        "--freeze_vit", "false",
        "--freeze_aligner", "false",
        "--enable_thinking", "false",
        "--torch_dtype", "bfloat16",
        "--add_version", "false",
        "--save_strategy", "no",
        "--eval_strategy", "no",
        "--report_to", "none",
        "--logging_steps", "1000000000",
        "--do_train", "true",
        "--disable_tqdm", "true",
        "--remove_unused_columns", "false",
        "--enable_npu_model_patch", "false",
        "--per_device_train_batch_size", str(BRIDGE_MBS),
        "--gradient_accumulation_steps", str(BRIDGE_GA),
        "--learning_rate", "1e-5",
        "--lr_scheduler_type", "cosine",
        "--warmup_ratio", "0.1",
        "--weight_decay", "0.0",
        "--seed", "42",
        "--data_seed", "42",
        "--num_train_epochs", "1",
        "--adam_beta1", "0.9",
        "--adam_beta2", "0.999",
        "--adam_epsilon", "1e-8",
    ]


# Swift parses raw sys.argv once at import to decide whether to install its
# NPU model patch.  Suppress that patch only; Swift's env/FSDP patches remain.
sys.argv = [sys.argv[0], "--enable_npu_model_patch", "false"]

import torch  # noqa: E402
import torch_npu  # noqa: E402,F401
import fla_npu  # noqa: E402,F401  (registers AscendC OPP custom ops)

# Swift's SftArguments calls _init_device only when is_dist() is true, and its
# own __post_init__ validates bf16/gpu support before the training loop.  Bind
# the NPU explicitly before importing Swift, exactly like the legacy NPU entry.
# (torchrun does not initialize the process group; dist.is_initialized() is
# still false when SftArguments is constructed.)
torch.npu.set_device(int(os.environ.get("LOCAL_RANK", "0")))

# The prebuilt fla_npu wheel exposes its AscendC GDN ops as ctypes entries;
# MindSpeed-MM calls them through torch.ops.npu.  Register the direct entries
# before MindSpeed-MM uses them.  Without this layer the AscendC GDN path
# cannot resolve npu_recompute_w_u_fwd.
_TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)
import msm_flanpu_compat  # noqa: E402
msm_flanpu_compat.install()


def _install_identity_fsdp_prepare():
    """Accelerate's stock FSDP2 prepare cannot handle MSM's meta-built 27B
    model + authoritative FSDP2 plan.  MSM has already wrapped the model, so
    Accelerator.prepare must be a transparent pass-through for model/optimizer.
    Swift patches this method at import; install our identity after Swift.
    """
    from accelerate import Accelerator

    def _identity_prepare_fsdp2(self, *args, **kwargs):
        if kwargs:
            raise TypeError(f"unexpected kwargs for _prepare_fsdp2: {sorted(kwargs)}")
        # accelerate expects the tuple of prepared objects; return all inputs.
        return tuple(args)

    Accelerator._prepare_fsdp2 = _identity_prepare_fsdp2

    import torch.distributed as dist

    # MSM's top-level FSDP2 module has no .module; HF's helper would try to
    # register generate on an FSDP2 root.  It is irrelevant to training.
    dist.fsdp.register_fsdp_forward_method = lambda *a, **k: None


def _force_hf_args(hf_args, fsdp_json, steps, out_dir, task):
    # The loop is driven by MSM's TrainEngine-equivalent; all HF training
    # behaviours that would double-apply are disabled here.
    hf_args.max_grad_norm = 0.0
    hf_args.logging_nan_inf_filter = False
    hf_args.logging_steps = 10 ** 9
    hf_args.report_to = []
    hf_args.save_strategy = "no"
    hf_args.eval_strategy = "no"
    if hasattr(hf_args, "evaluation_strategy"):
        hf_args.evaluation_strategy = "no"
    hf_args.do_train = True
    hf_args.max_steps = int(steps)
    hf_args.num_train_epochs = 1
    hf_args.per_device_train_batch_size = BRIDGE_MBS
    hf_args.gradient_accumulation_steps = BRIDGE_GA
    hf_args.seed = 42
    hf_args.data_seed = 42
    hf_args.learning_rate = 1e-5
    hf_args.lr_scheduler_type = "cosine"
    hf_args.warmup_ratio = 0.1
    hf_args.weight_decay = 0.0
    hf_args.adam_beta1 = 0.9
    hf_args.adam_beta2 = 0.999
    hf_args.adam_epsilon = 1e-8
    hf_args.optim = "adamw_torch_fused"
    hf_args.output_dir = out_dir
    hf_args.run_name = task
    hf_args.disable_tqdm = True
    hf_args.remove_unused_columns = False
    hf_args.dataloader_num_workers = 0
    hf_args.dataloader_pin_memory = False
    hf_args.dataloader_drop_last = True
    hf_args.include_num_input_tokens_seen = "no"
    # transformers 5.2 exposes place_model_on_device as a read-only property;
    # HF's Trainer only moves the model when not FSDP, and we pre-build FSDP2.
    hf_args.bf16 = False
    hf_args.fp16 = False
    hf_args.gradient_checkpointing = False
    hf_args.gradient_checkpointing_kwargs = None
    hf_args.use_liger_kernel = False
    try:
        hf_args.mixed_precision = "no"
    except Exception:
        pass
    hf_args.torch_dtype = torch.bfloat16
    # HF's FSDP2 path needs this key present; the actual FSDP2 wrapping was
    # already performed by MSM.
    fsdp_cfg = dict(getattr(hf_args, "fsdp_config", {}) or {})
    fsdp_cfg.update(file_fsdp_cfg(fsdp_json))
    fsdp_cfg.update({
        "xla": False,
        "fsdp_version": 2,
        "activation_checkpointing": False,
        "cpu_ram_efficient_loading": False,
        "limit_all_gathers": False,
        "state_dict_type": "SHARDED_STATE_DICT",
    })
    hf_args.fsdp_config = fsdp_cfg
    if not getattr(hf_args, "fsdp", None):
        hf_args.fsdp = "full_shard"
    # Swift's log noise from its logger is acceptable; HF logging is suppressed.
    return hf_args


def file_fsdp_cfg(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return dict(json.load(f).get("fsdp_config", {}))
    except Exception:
        return {}


def _set_fsdp_env():
    # The plugin is still created by Accelerator (so HF sees is_fsdp_enabled /
    # fsdp2), but its prepare path is bypassed.  These env values also keep the
    # plugin metadata aligned with the MSM plan.
    os.environ["ACCELERATE_USE_FSDP"] = "true"
    os.environ["FSDP_VERSION"] = "2"
    os.environ["FSDP_SHARDING_STRATEGY"] = "FULL_SHARD"
    os.environ["FSDP_RESHARD_AFTER_FORWARD"] = "true"
    os.environ["FSDP_OFFLOAD_PARAMS"] = "false"
    os.environ["FSDP_ACTIVATION_CHECKPOINTING"] = "false"
    os.environ["FSDP_CPU_RAM_EFFICIENT_LOADING"] = "false"
    os.environ["FSDP_AUTO_WRAP_POLICY"] = "NO_WRAP"
    os.environ["FSDP_STATE_DICT_TYPE"] = "SHARDED_STATE_DICT"
    os.environ["FSDP_LIMIT_ALL_GATHERS"] = "false"
    # Swift's _init_fsdp sets this; the bridge explicitly overrides it.
    os.environ["TORCH_NCCL_AVOID_RECORD_STREAMS"] = "1"


def _rng_state():
    state = {
        "torch": torch.get_rng_state(),
        "numpy": np.random.get_state(),
        "random": random.getstate(),
    }
    try:
        state["npu"] = torch.npu.get_rng_state()
    except Exception:
        pass
    return state


def _restore_rng(state):
    torch.set_rng_state(state["torch"])
    np.random.set_state(state["numpy"])
    random.setstate(state["random"])
    if "npu" in state:
        try:
            torch.npu.set_rng_state(state["npu"])
        except Exception:
            pass


def _parse_side():
    from swift.arguments import SftArguments
    from swift.utils import parse_args

    argv = _argv()
    sft_args, remaining = parse_args(SftArguments, argv)
    hf_args = sft_args.training_args
    if remaining:
        log("unconsumed Swift args:", remaining)
    out_dir = _require_env("OUTPUT_DIR")
    task = os.environ.get("TASK", "qwen36-27b-aligned")
    steps = TRAIN_STEPS
    fsdp_json = os.environ.get(
        "FSDP_CONFIG",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "aligned_fsdp2.json"),
    )
    hf_args = _force_hf_args(hf_args, fsdp_json, steps, out_dir, task)
    _set_fsdp_env()
    return sft_args, hf_args


def _parse_msm(steps):
    from mindspeed_mm.config.config_manager import ConfigManager
    from mindspeed_mm.fsdp.params.argument import Arguments

    cfg = _require_env("MSM_CONFIG")
    manager = ConfigManager(
        config_class=Arguments,
        config_file_path=cfg,
        allow_cli_override=False,
    )
    args = manager.load_and_parse()
    args.training.train_iters = int(steps)
    return args


def _dump_obj(obj, keys):
    out = {}
    for k in keys:
        try:
            out[k] = getattr(obj, k)
        except Exception:
            pass
    return out


def _print_summary(sft_args, hf_args, msm_args):
    log0("=" * 78)
    log0("ALIGNED BRIDGE: Swift control loop + MSM model/data/FSDP2/optimizer")
    log0("=" * 78)
    log0("Swift SftArguments:", _dump_obj(sft_args, [
        "model", "dataset", "template", "tuner_type", "enable_thinking",
        "max_length", "max_pixels", "truncation_strategy", "fsdp",
        "enable_npu_model_patch", "add_version",
    ]))
    log0("HF args:", _dump_obj(hf_args, [
        "output_dir", "max_steps", "num_train_epochs", "per_device_train_batch_size",
        "gradient_accumulation_steps", "seed", "data_seed", "learning_rate",
        "lr_scheduler_type", "warmup_ratio", "weight_decay", "max_grad_norm",
        "bf16", "fp16", "gradient_checkpointing", "fsdp", "fsdp_config",
        "report_to", "save_strategy", "eval_strategy", "parallel_mode",
    ]))
    log0("MSM args:", _dump_obj(msm_args.training, [
        "micro_batch_size", "gradient_accumulation_steps", "global_batch_size",
        "lr", "lr_decay_style", "lr_warmup_ratio", "weight_decay", "train_iters",
        "clip_grad", "seed", "init_model_with_meta_device", "optimizer",
        "adam_fused", "log_interval", "manual_gc_interval", "enable_preload",
    ]))
    log0("MSM fsdp_plan:", _dump_obj(msm_args.parallel.fsdp_plan, [
        "apply_modules", "param_dtype", "reduce_dtype", "num_to_forward_prefetch",
        "num_to_backward_prefetch", "pregather",
    ]))
    log0("MSM data:", _dump_obj(msm_args.data.dataloader_param, [
        "pin_memory", "shuffle", "dataloader_mode", "drop_last", "num_workers",
        "enable_preload",
    ]))
    if TOKENS_PER_STEP > 0 and N_LM > 0:
        log0("Measurement basis: tokens/step=%.4f N_LM=%d peak_mix=%.3fT peak_cube=%.3fT" % (
            TOKENS_PER_STEP, N_LM, PEAK_MIX / 1e12, PEAK_CUBE / 1e12))
    else:
        log0("Measurement basis not configured; step logs omit tokens/s and MFU")


def _runtime_identity(trainer, msm, label):
    """Fail fast if HF replaced an MSM object or the zero_grad patch."""
    checks = {
        "model": trainer.model is msm.model,
        "optimizer": trainer.optimizer is msm.optimizer,
        "scheduler": trainer.lr_scheduler is msm.lr_scheduler,
        "zero_grad": getattr(msm.model.zero_grad, "__self__", None) is msm.optimizer,
        "accelerator_prepare_identity": getattr(
            getattr(trainer, "accelerator", None), "_prepare_fsdp2", None
        ) is not None and getattr(
            getattr(getattr(trainer, "accelerator", None), "_prepare_fsdp2", None),
            "__name__", "",
        ) == "_identity_prepare_fsdp2",
    }
    log0("RUNTIME[%s]: identity=%r types=(model=%s optimizer=%s scheduler=%s) "
         "zero_grad_func=%r dataloader_set_epoch=%r accel_models=%r accel_optimizers=%r" % (
             label,
             checks,
             type(trainer.model).__name__,
             type(trainer.optimizer).__name__,
             type(trainer.lr_scheduler).__name__,
             getattr(getattr(msm.model.zero_grad, "__func__", None), "__name__", None),
             hasattr(msm.train_dataloader, "set_epoch"),
             len(getattr(getattr(trainer, "accelerator", None), "_models", [])),
             len(getattr(getattr(trainer, "accelerator", None), "_optimizers", [])),
         ))
    if not all(checks.values()):
        raise RuntimeError(
            "aligned bridge runtime identity mismatch at %s: %r" % (label, checks)
        )


def _log_runtime(trainer, msm, hf_args):
    eng = msm.trainer
    plugin = getattr(getattr(trainer, "accelerator", None), "state", None)
    plugin = getattr(plugin, "fsdp_plugin", None)
    log0("RUNTIME: is_fsdp_enabled=%r fsdp_plugin=%r fsdp_version=%r" % (
        getattr(trainer, "is_fsdp_enabled", None), plugin is not None,
        getattr(plugin, "fsdp_version", None)))
    log0("RUNTIME: optimizer_identity=%r scheduler_identity=%r model_identity=%r" % (
        trainer.optimizer is msm.optimizer,
        trainer.lr_scheduler is msm.lr_scheduler,
        trainer.model is msm.model))
    log0("RUNTIME: parallel_mode=%r world_size=%r" % (
        getattr(hf_args, "parallel_mode", None),
        torch.distributed.get_world_size() if torch.distributed.is_initialized() else None))
    log0("RUNTIME: msm parallel/shard=%r dp=%r" % (
        getattr(msm.args.parallel, "fully_shard_parallel_size", None),
        getattr(msm.args.training, "global_batch_size", None)))
    log0("RUNTIME: train_iters=%r len_dataloader=%r" % (
        eng.args.training.train_iters,
        len(msm.train_dataloader) if hasattr(msm.train_dataloader, "__len__") else None))
    log0("RUNTIME: clip hf_max_grad_norm=%r msm_clip_grad=%r msm_clip_grad_foreach=%r "
         "manual_gc_interval=%r" % (
             getattr(hf_args, "max_grad_norm", None),
             getattr(msm.args.training, "clip_grad", None),
             getattr(msm.args.training, "clip_grad_foreach", None),
             getattr(msm.args.training, "manual_gc_interval", None)))
    try:
        dtypes = sorted({str(p.dtype) for p in msm.model.parameters()})
        try:
            from torch.distributed.fsdp import FSDPModule
            fsdp_mods = [m for m in msm.model.modules() if isinstance(m, FSDPModule)]
        except Exception:
            fsdp_mods = [m for m in msm.model.modules()
                         if getattr(m, "_is_fsdp_managed_module", False)]
        log0("RUNTIME: model_param_dtypes=%s fsdp_module_count=%d" % (
            dtypes, len(fsdp_mods)))
    except Exception as e:
        log0("RUNTIME: introspection failed:", repr(e))


def main():
    sft_args, hf_args = _parse_side()
    msm_args = _parse_msm(TRAIN_STEPS)
    _print_summary(sft_args, hf_args, msm_args)

    if os.environ.get("ALIGNED_DRY_RUN", "0") == "1":
        log0("DRY RUN: parsed both sides; no trainer built")
        return

    # HF's own init calls set_seed; save RNG after MSM's full build and restore
    # after HF init so the model/optimizer/sampler stream matches MSM.
    from mindspeed_mm.fsdp.train.trainer import Trainer as MSMTrainer
    msm = MSMTrainer(msm_args)

    try:
        # Match MSM's optimizer.zero_grad() call instead of Module.zero_grad().
        msm.model.zero_grad = msm.optimizer.zero_grad
    except Exception as e:
        log0("WARNING: could not patch model.zero_grad:", repr(e))

    rng_state = _rng_state()
    _install_identity_fsdp_prepare()

    from transformers import Seq2SeqTrainer, TrainerCallback
    from mindspeed_mm.fsdp.distributed.parallel_state import get_parallel_state
    from mindspeed_mm.fsdp.utils.utils import (
        configure_hsdp_gradient_sync,
        get_time,
        report_memory,
    )
    from mindspeed_mm.fsdp.utils.device import prime_cpu_affinity_binding
    from mindspeed_mm.fsdp.distributed.fully_shard_parallel import pregather_fsdp_params
    from mindspeed_mm.fsdp.optimizer.clip_grad_norm import clip_grad_norm
    from mindspeed_mm.fsdp.train.training_context import TrainingContext, TrainingStage
    from mindspeed_mm.fsdp.tools.profiler import profiler
    from mindspeed_mm.fsdp.tools.memory_profiler import memory_profiler
    from mindspeed_mm.fsdp.log.metrics import metrics
    from mindspeed_mm.fsdp.utils.constants import MEMORY_REPORT_ITERATION
    from mindspeed_mm.utils.aux_loss import (
        average_global_aux_loss_for_logging,
        reset_global_aux_loss_tracker,
    )

    class AlignedCallback(TrainerCallback):
        def __init__(self):
            self._aligned_trainer = None

        def on_train_begin(self, args, state, control, **kwargs):
            tr = self._aligned_trainer
            if tr is None:
                return control
            msm_ = tr._aligned_msm
            _runtime_identity(tr, msm_, "post_prepare")
            try:
                prime_cpu_affinity_binding()
            except Exception as e:
                log0("WARNING: prime_cpu_affinity_binding failed:", repr(e))
            tr._aligned_manual_gc_interval = int(
                getattr(tr._aligned_msm.args.training, "manual_gc_interval", 0) or 0
            )
            if tr._aligned_manual_gc_interval > 0:
                gc.disable()
                gc.collect()
            return control

        def on_pre_optimizer_step(self, args, state, control, **kwargs):
            tr = self._aligned_trainer
            if tr is not None:
                _diag_tick(tr, "hf_pre_opt")
                eng = tr._aligned_msm.trainer
                tr._aligned_grad_norm = clip_grad_norm(
                    eng.model,
                    max_norm=eng.args.training.clip_grad,
                    foreach=getattr(eng.args.training, "clip_grad_foreach", True),
                )
                _diag_tick(tr, "clip_grad_norm")
            return control

        def on_optimizer_step(self, args, state, control, **kwargs):
            tr = self._aligned_trainer
            if tr is not None:
                _diag_tick(tr, "optimizer_step")
            return control

        def on_step_end(self, args, state, control, **kwargs):
            tr = self._aligned_trainer
            if tr is None:
                return control
            _diag_tick(tr, "post_optimizer")
            eng = tr._aligned_msm.trainer
            if eng.on_step_end is not None:
                eng.on_step_end()
            eng.consumed_train_samples += eng.args.training.global_batch_size
            eng.iteration += 1
            elapsed = get_time(barrier=True) - tr._aligned_start_time
            _diag_tick(tr, "callback_bookkeeping")
            profiler.step()
            loss_dict = tr._aligned_loss_dict or {}
            grad_norm = tr._aligned_grad_norm
            lr = tr._aligned_curr_step_lr
            log_interval = int(getattr(eng.args.training, "log_interval", 1) or 1)
            if eng.iteration % log_interval == 0:
                eng.training_log(
                    eng.iteration, elapsed, lr,
                    eng.consumed_train_samples, loss_dict, grad_norm,
                )
            # Fixed-basis measurement outside the MSM timer, identical for both
            # frameworks.  elapsed includes optimizer/scheduler/zero_grad.
            step = eng.iteration
            payload = {
                "step": step,
                "elapsed_ms": round(elapsed * 1000.0, 3),
                "tokens_per_step": TOKENS_PER_STEP if TOKENS_PER_STEP > 0 else None,
                "tokens_per_s": round(TOKENS_PER_STEP / elapsed, 2)
                if elapsed > 0 and TOKENS_PER_STEP > 0 else None,
                "mfu_486": round(
                    6.0 * N_LM * TOKENS_PER_STEP / (elapsed * WORLD_SIZE * PEAK_MIX) * 100.0, 4
                ) if elapsed > 0 and TOKENS_PER_STEP > 0 and N_LM > 0 else None,
                "mfu_432": round(
                    6.0 * N_LM * TOKENS_PER_STEP / (elapsed * WORLD_SIZE * PEAK_CUBE) * 100.0, 4
                ) if elapsed > 0 and TOKENS_PER_STEP > 0 and N_LM > 0 else None,
                "loss": loss_dict.get("loss"),
                "grad_norm": float(grad_norm) if grad_norm is not None else None,
                "lr": lr,
            }
            if _PHASE_DIAG:
                phases = {
                    k: round(v * 1000.0, 2)
                    for k, v in getattr(tr, "_aligned_phase", {}).items()
                    if not k.startswith("_")
                }
                payload["phases_ms"] = phases
                payload["phases_sum_ms"] = round(sum(phases.values()), 2)
                payload["phase_unaccounted_ms"] = round(
                    elapsed * 1000.0 - sum(phases.values()), 2
                )
            log0("[ALIGNED_STEP] " + json.dumps(payload, separators=(",", ":")))
            if step == MEMORY_REPORT_ITERATION:
                report_memory(f"(after {step} iterations)")
            interval = tr._aligned_manual_gc_interval
            if interval > 0 and step % interval == 0:
                gc.collect()
            if eng.iteration >= eng.args.training.train_iters:
                control.should_training_stop = True
            return control

        def on_train_end(self, args, state, control, **kwargs):
            for name, obj in (("profiler", profiler), ("memory_profiler", memory_profiler)):
                try:
                    obj.stop()
                except Exception as e:
                    log0(f"WARNING: {name}.stop failed:", repr(e))
            try:
                metrics.close()
            except Exception as e:
                log0("WARNING: metrics.close failed:", repr(e))
            return control

    class AlignedSwiftTrainer(Seq2SeqTrainer):
        def __init__(self, msm_, callback):
            # Set before super: HF init may itself call create_optimizer.
            self._aligned_msm = msm_
            super().__init__(
                model=msm_.model,
                args=hf_args,
                data_collator=None,
                train_dataset=None,
                eval_dataset=None,
                processing_class=None,
                model_init=None,
                compute_loss_func=None,
                compute_metrics=None,
                callbacks=[callback],
                optimizers=(None, None),
                preprocess_logits_for_metrics=None,
            )
            self.optimizer = msm_.optimizer
            self.lr_scheduler = msm_.lr_scheduler
            self._created_lr_scheduler = False
            self.model_accepts_loss_kwargs = False
            self.compute_loss_func = None
            # HF's inner loop wraps non-final microbatches in
            # accelerator.no_sync(), which calls FSDP2's
            # set_requires_gradient_sync(False).  That disables reduce-scatter,
            # leaving full unsharded 27B gradients on every rank.
            # MSM's TrainEngine instead keeps FSDP2 reduce-scatter on every
            # microbatch and uses configure_hsdp_gradient_sync() only for the
            # HSDP all-reduce on the final microbatch.  Tell HF to treat every
            # microbatch as already-synchronized so it uses a nullcontext and
            # leaves that FSDP2 policy untouched.
            self.accelerator.gradient_state.plugin_kwargs["sync_each_batch"] = True
            self._aligned_curr_step_lr = self.lr_scheduler.get_last_lr()[0]
            self._aligned_micro_index = -1
            self._aligned_loss_dict = None
            self._aligned_loss_accum = None
            self._aligned_lm_loss_accum = None
            self._aligned_aux_loss_accum = None
            self._aligned_mtp_accum = None
            self._aligned_grad_norm = None
            self._aligned_manual_gc_interval = 0
            self._aligned_start_time = 0.0
            self._aligned_current_iterator = None
            self._aligned_epoch_source = None
            self._aligned_epoch_iterator = None
            self._aligned_epoch_restarts = 0

        # --- data: use MSM's loader, not a Swift one ---
        def get_train_dataloader(self):
            return self._aligned_msm.train_dataloader

        def num_examples(self, dataloader):
            try:
                return len(dataloader.dataset)
            except Exception:
                return 0

        # --- never build HF optimizer/scheduler ---
        def create_optimizer(self):
            self.optimizer = self._aligned_msm.optimizer
            return self.optimizer

        def create_scheduler(self, num_training_steps, optimizer=None):
            self._created_lr_scheduler = False
            self.lr_scheduler = self._aligned_msm.lr_scheduler
            return self.lr_scheduler

        # --- keep model exactly as MSM wrapped it; no DDP/FSDP1 wrapping ---
        def _wrap_model(self, model, training=True, dataloader=None):
            return self.model

        # --- timer starts where MSM's loop starts it ---
        def get_batch_samples(self, epoch_iterator, num_batches, device=None):
            eng = self._aligned_msm.trainer
            memory_profiler.step()
            self._aligned_curr_step_lr = self.lr_scheduler.get_last_lr()[0]
            self._aligned_start_time = get_time(barrier=True)
            pregather = bool(getattr(
                getattr(getattr(eng.args, "parallel", None), "fsdp_plan", None),
                "pregather", False,
            ))
            if pregather:
                try:
                    pregather_fsdp_params(eng.model)
                except Exception as e:
                    log0("WARNING: pregather failed:", repr(e))
            self._aligned_micro_index = -1
            self._aligned_loss_dict = None
            self._aligned_loss_accum = None
            self._aligned_lm_loss_accum = None
            self._aligned_aux_loss_accum = None
            self._aligned_mtp_accum = None
            self._aligned_grad_norm = None
            _diag_reset(self)
            args = eng.args.training
            ga = int(args.gradient_accumulation_steps)
            # HF passes one gradient-accumulation group.  Fetch exactly GA
            # microbatches, as MSM's TrainEngine.train_step does.  A finite
            # Swift-side loader must be continued at the epoch boundary; MSM's
            # build_iterations cycles it, while this bridge preserves the
            # configured sampler (including infinite_sampler:false for single).
            if int(num_batches) != ga:
                raise RuntimeError(
                    f"aligned bridge: HF requested {num_batches} batches but MSM GA is {ga}"
                )
            if self._aligned_epoch_iterator is None or epoch_iterator is not self._aligned_epoch_source:
                self._aligned_epoch_source = epoch_iterator
                self._aligned_epoch_iterator = epoch_iterator
            batch_samples = []
            for _ in range(ga):
                try:
                    batch = eng.get_batch(self._aligned_epoch_iterator)
                except StopIteration:
                    # MSM's train loop consumes a cyclic iterator built by
                    # build_iterations().  Recreate the same next-epoch
                    # continuation without changing the sampler configuration.
                    self._aligned_epoch_iterator = iter(eng.train_dataloader)
                    self._aligned_epoch_restarts += 1
                    log0(
                        "ALIGNED DATA: recreated iterator after finite epoch "
                        f"exhaustion (restart={self._aligned_epoch_restarts}, "
                        f"msm_iteration={self._aligned_msm.trainer.iteration})"
                    )
                    batch = eng.get_batch(self._aligned_epoch_iterator)
                batch_samples.append(batch)
            self._aligned_current_iterator = self._aligned_epoch_iterator
            _diag_tick(self, "fetch")
            return batch_samples, None

        # --- MSM TrainEngine.train_step, driven by HF's loop ---
        def training_step(self, model, inputs, num_items_in_batch=None, **kwargs):
            eng = self._aligned_msm.trainer
            args = eng.args
            _diag_tick(self, "hf_pre_model")
            global_aux_loss_enabled = eng.is_global_router_aux_loss_enabled()
            total_loss = 0
            total_lm_loss = 0 if global_aux_loss_enabled else None
            total_aux_loss = None
            all_mtp_loss = None
            ps = get_parallel_state()
            if global_aux_loss_enabled:
                reset_global_aux_loss_tracker()

            self._aligned_micro_index += 1
            batch_data = inputs
            eng.set_loss_func(batch_data)

            if ps.fully_shard_parallel_size > 1 or args.training.init_model_with_meta_device:
                is_last_step = self._aligned_micro_index == args.training.gradient_accumulation_steps - 1
                configure_hsdp_gradient_sync(eng.model, is_last_step)
                _diag_tick(self, "model_setup")

            TrainingContext().set_training_stage(TrainingStage.FORWARD)
            output = eng.model(**batch_data, use_cache=False)
            _diag_tick(self, "forward")
            batch_data.pop("pixel_values", None)
            batch_data.pop("pixel_values_videos", None)
            loss = output.loss / args.training.gradient_accumulation_steps
            total_loss += loss

            if global_aux_loss_enabled:
                output_aux_loss = getattr(output, "aux_loss", None)
                lm_loss = output.loss.detach()
                if isinstance(output_aux_loss, torch.Tensor):
                    lm_loss = lm_loss - (
                        args.features.loss_cfg.router_aux_loss_coef
                        * output_aux_loss.detach().to(lm_loss.device)
                    )
                total_lm_loss += lm_loss / args.training.gradient_accumulation_steps

            mtp_loss = getattr(output, "mtp_loss", None)
            if mtp_loss is not None:
                final_mtp_loss = torch.mean(torch.stack(mtp_loss)) / args.training.gradient_accumulation_steps
                loss = loss + final_mtp_loss * getattr(args.model, "mtp_loss_scaling_factor", 0.1)
                if all_mtp_loss is None:
                    all_mtp_loss = [torch.zeros_like(m) for m in mtp_loss]
                for i in range(len(mtp_loss)):
                    all_mtp_loss[i] += mtp_loss[i] / args.training.gradient_accumulation_steps

            _diag_tick(self, "loss_prep")
            TrainingContext().set_training_stage(TrainingStage.BACKWARD)
            loss.backward()
            _diag_tick(self, "backward")
            it = self._aligned_current_iterator
            if it is not None and callable(getattr(it, "trigger_h2d", None)):
                it.trigger_h2d()

            if getattr(output, "aux_loss", None) is not None:
                aux_loss = output.aux_loss / args.training.gradient_accumulation_steps
                total_aux_loss = aux_loss if total_aux_loss is None else total_aux_loss + aux_loss

            # Match MSM's GA semantics for logging: accumulate the already
            # GA-scaled scalar losses across microbatches and run the DP
            # average once, after the last microbatch.  Averaging inside each
            # microbatch would (a) log only the last microbatch and (b) add a
            # Swift-only collective, which would break the performance parity.
            self._aligned_loss_accum = (
                total_loss.detach()
                if self._aligned_loss_accum is None
                else self._aligned_loss_accum + total_loss.detach()
            )
            if global_aux_loss_enabled:
                self._aligned_lm_loss_accum = (
                    total_lm_loss.detach()
                    if self._aligned_lm_loss_accum is None
                    else self._aligned_lm_loss_accum + total_lm_loss.detach()
                )
            if total_aux_loss is not None:
                self._aligned_aux_loss_accum = (
                    total_aux_loss.detach()
                    if self._aligned_aux_loss_accum is None
                    else self._aligned_aux_loss_accum + total_aux_loss.detach()
                )
            if all_mtp_loss:
                if self._aligned_mtp_accum is None:
                    self._aligned_mtp_accum = [m.detach() for m in all_mtp_loss]
                else:
                    for i, m in enumerate(all_mtp_loss):
                        self._aligned_mtp_accum[i] += m.detach()

            if self._aligned_micro_index < int(args.training.gradient_accumulation_steps) - 1:
                self._aligned_loss_dict = None
                _diag_tick(self, "post_backward")
                return loss.detach()

            loss_dict = {}
            total_loss = eng.average_losses_across_data_parallel_group(
                [self._aligned_loss_accum]
            )
            loss_dict["loss"] = total_loss.item()
            if global_aux_loss_enabled:
                total_lm_loss = eng.average_losses_across_data_parallel_group(
                    [self._aligned_lm_loss_accum]
                )
                loss_dict["lm loss"] = total_lm_loss.item()
                if self._aligned_aux_loss_accum is not None:
                    num_layers = eng.get_router_aux_loss_num_layers_for_logging()
                    logged = average_global_aux_loss_for_logging(
                        self._aligned_aux_loss_accum, ps.get_hsdp_group()
                    )
                    loss_dict["aux loss"] = (logged / num_layers).item()
            if self._aligned_mtp_accum:
                for i, m in enumerate(self._aligned_mtp_accum):
                    m = eng.average_losses_across_data_parallel_group([m])
                    loss_dict[f"mtp_{i+1} loss"] = m.item()
            if not global_aux_loss_enabled and self._aligned_aux_loss_accum is not None:
                loss_dict["aux loss"] = self._aligned_aux_loss_accum.item()

            self._aligned_loss_dict = loss_dict
            _diag_tick(self, "post_backward")
            # Match MSM: train_step returns before TrainEngine runs
            # clip_grad_norm.  Keeping output/loss (and their autograd graph)
            # alive across the clip / FSDP grad-norm collective was a Swift-only
            # lifetime difference.  Clip now runs in on_pre_optimizer_step,
            # after this method has returned and the graph has been released.
            return loss.detach()

        def _get_learning_rate(self):
            # MSM logs the lr captured before the current scheduler step.
            return self._aligned_curr_step_lr

        def floating_point_ops(self, inputs):
            return 0

        def _maybe_log_save_evaluate(self, *args, **kwargs):
            # MSM's own trainer_log is emitted from the callback.  HF must not
            # log, evaluate or save.
            return None

    callback = AlignedCallback()
    trainer = AlignedSwiftTrainer(msm, callback)
    callback._aligned_trainer = trainer
    _restore_rng(rng_state)

    if not getattr(trainer, "is_fsdp_enabled", False):
        raise RuntimeError("aligned bridge: HF Trainer did not enable FSDP")
    plugin = getattr(getattr(trainer, "accelerator", None), "state", None)
    plugin = getattr(plugin, "fsdp_plugin", None)
    if plugin is None:
        raise RuntimeError("aligned bridge: Accelerator has no fsdp_plugin")
    if int(getattr(plugin, "fsdp_version", 1) or 1) != 2:
        try:
            plugin.fsdp_version = 2
        except Exception:
            pass
    if int(getattr(plugin, "fsdp_version", 1) or 1) != 2:
        raise RuntimeError("aligned bridge: FSDP plugin version is not 2")
    if trainer.optimizer is not msm.optimizer:
        raise RuntimeError("aligned bridge: HF optimizer is not MSM optimizer")
    if trainer.lr_scheduler is not msm.lr_scheduler:
        raise RuntimeError("aligned bridge: HF scheduler is not MSM scheduler")
    if hf_args.gradient_accumulation_steps != BRIDGE_GA or msm.args.training.gradient_accumulation_steps != BRIDGE_GA:
        raise RuntimeError(
            "aligned bridge: GA mismatch "
            f"(hf={hf_args.gradient_accumulation_steps}, "
            f"msm={msm.args.training.gradient_accumulation_steps}, env={BRIDGE_GA})"
        )
    if hf_args.per_device_train_batch_size != BRIDGE_MBS or msm.args.training.micro_batch_size != BRIDGE_MBS:
        raise RuntimeError(
            "aligned bridge: MBS mismatch "
            f"(hf={hf_args.per_device_train_batch_size}, "
            f"msm={msm.args.training.micro_batch_size}, env={BRIDGE_MBS})"
        )
    # Enforce the product instead of a fixed GBS so a mismatch cannot silently pass.
    expected_gbs = BRIDGE_MBS * BRIDGE_GA * WORLD_SIZE
    if int(msm.args.training.global_batch_size) != expected_gbs:
        raise RuntimeError(
            "aligned bridge: MSM GBS mismatch "
            f"(msm={msm.args.training.global_batch_size}, expected={expected_gbs} "
            f"= mbs{BRIDGE_MBS} x ga{BRIDGE_GA} x dp{WORLD_SIZE})"
        )
    _runtime_identity(trainer, msm, "pre_train")
    _log_runtime(trainer, msm, hf_args)

    trainer.train()
    log0(
        f"ALIGNED BRIDGE: finished steps={msm.trainer.iteration} "
        f"mbs={BRIDGE_MBS} ga={BRIDGE_GA} epoch_restarts={trainer._aligned_epoch_restarts}"
    )


if __name__ == "__main__":
    main()
