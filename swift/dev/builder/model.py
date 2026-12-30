# Copyright (c) ModelScope Contributors. All rights reserved.
# ruff: noqa: C901
from __future__ import annotations

import copy
import dataclasses
import math
import os
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, List, Optional, Sequence, Tuple

from swift.dev.config.adapter_config import has_adapter
from swift.dev.utils.logger import get_logger
from swift.dev.utils.naming import mixed_precision_for

if TYPE_CHECKING:
    from twinkle import DeviceMesh

    from swift.dev.config import (DistributedConfig, MegatronConfig, ModelConfig, MoEConfig, QuantizeConfig,
                                  TemplateConfig, TrainConfig, TunerConfig)
    from swift.dev.model import TrainableModel

logger = get_logger()

# Global, version-gated: torch 2.9.x ships a broken nn.Conv3d for video/3D ViT patch embeds; the
# patch is a no-op on every other torch. Mirrors legacy swift/model/utils.py's import-time apply.
from twinkle.patch import apply_patch  # noqa: E402

from swift.dev.patch.torch_conv3d import TorchConv3dPatch  # noqa: E402

apply_patch(None, TorchConv3dPatch())


def derive_model_config(model_config: ModelConfig, *, model: Optional[str] = None) -> ModelConfig:
    """An isolated ``ModelConfig`` for an auxiliary model (reward / judge / value) built from the
    policy's, optionally repointed at another checkpoint ``model``.

    Family matching and loader resolution prefer the config's portable id (``_model_id_or_path``)
    over ``.model``; repointing ``.model`` alone would keep resolving the policy. Task / revision
    overrides stay with the caller, on the returned copy.
    """
    derived = copy.deepcopy(model_config)
    if model is not None:
        derived.model = model
        derived._model_id_or_path = model
    return derived


def load_model_processor(model_config: ModelConfig, *, load_model: bool = False, **overrides):
    """Load a plain HF model and its processor with every relevant ``ModelConfig`` option.

    The dev-registry twin of the training build path: a matching family loader owns
    config/processor/model construction, the plain ``Auto*`` classes cover everything else.
    Returns ``(model_or_None, processor)`` with ``model_dir`` / ``model_info`` / ``model_meta``
    attached on both -- the attributes the consumers read.
    """
    import torch

    from swift.dev.model.loader import resolve_loader_cls, resolve_model_info
    from swift.dev.utils import HfConfigFactory

    # Vision preprocessing overrides go through env so the loader's patch_qwen_vl_utils (read via
    # get_env_args) picks them up inside the worker's process_tokenizer across the Ray boundary.
    if model_config.vision_process_kwargs:
        for key, value in model_config.vision_process_kwargs.items():
            os.environ[key.upper()] = str(value)

    return_dummy_model = bool(overrides.pop('return_dummy_model', False))
    download_model = overrides.pop('download_model', None)
    if download_model is None:
        download_model = load_model and not return_dummy_model
    device_map = overrides.pop('device_map', None)
    quantization_config = overrides.pop('quantization_config', None)
    auto_model_cls = overrides.pop('auto_model_cls', None)
    # Merge/export of a TRAINED seq_cls/reranker adapter must rebuild the readout head (the plain
    # load refuses an uncovered model_type to avoid handing out a headless model). A merged dir
    # re-emits the trained rows as task_head.safetensors; the head restores them on load.
    build_seq_cls_head = bool(overrides.pop('build_seq_cls_head', False))

    # _resolve_model overwrites ModelConfig.model with the local snapshot dir; family matching is
    # by the portable id's basename, so prefer _model_id_or_path when the process kept one.
    model_ref = getattr(model_config, '_model_id_or_path', None) or model_config.model
    info = resolve_model_info(
        model_ref,
        revision=model_config.model_revision,
        download_model=download_model,
        model_type=model_config.model_type,
        task_type=model_config.task_type,
        num_labels=model_config.num_labels,
        problem_type=model_config.problem_type,
        torch_dtype=(getattr(torch, model_config.torch_dtype) if model_config.torch_dtype else None),
    )
    model_dir = info.model_dir
    # Pin the resolved family so downstream sampler/builder re-resolution sees the same family;
    # without it a local full checkpoint falls back to a generic loader while the template stays
    # the family's, and the engine rejects the family-specific kwargs at generate.
    if model_config.model_type is None and info.model_type is not None:
        model_config.model_type = info.model_type
    loader_cls = resolve_loader_cls(model_config.model_type or info.model_type, model_ref)
    loader = loader_cls(info) if loader_cls is not None else None

    from twinkle.patch import apply_context

    from swift.dev.model.loader.base import ModelLoader
    from swift.dev.patch.transformers_dynamic_module import TransformersDynamicModulePatch

    with apply_context(None, TransformersDynamicModulePatch()):
        # A copy of ModelConfig pointed at the resolved local directory keeps the config reads off
        # the (possibly remote) original id.
        load_config = copy.copy(model_config)
        load_config.model = model_dir
        if loader is not None:
            # The loader owns config -> processor; dtype/attention/rope go through the same seam
            # the sampler worker uses, so both sides initialize the same position encoding.
            config, processor = loader.prepare(
                model_dir,
                trust_remote_code=model_config.trust_remote_code,
                revision=model_config.model_revision,
                torch_dtype=info.torch_dtype,
                attn_implementation=model_config.attn_impl,
                rope_scaling=load_config.rope_scaling,
                max_model_len=load_config.max_model_len,
            )
        else:
            config = _build_hf_config(load_config)
            generic_trust = True if model_config.trust_remote_code is None else model_config.trust_remote_code
            ModelLoader.postprocess_load_config(
                config, torch_dtype=info.torch_dtype, attn_impl=model_config.attn_impl, trust_remote_code=generic_trust)
            if os.path.exists(os.path.join(model_dir, 'preprocessor_config.json')) or os.path.exists(
                    os.path.join(model_dir, 'processor_config.json')):
                # A multimodal checkpoint ships a (pre)processor config; a plain LLM ships only a
                # tokenizer. The generic path trusts remote code, as legacy's default loader did.
                from transformers import AutoProcessor

                processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=generic_trust)
            else:
                from transformers import AutoTokenizer

                processor = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=generic_trust)
        # The generic Auto* path bypasses process_tokenizer; apply the same tokenizer.json restore.
        ModelLoader.compat_forced_metaspace(getattr(processor, 'tokenizer', processor), model_dir)
        info.config = config
        # The template/dataset tokenizer comes from HERE, so new tokens must be added here too or
        # rows encode into subword ids; finalize_load with model=None finalizes the processor alone
        # and returns the pad id seq_cls needs.
        new_special_tokens = resolve_new_special_tokens(model_config)
        pad_token_id = ModelLoader.finalize_load(
            None, processor, info, model_dir, new_special_tokens=new_special_tokens)

        model = None
        # Classification attrs must land on the config even with load_model=False: the template's
        # collators read config.problem_type / num_labels (else multi-label BCE gets raw indices
        # instead of a one-hot [B, num_labels]).
        if info.task_type in ('seq_cls', 'reranker'):
            _prepare_seq_cls_config(config, model_config, info, pad_token_id)
            # The readout head is rebuilt only for the generation-class fallback: a family with its own
            # head keeps it in the weights. A merged fallback dir re-emits the trained rows as
            # task_head.safetensors; without the rebuilt head the plain load would refuse it.
            build_seq_cls_head = _seq_cls_needs_task_head(config, loader) and (build_seq_cls_head or os.path.isfile(
                os.path.join(model_dir, 'task_head.safetensors')))
        if load_model:
            load_kwargs = dict(model_config.model_kwargs or {})
            # device_map has no default: it reaches from_pretrained only when a caller passes it
            # explicitly (merge's CPU load, quantize's 'auto' guard) or via model_kwargs.
            if device_map is not None:
                _set_load_kwarg(load_kwargs, 'device_map', device_map)
            if quantization_config is not None:
                _set_load_kwarg(load_kwargs, 'quantization_config', quantization_config)
            if model_config.max_memory:
                _set_load_kwarg(load_kwargs, 'max_memory', model_config.max_memory)
            # Legacy always forwards a resolved dtype; an fp8 checkpoint wants transformers' 'auto'.
            _set_load_kwarg(load_kwargs, _dtype_kwarg_name(),
                            'auto' if info.quant_method == 'fp8' else info.torch_dtype)
            _forward_experts_impl(load_kwargs, model_config.experts_impl)
            for name, value in overrides.items():
                _set_load_kwarg(load_kwargs, name, value)

            if auto_model_cls is not None:
                model_cls = auto_model_cls
            elif info.task_type in ('seq_cls', 'reranker'):
                if build_seq_cls_head and loader is not None:
                    # Trained-adapter merge or merged-dir load: build the family generation class and
                    # attach the readout head below, instead of refusing.
                    model_cls = loader.resolve_model_cls(config)
                else:
                    model_cls_name = _seq_cls_plain_load_cls(config, loader, info.task_type)
                    import transformers

                    model_cls = getattr(transformers, model_cls_name, None) or loader.resolve_model_cls(config)
            elif loader is not None:
                # config rides along so two-layout families (JEV's text-only Qwen3.5) resolve
                # the layout-correct class for this weightless dummy build.
                model_cls = loader.resolve_model_cls(config)
            else:
                from transformers import AutoModelForCausalLM

                model_cls = AutoModelForCausalLM
            if hasattr(model_cls, '_tp_plan'):  # a None tp_plan breaks from_pretrained (legacy fix)
                model_cls._tp_plan = model_cls._tp_plan or {}
            if return_dummy_model:
                # Weightless cls(config) under the caller's init_empty_weights context; keep the
                # default dtype at the checkpoint's. transformers 5.x forbids instantiating Auto*
                # directly -- from_config is the supported weightless construction.
                origin_dtype = torch.get_default_dtype()
                torch.set_default_dtype(getattr(config, 'torch_dtype', None) or torch.float32)
                if hasattr(model_cls, 'from_config'):
                    # from_config re-resolves the class from config.auto_map, so a remote-code
                    # checkpoint needs the flag here too even though build_config already had it.
                    trust = {}
                    if getattr(config, 'auto_map', None):
                        trust['trust_remote_code'] = (True if model_config.trust_remote_code is None else
                                                      model_config.trust_remote_code)
                    model = model_cls.from_config(copy.deepcopy(config), **trust)
                else:
                    model = model_cls(copy.deepcopy(config))
                torch.set_default_dtype(origin_dtype)
            elif loader is not None and auto_model_cls is None and info.task_type not in ('seq_cls', 'reranker'):
                # Full family takeover lives in the loader's build_model; wrap the tp_plan context
                # here too because a family may override build_model (nesting is a no-op).
                if model_config.trust_remote_code is not None:
                    load_kwargs['trust_remote_code'] = model_config.trust_remote_code
                with _patch_tp_plan():
                    model = loader.build_model(model_dir, config, processor, **load_kwargs)
            else:
                # A use_kernels the user asked for wins over the redirect probe's fallback.
                for key, value in _hub_kernels_load_kwargs(getattr(model_config, '_use_hf', None)).items():
                    load_kwargs.setdefault(key, value)
                with _patch_tp_plan():
                    trust = {} if auto_model_cls is not None else {
                        'trust_remote_code':
                        True if model_config.trust_remote_code is None else model_config.trust_remote_code
                    }
                    model = model_cls.from_pretrained(model_dir, config=config, **trust, **load_kwargs)
            if loader is not None:
                model = loader.process_model(model)
            if build_seq_cls_head and info.task_type in ('seq_cls', 'reranker'):
                # Attach the same twinkle readout head the training build uses, so a trained adapter's
                # task_head.safetensors rows have a num_labels-wide module to land in during merge.
                from twinkle.model.tasks import get_task_spec_obj

                task_spec = get_task_spec_obj(info.task_type)
                head = task_spec.build_head(config, config.num_labels)
                task_spec.attach_transformers(model, head)
                # A merged/exported dir re-emits the trained head as task_head.safetensors; restore
                # its rows so the loaded model scores with the trained head, not a fresh random one.
                head_path = os.path.join(model_dir, 'task_head.safetensors')
                if os.path.isfile(head_path):
                    from safetensors.torch import load_file

                    tensors = dict(head.named_parameters())
                    tensors.update(dict(head.named_buffers()))
                    for key, value in load_file(head_path).items():
                        name = key[len('task_head.'):] if key.startswith('task_head.') else key
                        if name not in tensors:
                            raise ValueError(f'task_head.safetensors key {key!r} has no matching parameter in the '
                                             f'{info.task_type} head (expected {sorted(tensors)}).')
                        if value.shape != tensors[name].shape:
                            raise ValueError(f'task_head.safetensors {key} shape {tuple(value.shape)} != head '
                                             f'{name} shape {tuple(tensors[name].shape)}; --num_labels mismatch.')
                        tensors[name].data.copy_(value.to(tensors[name].dtype))
            if model_config.init_strategy is not None:
                _apply_raw_init_strategy(model, model_config.init_strategy)
            # Shared post-build seam: model_info/model_meta/model_dir, generation_config, pad id
            # write; an empty token list skips re-adding the tokens applied pre-build.
            ModelLoader.finalize_load(
                model, processor, info, model_dir, new_special_tokens=[], pad_token_id=pad_token_id)
        return model, processor


def _normalize_pad_eos(processor) -> int:
    """Make pad and eos ids both exist (pad defaults to eos and vice versa); returns the pad id.

    The fixed-format batch contract needs a pad id; a tokenizer declaring neither cannot produce
    one, which is a hard error rather than a silent ``None`` written into every batch.
    """
    # ``MistralCommonBackend`` IS a tokenizer carrying pad/eos ids; its inner ``.tokenizer`` object
    # has none, so the unwrap must stay capability-aware (unwrap_tokenizer handles this).
    from swift.dev.template.processor import unwrap_tokenizer

    tokenizer = unwrap_tokenizer(processor)
    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id
    if tokenizer.eos_token_id is None:
        tokenizer.eos_token_id = pad_token_id
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = pad_token_id
    if tokenizer.eos_token_id is None or tokenizer.pad_token_id is None:
        raise ValueError('the tokenizer declares neither pad_token_id nor eos_token_id; every fixed-format batch '
                         'needs a pad id. Register the special tokens on the checkpoint or pass a tokenizer that '
                         'declares them.')
    return pad_token_id


def _prepare_seq_cls_config(config, model_config: ModelConfig, info, pad_token_id) -> None:
    """Route a seq_cls/reranker load onto a num_labels-wide SequenceClassification head.

    Classification attrs live ON the config (HF only auto-parses num_labels when config is None);
    the head needs a pad id (eos fallback) to find the last token.
    """
    num_labels = model_config.num_labels if model_config.num_labels is not None else info.num_labels
    if num_labels is None:
        if info.task_type == 'reranker':
            num_labels = 1
        else:
            raise ValueError('ModelConfig.num_labels is required for task_type="seq_cls".')
    config.num_labels = num_labels
    if model_config.problem_type is not None:
        config.problem_type = model_config.problem_type
    elif info.problem_type is not None:
        config.problem_type = info.problem_type
    config.tie_word_embeddings = False
    if getattr(config, 'pad_token_id', None) is None:
        config.pad_token_id = pad_token_id
        # HF reads get_text_config().pad_token_id; VL-style checkpoints nest the text tower in
        # text_config, so set the nested one too or any batch_size > 1 forward raises.
        text_config = getattr(config, 'text_config', None)
        if text_config is not None and getattr(text_config, 'pad_token_id', None) is None:
            text_config.pad_token_id = pad_token_id


def _dtype_kwarg_name() -> str:
    """from_pretrained's dtype kwarg name for the installed transformers (``dtype`` since 4.56)."""
    import transformers
    from packaging import version

    return 'dtype' if version.parse(transformers.__version__) >= version.parse('4.56') else 'torch_dtype'


def _forward_experts_impl(load_kwargs: dict, experts_impl) -> None:
    """Forward experts_impl as from_pretrained's ``experts_implementation`` (transformers>=5 only)."""
    if experts_impl is None:
        return
    import transformers
    from packaging import version

    if version.parse(transformers.__version__) < version.parse('5.0.0'):
        if experts_impl != 'eager':
            raise ValueError('experts_impl is only supported in "transformers>=5.0.0".')
        return
    _set_load_kwarg(load_kwargs, 'experts_implementation', experts_impl)


def _hub_kernels_load_kwargs(use_hf: Optional[bool] = None) -> dict:
    """Route hub-kernel publisher verification through modelscope, or turn hub kernels off.

    kernels verifies the publisher over the network and raises when that call fails, so an offline
    host cannot load a kernelized family. Every checkpoint load path needs this, not just the
    loader's: seq_cls / reranker bases load through the direct Auto* call below.

    Only the ModelScope hub is redirected: with ``--use_hf`` (or ``hf://`` on the model id) the
    kernels keep their original HuggingFace source, which is what the caller asked for.
    """
    import transformers
    from packaging.version import Version

    from swift.dev.utils import use_hf_hub

    if use_hf if use_hf is not None else use_hf_hub():
        return {}
    if Version(transformers.__version__) < Version('5.25'):
        return {}
    try:
        from modelscope_hub.kernels import patch_kernels_hub
        patch_kernels_hub()
        import kernels._internals.hf_hub as kernels_hf_hub
        if not kernels_hf_hub._get_hf_api.__module__.startswith('modelscope_hub'):
            return {'use_kernels': False}
    except (ImportError, AttributeError):
        return {'use_kernels': False}
    return {}


@contextmanager
def _patch_tp_plan():
    """Hide ``WORLD_SIZE`` from transformers for the duration of a from_pretrained call.

    Under torchrun with several devices per process, transformers infers a tp_plan from
    ``WORLD_SIZE`` and fails the load; swapping the variable for the duration avoids the
    inference. dev's ``get_dist_setting`` reads the swapped name, so rank detection is unaffected.
    """
    import transformers
    from packaging import version

    world_size = os.environ.get('WORLD_SIZE')
    if (world_size is None or not _is_multi_gpu_per_process()
            or version.parse(transformers.__version__) < version.parse('4.50')):
        yield
        return
    logger.info('Patch tp_plan.')
    os.environ['_PATCH_WORLD_SIZE'] = world_size
    os.environ.pop('WORLD_SIZE')
    try:
        yield
    finally:
        os.environ['WORLD_SIZE'] = world_size


def _is_multi_gpu_per_process() -> bool:
    """Whether each process sees more than one device -- the shape that makes transformers
    infer a tp_plan from ``WORLD_SIZE`` during from_pretrained (legacy ``is_mp``)."""
    if os.environ.get('SWIFT_SINGLE_DEVICE_MODE', '0') == '1':
        return False
    from swift.dev.utils import get_dist_setting
    from swift.dev.utils.torch_utils import visible_device_count

    _, _, _, local_world_size = get_dist_setting()
    return visible_device_count() // max(local_world_size, 1) >= 2


def _apply_raw_init_strategy(model, init_strategy: str) -> None:
    """Re-initialize the weights a blank / partially-loaded config left uninitialized.

    Only parameters whose scale is non-finite or absurdly large (> 1e7) are touched, so a properly
    loaded checkpoint is left intact. The training path applies the same kernel inside twinkle's
    TransformersModel; this is the raw-HF twin for the transform loads.
    """
    import torch
    from torch import nn

    def high_dim(param, init):
        if param.dim() > 1:
            init(param)
        elif param.dim() == 1 and param.numel() > 0:
            nn.init.zeros_(param)

    initializers = {
        'zero':
        nn.init.zeros_,
        'uniform':
        lambda param: nn.init.uniform_(param, -0.1, 0.1),
        'normal':
        lambda param: nn.init.normal_(param, 0.0, 0.01),
        'xavier_uniform':
        lambda param: high_dim(param, nn.init.xavier_uniform_),
        'xavier_normal':
        lambda param: high_dim(param, nn.init.xavier_normal_),
        'kaiming_uniform':
        lambda param: high_dim(
            param, lambda value: nn.init.kaiming_uniform_(value, mode='fan_out', nonlinearity='leaky_relu', a=0.1)),
        'kaiming_normal':
        lambda param: high_dim(param, lambda value: nn.init.kaiming_normal_(value, mode='fan_in', nonlinearity='relu')),
        'orthogonal':
        lambda param: high_dim(param, nn.init.orthogonal_),
    }
    if init_strategy not in initializers:
        raise ValueError(f'Unknown init_strategy={init_strategy!r}; expected one of {sorted(initializers)}.')
    initialize = initializers[init_strategy]
    with torch.no_grad():
        for param in model.parameters():
            if param.numel() == 0:
                continue
            mean_abs = param.abs().mean()
            std = param.std()
            if not torch.isfinite(mean_abs) or not torch.isfinite(std) or mean_abs > 1e7 or std > 1e7:
                initialize(param)


def build_dp_mesh(distributed_config: DistributedConfig, sequence_parallel_size: int = 1) -> Optional['DeviceMesh']:
    """The transformers-backend data-parallel DeviceMesh (dp x ulysses), for local AND ray modes.

    Local reads Platform.get_world_size(), ray reads the trainer's card count (world_size); local + sp=1
    with no spec returns None. dp spans ALL ranks, so SP peers share one data rank (identical samples).

    This is also the ONLY seam that reads and validates ``parallel_spec`` on the supervised local
    path: callers must not gate it behind ``sequence_parallel_size > 1``, or with SP=1 nothing
    parses the spec and an unknown value is not even rejected.
    """
    from twinkle import DeviceMesh

    spec = distributed_config.parallel_spec
    is_ray = distributed_config.mode == 'ray'

    if is_ray:
        world = distributed_config.world_size
    else:
        from twinkle.utils import Platform

        world = Platform.get_world_size()

    if spec:
        mesh = DeviceMesh.from_spec(spec, world_size=world)
        # from_sizes silently grows a world of 1 to the spec's rank product; fail here, at the
        # one seam every caller shares, instead of deep inside the worker's mesh init.
        if mesh.mesh.size != world:
            raise ValueError(f'parallel_spec {spec!r} implies {mesh.mesh.size} ranks, but the trainer has '
                             f'{world} cards; size the cards (or the spec) so they agree.')
        if sequence_parallel_size > 1 and (mesh.ulysses_size or 1) != sequence_parallel_size:
            raise ValueError(f'parallel_spec {spec!r} has ulysses_size={mesh.ulysses_size or 1}, '
                             f'but sequence_parallel_size={sequence_parallel_size}.')
        return mesh

    if not is_ray and sequence_parallel_size <= 1:
        return None

    if sequence_parallel_size > 1:
        if world < 2:
            raise ValueError(f'sequence_parallel_size={sequence_parallel_size} requires WORLD_SIZE>=2; '
                             'a single process has no ranks to split a sequence across.')
        if world % sequence_parallel_size != 0:
            raise ValueError(f'world_size={world} is not divisible by sequence_parallel_size={sequence_parallel_size}.')
    if distributed_config.fsdp and sequence_parallel_size > 1:
        return DeviceMesh.from_sizes(world_size=world, dp_size=1, fsdp_size=world, ulysses_size=sequence_parallel_size)
    return DeviceMesh.from_sizes(world_size=world, dp_size=world, ulysses_size=sequence_parallel_size)


#: ModelConfig fields the remote CLIENT itself reads (served id, family key, task, head size,
#: loss selector); every other field describes the server's build and build_model refuses it
#: instead of dropping it silently.
_REMOTE_CLIENT_MODEL_FIELDS = frozenset({'model', 'model_type', 'num_labels', 'task_type', 'problem_type'})


def build_model(
    model_config: ModelConfig,
    distributed_config: DistributedConfig,
    train_config: Optional[TrainConfig] = None,
    tuner_config: Optional[TunerConfig] = None,
    device_mesh: Optional['DeviceMesh'] = None,
    quantize_config: Optional[QuantizeConfig] = None,
    megatron_config: Optional[MegatronConfig] = None,
    moe_config: Optional['MoEConfig'] = None,
    remote_group: Optional[str] = None,
    instance_id: Optional[str] = None,
    enable_router_replay: bool = False,
    torch_dtype: Optional[str] = None,
) -> TrainableModel:
    """ModelConfig + DistributedConfig -> a twinkle-native Model (no loss/optim yet).

    megatron -> MegatronModel (bridge), else TransformersModel; device_mesh is transformers-only.
    ``torch_dtype`` overrides parameter loading dtype on the transformers branch only; compute
    precision continues to follow ModelConfig.torch_dtype.

    mode='remote' self-dispatches to the twinkle-client handle: the placement inputs describe the
    LOCAL actor layout the server owns, so the remote branch accepts and ignores them; knobs
    that would silently die server-side are refused instead.
    """
    if distributed_config.mode == 'remote':
        from swift.dev.config import ModelConfig
        from swift.dev.config.validate import _changed_fields
        from .remote import build_remote_model

        every_model_field = {f.name for f in dataclasses.fields(ModelConfig)}
        server_owned = sorted(
            (every_model_field - _REMOTE_CLIENT_MODEL_FIELDS).intersection(_changed_fields(model_config)))
        if server_owned:
            raise ValueError(f'--mode remote ignores {server_owned} of the model config: the server owns the served '
                             f'model (everything but {sorted(_REMOTE_CLIENT_MODEL_FIELDS)}). Configure them on the '
                             'server deployment, or run mode=local/ray.')
        if quantize_config is not None and quantize_config.quant_method is None:
            quantize_config = None
        for name, value in (('quantize_config', quantize_config), ('megatron_config', megatron_config), ('moe_config',
                                                                                                         moe_config)):
            # The CLI always hands down default-empty Config objects; only EXPLICITLY set knobs
            # would silently die server-side, so refuse those -- a default-empty config carries none.
            if value is not None and _changed_fields(value):
                raise ValueError(f'--mode remote ignores {name}: the served engine (quantization, the '
                                 'megatron/moe layout) is configured server-side by its deployment, not by '
                                 f'this client. Drop --{name.replace("_config", "")} or run mode=local/ray.')
        return build_remote_model(model_config, distributed_config)
    # Aux models (teacher/reference/reward) arrive as bare hub ids that never pass _resolve_model;
    # resolve here so callers may hand in either form -- a local path short-circuits the download.
    if model_config.model:
        from swift.dev.utils.hub import safe_snapshot_download

        if model_config.model_type is None:
            # Pin the family from the ORIGINAL id before it is lost to the hash-named snapshot
            # path; without it downstream re-resolution falls back to the generic family-less
            # load, which the decision task's head-attachment guard rejects.
            from swift.dev.model.loader import match_model_type

            model_ref = getattr(model_config, '_model_id_or_path', None) or model_config.model
            model_config.model_type = match_model_type(model_ref)
        model_config.model = safe_snapshot_download(model_config.model, revision=model_config.model_revision)
    if distributed_config.is_megatron:
        return _build_megatron_model(
            model_config,
            distributed_config,
            train_config,
            megatron_config=megatron_config,
            moe_config=moe_config,
            remote_group=remote_group,
            instance_id=instance_id,
            enable_router_replay=enable_router_replay,
        )
    mixed_precision = mixed_precision_for(model_config.torch_dtype)
    if torch_dtype is not None:
        model_config = copy.copy(model_config)
        model_config.torch_dtype = torch_dtype
    return _build_transformers_model(
        model_config,
        distributed_config,
        train_config,
        tuner_config,
        device_mesh,
        quantize_config=quantize_config,
        remote_group=remote_group,
        instance_id=instance_id,
        enable_router_replay=enable_router_replay,
        mixed_precision=mixed_precision,
    )


def apply_full_param_freeze(
    model: TrainableModel,
    train_config: Optional[TrainConfig],
    tuner_config: Optional[TunerConfig] = None,
) -> None:
    """Consume TrainConfig's freeze/trainable knobs AND TunerConfig's tower freeze on a full model.

    Full-param path only (adapters select via target_modules); must run BEFORE configure_optimizer
    (param groups build from requires_grad). Tower freezes are forwarded as ``freeze_towers`` and
    resolved against the backend's OWN parameter-name space inside twinkle, so they apply on both
    backends. No-op when no knob is set and no tuner config is given.
    """
    freeze_towers = None
    if tuner_config is not None:
        freeze_towers = {
            'language_model': bool(tuner_config.freeze_llm),
            'vision_tower': bool(tuner_config.freeze_vit),
            'aligner': bool(tuner_config.freeze_aligner),
        }
    if train_config is None and freeze_towers is None:
        return
    freeze_names = train_config.freeze_parameters if train_config is not None else []
    trainable_names = train_config.trainable_parameters if train_config is not None else []
    freeze_regex = train_config.freeze_parameters_regex if train_config is not None else None
    trainable_regex = train_config.trainable_parameters_regex if train_config is not None else None
    freeze_ratio = train_config.freeze_parameters_ratio if train_config is not None else 0.0
    freeze_names = list(freeze_names or [])
    if not (freeze_ratio or freeze_names or freeze_regex or trainable_names or trainable_regex or freeze_towers):
        return
    kwargs = {
        'freeze_ratio': freeze_ratio,
        'freeze_names': freeze_names,
        'freeze_regex': freeze_regex,
        'trainable_names': trainable_names,
        'trainable_regex': trainable_regex,
    }
    if freeze_towers is not None:
        kwargs['freeze_towers'] = freeze_towers
    model.freeze_parameters(**kwargs)


def build_ref_model(
    *,
    name: str,
    model_id: Optional[str],
    model_config: ModelConfig,
    template,
    distributed_config: DistributedConfig,
    device_mesh: Any = None,
    parallel_spec: Optional[str] = None,
    adapters: Sequence[str] = (),
    policy_model: Any = None,
    disable_adapter: bool = False,
    model_type: Optional[str] = None,
    model_revision: Optional[str] = None,
    instance_id: Optional[str] = None,
    deepspeed: Optional[str] = None,
    template_config: Optional['TemplateConfig'] = None,
    megatron_config: Optional[MegatronConfig] = None,
    moe_config: Optional['MoEConfig'] = None,
    train_config: Optional[TrainConfig] = None,
) -> Optional[Any]:
    """One frozen auxiliary (reference / teacher), as the BARE twinkle model (cookbook shape).

    ``disable_adapter`` returns the policy model itself (forward it with ``disable_lora=True``);
    empty ``model_id`` returns ``None``. Otherwise the frozen model is built in its own remote
    group ``name`` sized by the GIVEN ``device_mesh`` (None = single rank) with the single frozen
    adapter installed. ``model_type`` / ``model_revision`` override the policy's metadata;
    ``instance_id`` disambiguates same-group actors; ``deepspeed`` is the teacher-only engine
    config. A same-family auxiliary shares the policy's ``megatron_config`` / ``moe_config`` /
    ``train_config`` on both backends (model-build flags such as ``gradient_checkpointing`` reach the
    frozen reference); on megatron this also keeps the logps comparable.
    """
    if disable_adapter:
        if policy_model is None:
            raise ValueError(f'{name}: disable_adapter=True needs the policy model (the shared-weights view).')
        return policy_model
    if not model_id:
        return None
    if distributed_config.mode == 'remote':
        # mode='remote': the auxiliary is another served-model handle; a frozen adapter preload
        # is the server deployment's own configuration, so refusing it here keeps knobs from
        # silently not applying.
        if template_config is None:
            raise ValueError(f'{name}: build_ref_model needs template_config under mode=remote: the served '
                             'auxiliary rebuilds the dev Template server-side from its serialized spec.')
        from swift.dev.builder.remote import build_remote_model, configure_remote_processor

        if adapters:
            raise ValueError(f'{name}: --mode remote does not support frozen adapter lists ({list(adapters)!r}): a '
                             'served auxiliary carries its adapter in the server-side deployment. Bake it into '
                             'the served model, or run mode=ray.')
        config = copy.copy(model_config)
        config.model = model_id
        if model_type is not None:
            config.model_type = model_type
        if model_revision is not None:
            config.model_revision = model_revision
        frozen = build_remote_model(config, distributed_config)
        # set_template/set_processor are TrainingRequests: the served auxiliary needs a training
        # record -- an untrained LoRA (zero B matrices = base-model forward) that nothing steps.
        from peft import LoraConfig

        from swift.dev.builder.adapter import _lora_common_kwargs
        # TunerConfig is TYPE_CHECKING-only at module level; the default-config record needs it at runtime.
        from swift.dev.config import TunerConfig

        frozen.add_adapter_to_model('default', LoraConfig(**_lora_common_kwargs(TunerConfig(), task_type=None)))
        configure_remote_processor(frozen, template_config, model_config, distributed_config)
        return frozen
    if template_config is None:
        raise ValueError(f'{name}: build_ref_model needs template_config: the frozen processor pads like the policy.')
    from swift.dev.processor import InputProcessor, input_processor_kwargs

    config = copy.copy(model_config)
    config.model = model_id
    if model_type is not None:
        config.model_type = model_type
    if model_revision is not None:
        config.model_revision = model_revision
    dist = frozen_auxiliary_distributed_config(
        distributed_config,
        device_mesh.world_size if device_mesh else 1,
        parallel_spec=parallel_spec,
        deepspeed=deepspeed,
    )
    # process.py defaults ref_model_type to the policy's model_type, so an explicit model_type equal to the
    # policy's is still the SAME family (share train_config etc.); only a different ref architecture opts out.
    same_family = model_type is None or model_type == model_config.model_type
    if same_family and train_config is not None and train_config.neftune_noise_alpha:
        # NEFTune perturbs the embeddings of the model being trained; the frozen reference must score
        # the same samples against the unperturbed embeddings, so it drops this one flag only.
        train_config = dataclasses.replace(train_config, neftune_noise_alpha=None)
    frozen = build_model(
        config,
        dist,
        # A same-family frozen auxiliary shares the policy's train_config on BOTH backends so build flags reach
        # it (--gradient_checkpointing false must disable gc on the reference too, and megatron needs logp parity).
        train_config if same_family else None,
        device_mesh=device_mesh,
        megatron_config=megatron_config if same_family else None,
        moe_config=moe_config if same_family else None,
        remote_group=name,
        instance_id=instance_id,
    )
    # Freeze every parameter so mcore DDP skips the fp32 grad buffer entirely; must run before
    # the lazy DDP wrap at forward_only and before any optimizer construction.
    frozen.freeze_parameters(freeze_regex='.*')
    if len(adapters) > 1:
        raise ValueError(f'{name} currently supports exactly one frozen adapter per auxiliary model.')
    processor_options = input_processor_kwargs(template, template_config, dist, config)
    if adapters:
        frozen.add_adapter_to_model(f'{name}_adapter', adapters[0], is_trainable=False)
        frozen.set_processor(InputProcessor, adapter_name=f'{name}_adapter', **processor_options)
        frozen.set_template(template, adapter_name=f'{name}_adapter')
    else:
        frozen.set_processor(InputProcessor, **processor_options)
        frozen.set_template(template)
    # Adapter additions create fresh modules in training mode, so put the finished tree in eval last.
    frozen.set_eval_mode()
    return frozen


def frozen_auxiliary_distributed_config(
    distributed_config: DistributedConfig,
    world_size: int,
    *,
    parallel_spec: Optional[str] = None,
    deepspeed: Optional[str] = None,
) -> DistributedConfig:
    """The DistributedConfig a FROZEN auxiliary model (reference / teacher / reward) is built with.

    Inherits only the run's backend identity and forces mode='ray' (RL never runs local); NOT the
    trainer's parallel layout/deepspeed -- a forward-only auxiliary is sized by world_size alone.
    """
    from swift.dev.config import DistributedConfig as _DistributedConfig

    return _DistributedConfig(
        mode='ray',
        backend=distributed_config.backend,
        bridge_backend=distributed_config.bridge_backend,
        parallel_spec=parallel_spec or f'dp{world_size}',
        deepspeed=deepspeed,
        # A forward-only auxiliary never steps an optimizer: the distributed optimizer's fp32
        # main-param buffer is pure waste and can OOM the card on a large teacher.
        use_distributed_optimizer=False,
    )


def _seq_cls_mapping_covers(config) -> bool:
    """Whether transformers' seq_cls auto-mapping can build a head for this config's model_type."""
    from transformers.models.auto.modeling_auto import MODEL_FOR_SEQUENCE_CLASSIFICATION_MAPPING_NAMES

    return getattr(config, 'model_type', None) in MODEL_FOR_SEQUENCE_CLASSIFICATION_MAPPING_NAMES


def _seq_cls_model_cls(config, model_loader=None) -> Tuple[str, bool]:
    """The class a seq_cls / reranker checkpoint builds with, by name, and whether it is the
    checkpoint's own (remote-code) class.

    A remote-code reward checkpoint may map only AutoModel in its auto_map and bring its own
    head; honor the family loader's declared class when it resolves the auto_map, and the caller
    then loads with trust_remote_code.

    A config transformers' seq_cls mapping does not cover (e.g. Qwen3VL) cannot build
    AutoModelForSequenceClassification; fall back to the family generation class (the v4 seam) and
    let the caller attach a twinkle SeqClsHead before wrap instead of an in-model HF head.
    """
    model_cls_name = 'AutoModelForSequenceClassification'
    auto_map = getattr(config, 'auto_map', None)
    if model_loader is not None and auto_map and model_cls_name not in auto_map:
        loader_cls = model_loader.resolve_model_cls(config)
        if getattr(loader_cls, '__name__', '') in auto_map:
            return loader_cls.__name__, True
    if (model_loader is not None and not _seq_cls_mapping_covers(config)
            and getattr(config, 'model_type', None) is not None and not (auto_map and model_cls_name in auto_map)):
        # Only a real, uncovered model_type (e.g. Qwen3VL) needs the generation-class fallback; a
        # native config with no model_type, or remote code that maps seq_cls itself, keeps seq_cls.
        return model_loader.resolve_model_cls(config).__name__, False
    return model_cls_name, False


def _seq_cls_needs_task_head(config, model_loader=None) -> bool:
    """Whether a seq_cls / reranker load rides a twinkle readout head: only the generation-class
    fallback does, since the in-mapping class and the checkpoint's remote code build their own head."""
    model_cls_name, remote_code = _seq_cls_model_cls(config, model_loader)
    return not remote_code and model_cls_name != 'AutoModelForSequenceClassification'


def _seq_cls_plain_load_cls(config, model_loader, task_type) -> str:
    """The class a plain seq_cls load may build: an in-mapping seq_cls class or remote code.

    The generation-class fallback of :func:`_seq_cls_model_cls` carries no classification head;
    only the training build attaches a twinkle ``SeqClsHead`` before wrap, so a plain load (export,
    quantize, merge) of that fallback would hand out a headless model.
    """
    model_cls_name, remote_code = _seq_cls_model_cls(config, model_loader)
    if model_cls_name != 'AutoModelForSequenceClassification' and not remote_code:
        raise ValueError(f'task_type={task_type!r} for model_type={config.model_type!r} has no '
                         '*ForSequenceClassification class and cannot be loaded as a plain model: the '
                         'classification head is attached by the training build (build_model), not by this '
                         'load path. Build the trained model through the training builder to export, quantize '
                         'or merge it.')
    return model_cls_name


def _apply_seq_cls_head(kwargs: dict, model_config: ModelConfig, config, model_loader=None) -> None:
    """Route a seq_cls/reranker model to a num_labels-wide SequenceClassification head.

    Classification attrs live ON the config (HF only auto-parses num_labels when config is None);
    reranker defaults num_labels=1; the head needs a pad id (eos fallback) to find the last token.
    """
    num_labels = model_config.num_labels
    if num_labels is None:
        if model_config.task_type == 'reranker':
            num_labels = 1
        else:
            raise ValueError('ModelConfig.num_labels is required for task_type="seq_cls".')
    config.num_labels = num_labels
    if model_config.problem_type is not None:
        config.problem_type = model_config.problem_type
    config.tie_word_embeddings = False

    if getattr(config, 'pad_token_id', None) is None:
        # Source the tokenizer from the resolved dev loader when there is one, else AutoTokenizer.
        if model_loader is not None:
            processor = model_loader.build_processor(model_config.model, config, revision=model_config.model_revision)
        else:
            from transformers import AutoTokenizer

            processor = AutoTokenizer.from_pretrained(
                model_config.model, revision=model_config.model_revision, trust_remote_code=True)
        from swift.dev.template.processor import unwrap_tokenizer

        tokenizer = unwrap_tokenizer(processor)
        # Set on the text config too: HF's seq_cls forward reads get_text_config().pad_token_id,
        # which is the nested text_config on VL-style checkpoints (see _prepare_seq_cls_config).
        config.pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        text_config = getattr(config, 'text_config', None)
        if text_config is not None:
            text_config.pad_token_id = config.pad_token_id
    model_cls_name, remote_code = _seq_cls_model_cls(config, model_loader)
    if remote_code:
        kwargs['trust_remote_code'] = True
    kwargs['model_cls'] = model_cls_name
    kwargs['config'] = config
    if not remote_code and model_cls_name != 'AutoModelForSequenceClassification':
        # The generation-class fallback carries no classification head; twinkle attaches a SeqClsHead before
        # wrap so the readout yields the num_labels score. The in-mapping *ForSequenceClassification builds its own.
        kwargs['task'] = model_config.task_type
        kwargs['num_labels'] = num_labels


def _apply_unsloth_kwargs(
    kwargs: dict,
    model_config: ModelConfig,
    tuner_config: Optional[TunerConfig],
    train_config: Optional[TrainConfig],
    quantize_config: Optional[QuantizeConfig],
) -> None:
    """Add the UnslothModel-only kwargs to an otherwise unchanged TransformersModel kwargs dict.

    unsloth rebuilds the module graph around a causal-LM checkpoint: seq_cls/reranker heads have
    nowhere to land, BNB rides load_in_4bit/8bit, None tuner_config means full_finetuning.
    """
    if model_config.task_type in ('seq_cls', 'reranker', 'generative_reranker'):
        raise NotImplementedError(f'backend="unsloth" supports causal_lm only; task_type='
                                  f'{model_config.task_type!r} needs a head unsloth does not build.')
    kwargs['full_finetuning'] = not has_adapter(tuner_config)
    if quantize_config is not None and quantize_config.quant_method is not None:
        if quantize_config.quant_method != 'bnb':
            raise NotImplementedError(f'backend="unsloth" only supports BNB load-time quantization, got '
                                      f'{quantize_config.quant_method!r}. Use the default backend for this method.')
        if quantize_config.quant_bits == 4:
            kwargs.update(load_in_4bit=True, load_in_8bit=False)
        elif quantize_config.quant_bits == 8:
            kwargs.update(load_in_4bit=False, load_in_8bit=True)
        else:
            raise ValueError(f'Unsloth BNB supports quant_bits 4 or 8, got {quantize_config.quant_bits!r}.')
    # unsloth compiles kernels for a fixed length; leave its own 2048 default when unset.
    if model_config.max_model_len:
        kwargs['max_seq_length'] = model_config.max_model_len
    # unsloth installs its offloaded checkpointing inside get_peft_model -- use_gradient_checkpointing
    # is the only lever; it never sees twinkle's gradient_checkpointing kwarg.
    if train_config is not None and not train_config.gradient_checkpointing:
        kwargs['use_gradient_checkpointing'] = False
    # The plain transformers post-load surgery has no seam in unsloth's rebuilt graph: reject rather
    # than let these constructor kwargs silently no-op.
    if model_config.new_special_tokens:
        raise NotImplementedError(
            'new_special_tokens is not supported with backend="unsloth": unsloth owns construction and '
            'may load a quantized base whose embeddings cannot be resized after the fact. Add the tokens to '
            'the checkpoint upstream, or drop --backend unsloth.')
    if model_config.init_strategy is not None:
        raise NotImplementedError(
            'init_strategy is not supported with backend="unsloth": unsloth always loads a real '
            'checkpoint (no from-config blank init), so there are no uninitialized weights to re-init, and '
            're-initializing a quantized base would corrupt it. Drop init_strategy for this backend.')
    if train_config is not None and train_config.use_liger_kernel:
        raise NotImplementedError(
            'use_liger_kernel is not composed with backend="unsloth": unsloth already patches the module '
            'graph with its own Triton kernels, so Liger kernelize would double-patch the same ops. Disable '
            'use_liger_kernel for this backend.')


def _apply_ray_placement(
    kwargs: dict,
    distributed_config: DistributedConfig,
    remote_group: str = 'model',
    device_mesh: Optional['DeviceMesh'] = None,
    instance_id: Optional[str] = None,
) -> None:
    """Place the transformers model in a remote DeviceGroup under mode='ray'.

    A caller-supplied mesh (a frozen reward model's parallel_spec) is installed as-is; only when
    there is none is the default pure-DP mesh synthesized. Local mode leaves both unset.
    """
    if distributed_config.mode == 'local':
        return
    if device_mesh is None:
        device_mesh = build_dp_mesh(distributed_config)
    kwargs['device_mesh'] = device_mesh
    kwargs['remote_group'] = remote_group
    if instance_id is not None:
        kwargs['instance_id'] = instance_id


def _resolve_model_loader(model_config: ModelConfig):
    """Resolve the explicitly requested or inferred dev model family loader.

    ``model_type`` may be a family key, a ModelLoader subclass, or a plugin source; a resolved
    loader is authoritative and an unknown explicit value fails instead of re-matching the name.
    """
    from swift.dev.model.loader import LoaderModelInfo, resolve_loader_cls

    loader_cls = resolve_loader_cls(model_config.model_type, model_config.model)
    if loader_cls is None:
        return None
    model_info = LoaderModelInfo(
        model_type=loader_cls.model_type or model_config.model_type,
        model_dir=model_config.model,
        max_model_len=model_config.max_model_len,
        rope_scaling=model_config.rope_scaling if isinstance(model_config.rope_scaling, dict) else None,
        task_type=model_config.task_type,
        num_labels=model_config.num_labels,
        problem_type=model_config.problem_type,
    )
    return loader_cls(model_info)


def effective_trust_remote_code(model_config: ModelConfig) -> Optional[bool]:
    """The ``trust_remote_code`` a model-side load (sampler engine, deployment, resource estimation)
    uses: the user's explicit value, else ``True`` for a family loader that declares remote code,
    else ``None``. ``None`` leaves the key out, so each engine keeps its own default; an undeclared
    loader's class default ``False`` is not a statement and must not be fed to the engine.
    """
    if model_config.trust_remote_code is not None:
        return model_config.trust_remote_code
    loader = _resolve_model_loader(model_config)
    return True if loader is not None and loader.trust_remote_code else None


def _build_hf_config(model_config: ModelConfig, model_loader=None):
    """Build the one HF config shared by Transformers and Megatron model construction.

    The family loader's ``build_config`` / ``process_config`` (else the plain ``AutoConfig``), then
    :func:`_apply_rope_scaling` on the result.
    """
    from swift.dev.utils import HfConfigFactory

    trust = model_config.trust_remote_code
    if model_loader is not None:
        kwargs = {} if trust is None else {'trust_remote_code': trust}
        config = model_loader.build_config(model_config.model, revision=model_config.model_revision, **kwargs)
        config = model_loader.process_config(config)
    else:
        from transformers import AutoConfig

        effective = True if trust is None else trust
        config = HfConfigFactory.load_hf_config(
            model_config.model, revision=model_config.model_revision, trust_remote_code=effective)
        if config is None:
            config = AutoConfig.from_pretrained(
                model_config.model, revision=model_config.model_revision, trust_remote_code=effective)
    _apply_rope_scaling(config, model_config)
    from swift.dev.model.loader.base import ModelLoader

    # keeps_rope_parameters is a family declaration: the base class does not carry it.
    compat_cls = type(model_loader) if model_loader is not None else ModelLoader
    compat_cls._compat_rope_scaling(config, remote_code=effective_trust_remote_code(model_config))
    return config


def _apply_rope_scaling(config, model_config: ModelConfig):
    """Write the requested rope_scaling / max_model_len into ``config`` (in place).

    rope_scaling mirrors legacy ``_init_rope_scaling``: names map to {'type': name}; a factor-less
    rope derives it from max_model_len / origin, and the budget (origin * factor) is served length.
    Split out of :func:`_build_hf_config` so the training builder can apply it to a config that came
    from ``ModelLoader.prepare`` -- the two must agree on what a requested rope means.
    """
    from swift.dev.utils import HfConfigFactory

    rope_scaling = model_config.rope_scaling
    if isinstance(rope_scaling, str):
        if rope_scaling not in ('linear', 'dynamic', 'yarn'):
            raise ValueError('ModelConfig.rope_scaling must be a JSON object or one of: linear, dynamic, yarn.')
        rope_scaling = {'type': rope_scaling}
    elif rope_scaling is not None:
        if not isinstance(rope_scaling, dict):
            raise TypeError('ModelConfig.rope_scaling must resolve to a dict or a supported strategy name.')
        rope_scaling = copy.deepcopy(rope_scaling)
    current_rope = HfConfigFactory.get_config_attr(config, 'rope_scaling')
    # Adopt the checkpoint's rope only when a max_model_len is given to re-derive its factor against
    # (legacy adopts + pops unconditionally but then has nothing to rebuild the factor from).
    if rope_scaling is None and current_rope and model_config.max_model_len is not None:
        rope_scaling = copy.deepcopy(current_rope)
        rope_scaling.pop('factor', None)

    if rope_scaling is not None:
        rope_type = rope_scaling.get('rope_type', rope_scaling.get('type', 'default'))
        if 'factor' not in rope_scaling and model_config.max_model_len is None and rope_type == 'default':
            # Legacy's "fix megatron qwen2_5_vl" short-circuit: write such a rope through verbatim.
            HfConfigFactory.set_config_attr(config, 'rope_scaling', rope_scaling)
        else:
            origin_max_len = rope_scaling.get('original_max_position_embeddings')
            if origin_max_len is None and current_rope:
                origin_max_len = current_rope.get('original_max_position_embeddings')
                if origin_max_len is None and current_rope.get('factor'):
                    current_max_len = HfConfigFactory.get_max_model_len(config)
                    if current_max_len is not None:
                        origin_max_len = int(current_max_len / current_rope['factor'])
            if origin_max_len is None:
                origin_max_len = HfConfigFactory.get_max_model_len(config)
            # The early-return above handled the factor-less default case, so reaching here with no
            # factor means a max_model_len to derive it from is mandatory (legacy asserts the same).
            if 'factor' not in rope_scaling:
                if model_config.max_model_len is None:
                    raise ValueError('ModelConfig.max_model_len is required when rope_scaling has no factor.')
                if origin_max_len is None:
                    raise ValueError('The checkpoint does not declare a maximum length needed to derive rope_scaling.')
                rope_scaling['factor'] = max(float(math.ceil(model_config.max_model_len / origin_max_len)), 1.0)
            if origin_max_len is not None:
                rope_scaling.setdefault('original_max_position_embeddings', origin_max_len)
            HfConfigFactory.set_config_attr(config, 'rope_scaling', rope_scaling)

            # The rope budget is origin * factor: adopt it as the served context when no max_model_len
            # was requested; warn when the request exceeds the scaling's trained range.
            factor = rope_scaling.get('factor')
            if factor is not None and origin_max_len is not None:
                rope_model_len = int(origin_max_len * factor)
                if model_config.max_model_len is None:
                    HfConfigFactory.set_max_model_len(config, rope_model_len)
                elif model_config.max_model_len > rope_model_len:
                    logger.warning(
                        f'rope_scaling budget ({rope_model_len} = {factor} * {origin_max_len}) is smaller than '
                        f'max_model_len ({model_config.max_model_len}); positions beyond the budget are not '
                        'covered by the scaling.')

    if model_config.max_model_len is not None:
        HfConfigFactory.set_max_model_len(config, model_config.max_model_len)


def _set_load_kwarg(kwargs: dict, name: str, value) -> None:
    """Set a named load option, rejecting disagreement with ``model_kwargs``."""
    if value is None:
        return
    if name in kwargs and kwargs[name] != value:
        raise ValueError(f'ModelConfig.model_kwargs[{name!r}]={kwargs[name]!r} conflicts with {name}={value!r}.')
    kwargs[name] = value


def _add_special_tokens_or_refuse(tokenizer, tokens: List[str]) -> int:
    """Grow the vocabulary, naming the tokenizer when it cannot.

    Judged by capability, not by class: the tekken backend (``MistralCommonBackend``) raises
    ``NotImplementedError`` from ``add_special_tokens`` / ``add_tokens`` / ``_add_tokens`` by design,
    and the raw upstream error from inside transformers names neither the flag nor the fix.
    """
    try:
        return tokenizer.add_special_tokens({'additional_special_tokens': tokens})
    except NotImplementedError as e:
        raise ValueError(
            f"--new_special_tokens is not supported by this checkpoint's tokenizer "
            f'({type(tokenizer).__name__}): its add_special_tokens raises NotImplementedError. '
            'Drop --new_special_tokens, or pick a checkpoint whose tokenizer can grow its vocabulary.') from e


def resolve_new_special_tokens(model_config: ModelConfig) -> List[str]:
    """Expand ``new_special_tokens`` into a flat token list on the driver.

    A ``.txt`` entry is a file of whitespace-separated tokens; any other entry is a literal --
    resolved driver-side so only serializable strings cross the Ray boundary.
    """
    special_tokens: List[str] = []
    for token in model_config.new_special_tokens or []:
        if token.endswith('.txt'):
            if not os.path.isfile(token):
                raise FileNotFoundError(f'new_special_tokens file does not exist: {token}')
            with open(token, 'r', encoding='utf-8') as file:
                special_tokens.extend(file.read().split())
        else:
            special_tokens.append(token)
    return special_tokens


def apply_new_special_tokens(model, processor, config, new_special_tokens: List[str]) -> None:
    """Grow the tokenizer's special set and resize a raw-loaded model's embeddings to match.

    Twin of the training constructors' ``new_special_tokens`` for models loaded outside them.
    The addition is idempotent and the resize triggers whenever the embedding matrix trails the
    tokenizer, so call order cannot drop the resize.
    """
    from swift.dev.utils import HfConfigFactory

    if not new_special_tokens:
        return
    from swift.dev.template.processor import unwrap_tokenizer

    tokenizer = unwrap_tokenizer(processor)
    num_new = tokenizer.add_special_tokens({'additional_special_tokens': list(new_special_tokens)})
    if num_new:
        logger.info('Added %s new special tokens.', num_new)
    origin_vocab_size = HfConfigFactory.get_config_attr(config, 'vocab_size')
    if origin_vocab_size is None or origin_vocab_size >= len(tokenizer):
        return
    # 128-alignment matches the checkpoint's embedding stride; the head must cover every token.
    vocab_size = math.ceil(len(tokenizer) / 128) * 128
    HfConfigFactory.set_config_attr(config, 'vocab_size', vocab_size)
    model.resize_token_embeddings(vocab_size)


def _build_transformers_model(
    model_config: ModelConfig,
    distributed_config: DistributedConfig,
    train_config: Optional[TrainConfig] = None,
    tuner_config: Optional[TunerConfig] = None,
    device_mesh: Optional['DeviceMesh'] = None,
    quantize_config: Optional[QuantizeConfig] = None,
    remote_group: Optional[str] = None,
    instance_id: Optional[str] = None,
    enable_router_replay: bool = False,
    mixed_precision: Optional[str] = None,
) -> TrainableModel:
    import torch

    from swift.dev.model import TransformersModel

    if not model_config.model:
        raise ValueError('ModelConfig.model (path/id) is required')

    kwargs: dict = dict(model_config.model_kwargs or {})
    kwargs['model_id'] = model_config.model
    # torch_dtype is a Literal, so getattr always resolves; forward to from_pretrained under the
    # kwarg name the installed transformers accepts ('dtype' since 4.56, 'torch_dtype' before).
    if model_config.torch_dtype:
        _set_load_kwarg(kwargs, _dtype_kwarg_name(), getattr(torch, model_config.torch_dtype))
    from swift.dev.model.loader.base import ModelLoader

    _set_load_kwarg(kwargs, 'attn_implementation', ModelLoader.resolve_hf_attn_impl(model_config.attn_impl))
    _set_load_kwarg(kwargs, 'experts_implementation', model_config.experts_impl)
    _set_load_kwarg(kwargs, 'revision', model_config.model_revision)
    _set_load_kwarg(kwargs, 'max_memory', model_config.max_memory)

    # Resolve a dev family loader and build the config once so caller overrides reach custom loaders.
    model_loader = _resolve_model_loader(model_config)
    hf_config = _build_hf_config(model_config, model_loader)
    if model_loader is None:
        # The download rewrites model to the cache dir, which matches no registered id; re-resolve
        # from the checkpoint's own model_type or model_arch (freeze_vit / all-linear) degrades.
        model_loader = _resolve_model_loader(dataclasses.replace(model_config, model_type=hf_config.model_type))
        if model_loader is not None:
            hf_config = _build_hf_config(model_config, model_loader)
    kwargs['config'] = hf_config
    # MoE aux loss: twinkle adds any `aux_loss` it finds to the training loss; HF only emits it with
    # output_router_logits on. Opt-in (0.0 default leaves the checkpoint's own config untouched).
    if train_config is not None and train_config.router_aux_loss_coef:
        hf_config.router_aux_loss_coef = train_config.router_aux_loss_coef
        hf_config.output_router_logits = True

    # seq_cls / reranker ride a num_labels-wide SequenceClassification head (reranker = num_labels=1;
    # generative_reranker keeps CausalLM and is NOT here; PPO's value critic is seq_cls+num_labels=1).
    if model_config.task_type in ('seq_cls', 'reranker'):
        _apply_seq_cls_head(kwargs, model_config, hf_config, model_loader)

    # strategy: deepspeed/fsdp select the twinkle strategy (default: accelerate).
    from swift.dev.utils.naming import resolve_strategy

    strategy = 'accelerate'
    if distributed_config.deepspeed:
        strategy = 'deepspeed'
        config = _resolve_deepspeed_config(distributed_config)
        # Resolve the "auto" batch placeholders here: neither HF Trainer nor accelerate's
        # dataloader-carrying prepare runs on this path, and a raw "auto" crashes DeepSpeed.
        # World size comes from the config (ray) or the environment (local torchrun).
        world = distributed_config.world_size
        if not world:
            from twinkle.utils import Platform

            world = Platform.get_world_size() if distributed_config.mode != 'ray' else 1
        micro_bs = (train_config.per_device_train_batch_size if train_config is not None else 1) or 1
        ga = (train_config.gradient_accumulation_steps if train_config is not None else 1) or 1
        # gradient_clipping decides numerics: accelerate's prepare would hardcode 1.0 and twinkle
        # fills only the batch keys, so resolve it here or --max_grad_norm is inert on DeepSpeed
        # (the engine's step does the clipping there).
        from swift.dev.builder.optimizer import resolve_max_grad_norm
        clip = resolve_max_grad_norm(train_config) if train_config is not None else 1.0
        for key, value in (('train_micro_batch_size_per_gpu', micro_bs), ('gradient_accumulation_steps', ga),
                           ('train_batch_size', world * micro_bs * ga), ('gradient_clipping', clip)):
            if config.get(key) == 'auto':
                config[key] = value
        # ZeRO-3 bucket "auto" values come from hidden_size, nested in text_config on VL-style
        # checkpoints; resolve them here with the same formula HF applies.
        zero_opt = config.get('zero_optimization')
        if isinstance(zero_opt, dict):
            text_config = getattr(hf_config, 'text_config', None) or hf_config
            hidden_size = getattr(text_config, 'hidden_size', None) or getattr(
                getattr(text_config, 'text_config', None), 'hidden_size', None)
            if hidden_size:
                if zero_opt.get('reduce_bucket_size') == 'auto':
                    zero_opt['reduce_bucket_size'] = hidden_size * hidden_size
                if zero_opt.get('stage3_prefetch_bucket_size') == 'auto':
                    zero_opt['stage3_prefetch_bucket_size'] = int(0.9 * hidden_size * hidden_size)
                if zero_opt.get('stage3_param_persistence_threshold') == 'auto':
                    zero_opt['stage3_param_persistence_threshold'] = 10 * hidden_size
        kwargs['deepspeed_config'] = config
    elif distributed_config.fsdp:
        strategy = 'native_fsdp'
        # --fsdp_config (and the JSON a preset/path names) reaches the FSDP strategies only through
        # this ctor kwarg; without the forwarding the whole field is silently dead.
        from swift.dev.utils import resolve_fsdp_config

        kwargs['fsdp_config'] = resolve_fsdp_config(distributed_config.fsdp, distributed_config.fsdp_config)
        # A frozen multimodal tower never needs an all-gather: keep it out of sharding (the native
        # strategy resolves the list to parameters, the accelerate plugin takes module paths).
        if kwargs['fsdp_config'] is not None:
            frozen_towers = unsharded_multimodal_modules(model_loader, tuner_config)
            if frozen_towers:
                kwargs['fsdp_config']['ignored_modules'] = frozen_towers
    if strategy == 'accelerate':
        # DDP (no FSDP) still freezes the vision tower; pass its paths so the accelerate strategy can
        # settle the tower's compute dtype (a fp32 frozen tower otherwise mismatches a bf16 conv).
        frozen_towers = unsharded_multimodal_modules(model_loader, tuner_config)
        if frozen_towers:
            kwargs.setdefault('fsdp_config', {})['ignored_modules'] = frozen_towers
    kwargs['strategy'] = resolve_strategy(strategy)
    # The transformers strategies read the process-group timeout from this env var (not a ctor arg),
    # so --ddp_timeout reaches them through it; None leaves twinkle's own default.
    if distributed_config.ddp_timeout is not None:
        os.environ['TWINKLE_DIST_TIMEOUT_SECONDS'] = str(distributed_config.ddp_timeout)
    kwargs['mixed_precision'] = (
        mixed_precision if mixed_precision is not None else mixed_precision_for(model_config.torch_dtype))

    # DDP find_unused_parameters, mirroring HF Trainer: an adapter run needs it (unused-param grads);
    # a full run with gradient checkpointing turns it off.
    find_unused = distributed_config.ddp_find_unused_parameters
    if find_unused is None:
        is_peft = has_adapter(tuner_config)
        if is_peft:
            find_unused = True
        else:
            gc_on = train_config.gradient_checkpointing if train_config is not None else False
            find_unused = not gc_on
        # The seq_cls/reranker fallback and decision readouts discard the vocab logits (and skip the vision
        # tower on text batches), so DDP must detect unused parameters even with checkpointing to avoid a hang.
        # The embedding task swaps lm_head.forward for identity, which leaves the trainable lm_head weight
        # gradient-free in exactly the same way.
        if kwargs.get('task') in ('seq_cls', 'reranker') or model_config.task_type in ('decision', 'embedding'):
            find_unused = True
    kwargs['ddp_config'] = {'find_unused_parameters': bool(find_unused)}
    if distributed_config.ddp_broadcast_buffers is not None:
        kwargs['ddp_config']['broadcast_buffers'] = distributed_config.ddp_broadcast_buffers
    if distributed_config.ddp_bucket_cap_mb is not None:
        kwargs['ddp_config']['bucket_cap_mb'] = distributed_config.ddp_bucket_cap_mb
    if distributed_config.ddp_static_graph is not None:
        kwargs['ddp_config']['static_graph'] = distributed_config.ddp_static_graph

    # No mesh by default: twinkle's local mode assigns its pure-DP mesh (load-bearing for token-weighted
    # loss); the opt-in exception is Ulysses SP (local mode only; validate rejects ray).
    if device_mesh is not None and distributed_config.mode == 'local':
        kwargs['device_mesh'] = device_mesh
    # Ray placement (RL): the model lives in a remote DeviceGroup (separate from a vLLMSampler, so
    # CheckpointEngineManager can weight-sync); a caller mesh is honored, a missing one defaults.
    _apply_ray_placement(kwargs, distributed_config, remote_group or 'model', device_mesh, instance_id=instance_id)

    # MoE routing replay: a construction-time flag twinkle's TransformersModel.__init__ pops; only
    # the trainable policy is built with it True.
    if enable_router_replay:
        kwargs['enable_router_replay'] = True

    # NEFTune + acc_strategy are transformers-family ctor kwargs (megatron rejects both); the ST
    # branch threads acc_strategy itself and rejects neftune in its guard.
    if train_config is not None:
        if train_config.neftune_noise_alpha:
            kwargs['neftune_noise_alpha'] = train_config.neftune_noise_alpha
        kwargs['acc_strategy'] = train_config.acc_strategy

    # Three exclusive paths: sentence_transformers (its own pipeline) / unsloth (owns construction
    # + LoRA install) / plain TransformersModel with the family loader handed over.
    model_framework = _resolve_model_framework(model_config, model_loader)
    if model_framework == 'sentence_transformers':
        model = _build_sentence_transformer_model(kwargs, model_config, distributed_config, tuner_config,
                                                  quantize_config, train_config, model_loader)
    elif model_framework is not None:
        # A declared framework with no builder here must fail loudly, not fall through as plain HF.
        raise ValueError(f'No builder is wired for model_framework={model_framework!r}; add a branch here.')
    elif distributed_config.backend == 'unsloth':
        from swift.dev.model import UnslothModel

        _apply_unsloth_kwargs(kwargs, model_config, tuner_config, train_config, quantize_config)
        if model_loader is not None:
            kwargs['model_arch'] = _loader_model_arch(model_loader)
        model = UnslothModel(**kwargs)
    else:
        from swift.dev.builder.quantization import build_load_quantization_config

        quantization_config = build_load_quantization_config(
            quantize_config, model_loader=model_loader, torch_dtype=model_config.torch_dtype)
        if quantization_config is not None:
            kwargs['quantization_config'] = quantization_config
        # Full takeover: hand the resolved family loader to twinkle (config/processor/model through
        # it). seq_cls/reranker ride it too, with the head class overriding model_cls on the instance:
        # withholding the loader meant process_model never ran on the actor, so the generation-config
        # and tied-weight repairs the local path applies were skipped and saving crashed there.
        if model_loader is not None:
            if model_config.task_type in ('seq_cls', 'reranker'):
                # A remote-code reward class is already what the family's model_cls resolves to.
                if kwargs.get('model_cls') == 'AutoModelForSequenceClassification':
                    model_loader._load_model_cls = 'transformers:AutoModelForSequenceClassification'
            kwargs['model_loader'] = model_loader
        # The actor loads the checkpoint, so an explicit --trust_remote_code has to ride the ctor:
        # driver-side resolution never reaches it, and a remote-code checkpoint then hits
        # transformers' interactive confirmation and dies on EOF inside the worker.
        if model_config.trust_remote_code is not None:
            kwargs['trust_remote_code'] = model_config.trust_remote_code
            if model_loader is not None:
                # twinkle's actor ctor calls build_config(model_id) with no kwargs, so the resolved
                # flag has to ride on the loader instance to reach that load too.
                model_loader._caller_trust_remote_code = model_config.trust_remote_code
        # gradient_checkpointing is a ctor kwarg twinkle gates worker-side, so --gradient_checkpointing
        # false is honored under Ray too (unsloth/ST manage their own).
        if train_config is not None:
            kwargs['gradient_checkpointing'] = train_config.gradient_checkpointing
            if train_config.gradient_checkpointing_kwargs:
                kwargs['gradient_checkpointing_kwargs'] = train_config.gradient_checkpointing_kwargs
            if train_config.memory_efficient_init:
                kwargs['memory_efficient_init'] = True
        if model_loader is not None:
            kwargs['model_arch'] = _loader_model_arch(model_loader)
        if (train_config is not None and train_config.vit_gradient_checkpointing is not None
                and kwargs.get('model_arch', {}).get('vision_tower')):
            kwargs['vit_gradient_checkpointing'] = train_config.vit_gradient_checkpointing
            if train_config.vit_gradient_checkpointing_kwargs:
                kwargs['vit_gradient_checkpointing_kwargs'] = train_config.vit_gradient_checkpointing_kwargs
        # Post-load module surgery rides the constructor too (applied worker-side; a driver-side
        # reach into model.model only touches the Ray proxy stub and silently no-ops).
        if model_config.new_special_tokens:
            kwargs['new_special_tokens'] = resolve_new_special_tokens(model_config)
        if model_config.init_strategy is not None:
            kwargs['init_strategy'] = model_config.init_strategy
        if train_config is not None and train_config.use_liger_kernel:
            kwargs['use_liger_kernel'] = True
            kwargs['liger_kernel_config'] = train_config.liger_kernel_config
        if train_config is not None and train_config.fused_log_probs:
            kwargs['fused_log_probs'] = True
        model = TransformersModel(**kwargs)

        if model_config.enable_kernel:
            from twinkle.kernel import kernelize
            kernelize(model.model)

    # No post-hoc model.model.gradient_checkpointing_disable(): the ctor kwarg already honors it, and
    # under Ray the driver-side proxy has no .model attribute.
    return model


def _resolve_model_framework(model_config: ModelConfig, model_loader) -> Optional[str]:
    """The external framework that must construct this embedding model, or None for plain HF.

    A resolved family loader is authoritative (qwen2_gte/gemma_emb declare sentence_transformers;
    qwen3_emb deliberately does not); with no loader, an on-disk ST layout routes local checkpoints.
    """
    if model_config.task_type != 'embedding':
        return None
    if model_loader is not None:
        return getattr(model_loader, 'model_framework', None)
    return 'sentence_transformers' if _has_sentence_transformer_layout(model_config.model) else None


def _has_sentence_transformer_layout(model_dir) -> bool:
    """True when a LOCAL checkpoint directory carries the sentence-transformers pipeline files.

    A hub id (not yet downloaded) is not a directory, so False there -- the loader marker is the
    signal for registered families; this only catches an unregistered local ST checkpoint.
    """
    if not model_dir or not os.path.isdir(model_dir):
        return False
    return any(
        os.path.exists(os.path.join(model_dir, name))
        for name in ('modules.json', 'config_sentence_transformers.json', '1_Pooling'))


def _loader_model_arch(model_loader) -> dict:
    """The twinkle ``model_arch`` declaration (language_model / vision_tower / aligner / generator
    module paths) of a resolved family loader, in the dict shape TransformersModel consumes.

    Without it twinkle's multimodal 'all-linear' narrowing and tower freezes silently degrade;
    the generator rides along so a full run always freezes it.
    """
    arch = model_loader.model_arch
    model_arch = {
        part: list(getattr(arch, part, None) or [])
        for part in ('language_model', 'vision_tower', 'aligner', 'generator')
    }
    lm_head = getattr(arch, 'lm_head', None)
    if lm_head:
        model_arch['lm_head'] = lm_head
    return model_arch


def unsharded_multimodal_modules(model_loader, tuner_config) -> List[str]:
    """Module paths of the multimodal towers that stay whole on every rank under FSDP.

    A frozen tower needs no all-gather, so it is left out of sharding. Only the frozen parts are
    listed: with a trainable aligner the towers are whole but the aligner is still sharded.
    """
    if model_loader is None or tuner_config is None:
        return []
    arch = _loader_model_arch(model_loader)
    return (arch['vision_tower'] if tuner_config.freeze_vit else []) + \
        (arch['aligner'] if tuner_config.freeze_aligner else [])


def _build_sentence_transformer_model(
    kwargs: dict,
    model_config: ModelConfig,
    distributed_config: DistributedConfig,
    tuner_config: Optional[TunerConfig],
    quantize_config: Optional[QuantizeConfig],
    train_config: Optional[TrainConfig],
    model_loader=None,
) -> TrainableModel:
    """Construct a SentenceTransformerModel from the shared transformers-build kwargs.

    Only the plumbing ST shares with the base is forwarded (ST builds its own backbone via
    SentenceTransformer(model_id)); features the pipeline cannot honor are rejected HERE.
    """
    if distributed_config.deepspeed:
        raise NotImplementedError(
            'A sentence-transformers embedding model cannot train under DeepSpeed: SentenceTransformerModel '
            'builds its own module pipeline and wires no deepspeed_config into its strategy, so ZeRO would be '
            'silently ignored. Use --fsdp or plain DDP for this model.')
    if distributed_config.backend == 'unsloth':
        raise NotImplementedError(
            'backend="unsloth" cannot wrap a sentence-transformers embedding model: unsloth rebuilds a '
            'causal-LM module graph, while this checkpoint trains as an ST pooling pipeline. Use '
            'the default backend (LoRA or full fine-tuning).')
    if quantize_config is not None and quantize_config.quant_method is not None:
        raise NotImplementedError(
            f'Load-time quantization ({quantize_config.quant_method!r}) is not applied to a sentence-transformers '
            'embedding model: ST builds its backbone via SentenceTransformer(model_id), which takes no '
            'transformers quantization_config. Train this model unquantized.')
    if train_config is not None and train_config.use_liger_kernel:
        raise NotImplementedError(
            'use_liger_kernel is not composed with a sentence-transformers embedding model: Liger replaces '
            'causal-LM decoder ops / the fused-linear-CE loss path, while this checkpoint trains an ST pooling '
            'pipeline with an embedding loss. Disable use_liger_kernel for this model.')
    if train_config is not None and train_config.neftune_noise_alpha:
        raise NotImplementedError(
            'neftune_noise_alpha is not composed with a sentence-transformers embedding model: the ST '
            'constructor installs no embedding-noise hook on its module pipeline, so the request would '
            'be silently ignored. Train this model on the plain transformers path if you need NEFTune.')
    if model_config.new_special_tokens:
        raise NotImplementedError(
            'new_special_tokens is not composed with a sentence-transformers embedding model: ST builds its '
            'backbone via SentenceTransformer(model_id), which exposes no resize_token_embeddings seam, so a '
            'grown vocabulary could not be matched by resized embeddings. Add the tokens to the checkpoint '
            'upstream, or train this model on the plain transformers path.')
    from swift.dev.model import SentenceTransformerModel

    st_kwargs = {
        'model_id': kwargs['model_id'],
        'strategy': kwargs['strategy'],
        'mixed_precision': kwargs['mixed_precision'],
        'ddp_config': kwargs.get('ddp_config'),
    }
    # The loader is the authority on trust_remote_code for the ST backbone build (the base model
    # takes no model_loader); with no loader the flag stays unset and the True default stands,
    # since an unregistered local ST checkpoint may still ship remote code it needs. gte-Qwen2's loader
    # declares False: its bundled modeling_qwen.py is a 4.41-era copy reading config.rope_theta,
    # which transformers 5.x dropped, so the native Qwen2Model must build the backbone.
    if model_loader is not None:
        st_kwargs['sentence_transformer_kwargs'] = {
            'trust_remote_code': getattr(model_loader, 'trust_remote_code', True)
        }
        # Forward the loader's model_arch as the plain transformers build does, else the
        # frozen-tower patch reads an unset attribute and all-linear LoRA lands on every linear.
        st_kwargs['model_arch'] = _loader_model_arch(model_loader)
    # --fsdp selects the FSDP strategy on the ST path too (the deepspeed guard above points here),
    # so its config rides the same shared-kwarg forwarding.
    if kwargs.get('fsdp_config') is not None:
        st_kwargs['fsdp_config'] = kwargs['fsdp_config']
    # ST never sees the shared kwargs, so thread the gradient-checkpointing flag straight through.
    if train_config is not None:
        st_kwargs['gradient_checkpointing'] = train_config.gradient_checkpointing
        if train_config.gradient_checkpointing_kwargs:
            st_kwargs['gradient_checkpointing_kwargs'] = train_config.gradient_checkpointing_kwargs
        # Same acc_strategy plumbing as the plain transformers path (the optimizer group reads it).
        st_kwargs['acc_strategy'] = train_config.acc_strategy
    # init_strategy re-initializes uninitialized weights worker-side via the inherited
    # TransformersModel._apply_init_strategy (ST's pipeline is an nn.Module, so parameters() reaches it).
    if model_config.init_strategy is not None:
        st_kwargs['init_strategy'] = model_config.init_strategy
    # SP mesh (local) / DeviceGroup placement (ray) ride the shared kwargs; forward them so ST lands
    # on the right ranks (ST's own forward guard rejects an SP mesh).
    for key in ('device_mesh', 'remote_group'):
        if key in kwargs:
            st_kwargs[key] = kwargs[key]
    return SentenceTransformerModel(**st_kwargs)


def _resolve_deepspeed_config(distributed_config: DistributedConfig) -> Optional[dict]:
    """Resolve ``DistributedConfig.deepspeed`` (preset / JSON file / JSON string) into a dict.

    The preset mapping lives in swift.dev.utils (shared with config validation); only the ZeRO++
    zero_hpz_partition_size injection -- a strategy-construction concern -- stays here.
    """
    from swift.dev.utils import resolve_deepspeed_config

    config = resolve_deepspeed_config(distributed_config.deepspeed)
    if config is None:
        return None
    if distributed_config.zero_hpz_partition_size is not None:
        # ZeRO++ hpz shards within a node and only means something inside zero_optimization.
        if 'zero_optimization' not in config:
            raise ValueError('zero_hpz_partition_size (ZeRO++) needs a deepspeed config with a zero_optimization '
                             'section; the resolved config has none.')
        config['zero_optimization']['zero_hpz_partition_size'] = distributed_config.zero_hpz_partition_size
    return config


def resolve_mtp_auto(model_config: ModelConfig) -> None:
    """Settle ``mtp_num_layers='auto'`` from the checkpoint once its directory is local.

    Runs at the model build (never in config processing): the depth is read from the checkpoint, and a
    served id is only probeable on the backend, so an unresolvable model degrades loudly here instead
    of downloading or silently dropping MTP. The depth and the weight-sharing flag are resolved
    together -- a checkpoint may store one physical MTP set for several logical depths -- so both
    reach the bridge unless the user named them.
    """
    if model_config.mtp_num_layers != 'auto':
        return
    model_dir = model_config.model
    num_layers = None
    shared_weights = None
    if not model_dir or not os.path.isdir(model_dir):
        logger.warning(f"mtp_num_layers='auto' needs a resolved local checkpoint directory, but --model is "
                       f'{model_dir!r} (a served id, or an id the client never resolves). MTP is disabled; '
                       'pass --mtp_num_layers to set the depth explicitly.')
    else:
        from mcore_bridge.model import get_mcore_model_type, get_model_meta, resolve_mtp_config
        from transformers import AutoConfig
        try:
            # None means "keep the family declaration"; passing it through reaches transformers'
            # interactive confirmation and EOFs in a batch run.
            hf_config = AutoConfig.from_pretrained(
                model_dir,
                trust_remote_code=True if model_config.trust_remote_code is None else model_config.trust_remote_code)
            mcore_type = get_mcore_model_type(hf_config.model_type)
            model_meta = get_model_meta(mcore_type) if mcore_type else None
            if model_meta is None:
                logger.warning(f'mtp_num_layers=auto: no mcore model meta for {hf_config.model_type!r}, '
                               'so MTP depth cannot be detected and no MTP block is built.')
            else:
                # None asks the bridge to detect sharing from the checkpoint; the field's own default
                # (False) would suppress that detection and build one weight set per logical depth.
                requested_shared = (
                    model_config.mtp_shared_weights
                    if _field_was_requested(model_config, 'mtp_shared_weights') else None)
                num_layers, shared_weights = resolve_mtp_config(model_meta, hf_config, model_dir, 'auto',
                                                                requested_shared)
        except Exception as exc:  # noqa: BLE001 - checkpoint read is a boundary; degrade loudly, never silently
            logger.warning(f"mtp_num_layers='auto' could not read the checkpoint at {model_dir!r} ({exc}). "
                           'MTP is disabled; pass --mtp_num_layers to set the depth explicitly.')
    model_config.mtp_num_layers = num_layers
    if shared_weights is not None:
        model_config.mtp_shared_weights = shared_weights
    if num_layers is None:
        model_config.mtp_loss_scaling_factor = None


def _apply_mtp_kwargs(kwargs: dict, model_config: ModelConfig, strict: set) -> None:
    """Forward the Multi-Token Prediction knobs to the worker-side model.

    ``mtp_freeze`` is a twinkle switch consumed by ``MegatronModel.__init__``, NOT a bridge config
    field (forwarding it into the config is a TypeError). ``mtp_num_layers`` gates the rest; each
    knob is forwarded only when set so unset values keep mcore's own defaults.
    """
    # 'auto' survives config processing on purpose; the model directory is local by now.
    resolve_mtp_auto(model_config)
    if model_config.mtp_num_layers is None:
        return
    values = {
        'mtp_num_layers': model_config.mtp_num_layers,
        'mtp_loss_scaling_factor': model_config.mtp_loss_scaling_factor,
        'mtp_freeze': model_config.mtp_freeze,
        'mtp_decoder_input_detach': model_config.mtp_decoder_input_detach,
        'mtp_shared_weights': model_config.mtp_shared_weights,
        'mtp_allow_random_init': model_config.mtp_allow_random_init,
    }
    for name, value in values.items():
        if value is not None:
            kwargs[name] = value
        if _field_was_requested(model_config, name):
            strict.add(name)


def _apply_fp4_kwargs(kwargs: dict, model_config: ModelConfig, strict: set) -> None:
    """Forward the FP4 knobs into mcore-bridge's ModelConfig, under megatron's names for them.

    A rename (fp4_format->fp4, fp4_param_gather->fp4_param: twinkle derives the DDP flag itself).
    Gated on fp4_format (fp4_recipe has a non-None default on both sides).
    """
    if model_config.fp4_format is None:
        return
    kwargs['fp4'] = model_config.fp4_format
    kwargs['fp4_recipe'] = model_config.fp4_recipe
    if model_config.fp4_param_gather:
        kwargs['fp4_param'] = True
    for source, target in (
        ('fp4_format', 'fp4'),
        ('fp4_recipe', 'fp4_recipe'),
        ('fp4_param_gather', 'fp4_param'),
    ):
        if _field_was_requested(model_config, source):
            strict.add(target)


def _apply_fp8_kwargs(kwargs: dict, model_config: ModelConfig, strict: set) -> None:
    """Forward the FP8 knobs into mcore-bridge's ModelConfig, under megatron's names for them.

    A sibling of _apply_fp4_kwargs on purpose: FP8's amax knobs' dev defaults differ from
    megatron's (1024/'max' vs 1/'most_recent', following legacy), so they are forwarded EXPLICITLY.
    """
    if model_config.fp8_format is None:
        return
    kwargs['fp8'] = model_config.fp8_format
    kwargs['fp8_recipe'] = model_config.fp8_recipe
    kwargs['fp8_amax_history_len'] = model_config.fp8_amax_history_len
    kwargs['fp8_amax_compute_algo'] = model_config.fp8_amax_compute_algo
    if model_config.fp8_param_gather:
        kwargs['fp8_param'] = True
    for source, target in (
        ('fp8_format', 'fp8'),
        ('fp8_recipe', 'fp8_recipe'),
        ('fp8_amax_history_len', 'fp8_amax_history_len'),
        ('fp8_amax_compute_algo', 'fp8_amax_compute_algo'),
        ('fp8_param_gather', 'fp8_param'),
    ):
        if _field_was_requested(model_config, source):
            strict.add(target)


def build_parallel_mesh(distributed_config: Optional[DistributedConfig], *, none_if_single_rank: bool = False):
    """DistributedConfig -> DeviceMesh from the declared parallel sizes (tp/pp/cp/ep/etp/vpp/sp).

    Backend-agnostic (transformers degenerates to a pure DP mesh) and a pure function of the config
    (no torch.distributed/mpu reads). A ``parallel_spec`` names the whole layout; else the per-axis
    size fields are read through ``DistributedConfig.parallel_axes``.
    ``none_if_single_rank=True`` -> None for dw<=1 / no world.
    """
    world_size = None if distributed_config is None else distributed_config.world_size
    if none_if_single_rank:
        if distributed_config is None:
            return None
        if world_size is None and not distributed_config.parallel_spec:
            return None
    from twinkle import DeviceMesh

    spec = distributed_config.parallel_spec
    if spec:
        mesh = DeviceMesh.from_spec(spec, world_size=world_size)
        if none_if_single_rank and getattr(mesh, 'data_world_size', 1) <= 1:
            return None
        return mesh

    axes = distributed_config.parallel_axes
    tp, pp, cp = (int(axes.get(axis, 1)) for axis in ('tp_size', 'pp_size', 'cp_size'))
    ep = int(axes.get('ep_size', 1))

    if world_size is None:
        raise ValueError("The Megatron backend needs DistributedConfig.mode='ray' (the DeviceMesh world size is "
                         'the trainer\'s card count, which only a ray DeviceGroup declares).')
    model_parallel = tp * pp * cp
    if world_size % model_parallel != 0:
        raise ValueError(
            f'the trainer card count {world_size} is not divisible by tp*pp*cp={model_parallel} (tp={tp}, pp={pp}, '
            f'cp={cp}).')
    dp_size = world_size // model_parallel

    mesh_kwargs = {'world_size': world_size, 'dp_size': dp_size}
    if tp > 1:
        mesh_kwargs['tp_size'] = tp
    if pp > 1:
        mesh_kwargs['pp_size'] = pp
    if cp > 1:
        mesh_kwargs['cp_size'] = cp
    if ep > 1:
        mesh_kwargs['ep_size'] = ep
    # EP/ETP shard experts inside the existing TP/DP grid; VPP subdivides PP stages.
    for axis in ('etp_size', 'vpp_size'):
        if axis in axes:
            mesh_kwargs[axis] = axes[axis]
    # Megatron TP sequence-parallelism rides on the DeviceMesh (twinkle reads it via
    # strategy.sequence_parallel -> device_mesh.sequence_parallel); only meaningful with tp > 1.
    if axes.get('sequence_parallel'):
        mesh_kwargs['sequence_parallel'] = True
    mesh = DeviceMesh.from_sizes(**mesh_kwargs)
    if none_if_single_rank and getattr(mesh, 'data_world_size', 1) <= 1:
        return None
    return mesh


def resolve_rl_dp_size(distributed_config: DistributedConfig,
                       sequence_parallel_size: int = 1,
                       model_config: 'ModelConfig | None' = None) -> int:
    """The data-parallel width an RL recipe sizes its batches by, per deployment mode.

    remote: the server's slice_dp shards the batch by its OWN data-parallel width, so the client sizes
    its global batch by the served DP (queried from the model app), not a dp=1 client view. megatron:
    DP is the ranks LEFT OVER after tp*pp*cp -- build_dp_mesh would count every rank as data parallel.
    transformers: the dp x ulysses mesh (SP peers share one data rank).
    """
    if distributed_config.mode == 'remote':
        from swift.dev.builder.remote import remote_data_world_size
        return remote_data_world_size(model_config, distributed_config)
    if distributed_config.is_megatron:
        return build_parallel_mesh(distributed_config).data_world_size
    mesh = build_dp_mesh(distributed_config, sequence_parallel_size)
    if mesh is None:
        # Local, sp=1, no spec: no explicit mesh exists, but dp still spans every rank.
        from twinkle import Platform
        return Platform.get_world_size()
    return mesh.data_world_size


_NON_MODEL_MEGATRON_FIELDS = {
    'data_parallel_random_init',
    'manual_gc',
    'manual_gc_eval',
    'manual_gc_steps',
    'megatron_extra_kwargs',
}
_MEGATRON_FIELD_ALIASES = {'te_rng_tracker': 'use_te_rng_tracker'}


def _field_was_requested(config, field_name: str) -> bool:
    """Whether a non-default Config value was requested explicitly or programmatically."""
    explicit = getattr(config, '_explicit_fields', None)
    if explicit is not None:
        return field_name in explicit
    config_field = next(field for field in dataclasses.fields(config) if field.name == field_name)
    if config_field.default is not dataclasses.MISSING:
        default = config_field.default
    elif config_field.default_factory is not dataclasses.MISSING:
        default = config_field.default_factory()
    else:
        return True
    return getattr(config, field_name) != default


def _drop_unsupported_bridge_kwargs(kwargs: dict, bridge_backend: str) -> dict:
    """Drop Megatron options the installed bridge's ``ModelConfig`` does not accept.

    A bare default may be dropped; an option the user asked for explicitly raises, so it cannot
    silently do nothing.
    """
    if bridge_backend != 'mcore-bridge':
        return kwargs
    import inspect
    try:
        from mcore_bridge import ModelConfig
    except Exception:
        return kwargs
    parameters = inspect.signature(ModelConfig.__init__).parameters
    if any(parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()):
        return kwargs
    dropped = [name for name in kwargs if name != '_strict_model_kwargs' and name not in parameters]
    if not dropped:
        return kwargs
    requested = sorted(set(kwargs.get('_strict_model_kwargs', ())).intersection(dropped))
    if requested:
        raise ValueError(f'{requested} are not accepted by the installed bridge ModelConfig: the installed '
                         'mcore-bridge/megatron-core is too old. Upgrade them, or drop these options.')
    for name in dropped:
        kwargs.pop(name)
    logger.info(f'Dropped Megatron options the installed bridge does not expose: {sorted(dropped)}')
    return kwargs


def _megatron_model_kwargs(megatron_config: Optional[MegatronConfig], moe_config: Optional[MoEConfig]) -> dict:
    """Translate backend-only Configs into model kwargs and retain explicit-field provenance.

    Bridge providers vary by version: defaults an older provider lacks may fall back to its own,
    but an explicitly requested option must never disappear (_strict_model_kwargs carries that).
    """
    kwargs = {}
    strict = set()
    if megatron_config is not None:
        for config_field in dataclasses.fields(megatron_config):
            name = config_field.name
            if name in _NON_MODEL_MEGATRON_FIELDS:
                continue
            value = getattr(megatron_config, name)
            if value is not None:
                target = _MEGATRON_FIELD_ALIASES.get(name, name)
                kwargs[target] = value
                if _field_was_requested(megatron_config, name):
                    strict.add(target)

        extra = megatron_config.megatron_extra_kwargs or {}
        if not isinstance(extra, dict):
            raise TypeError('MegatronConfig.megatron_extra_kwargs must be a dict after process_configs().')
        for name, value in extra.items():
            if name in kwargs and kwargs[name] != value:
                raise ValueError(f'megatron_extra_kwargs[{name!r}]={value!r} conflicts with {name}={kwargs[name]!r}.')
            kwargs[name] = value
            strict.add(name)

    if moe_config is not None:
        for config_field in dataclasses.fields(moe_config):
            value = getattr(moe_config, config_field.name)
            if value is not None:
                kwargs[config_field.name] = value
                if _field_was_requested(moe_config, config_field.name):
                    strict.add(config_field.name)
    if strict:
        kwargs['_strict_model_kwargs'] = tuple(sorted(strict))
    return kwargs


def _distributed_model_kwargs(distributed_config: DistributedConfig) -> dict:
    """ModelParallelConfig/TransformerConfig fields DistributedConfig owns, plus the CP layout.

    The spelling translation stays next to the DeviceMesh translation so a parsed field reaches
    the worker. Fields set on purpose ride ``_strict_distributed_kwargs`` so an installed bridge
    lacking one cannot drop it silently.
    """
    kwargs = {
        name: getattr(distributed_config, name)
        for name in (
            'recompute_granularity',
            'recompute_method',
            'recompute_num_layers',
            'recompute_modules',
            'cp_comm_type',
            'pipeline_model_parallel_layout',
            'decoder_first_pipeline_num_layers',
            'decoder_last_pipeline_num_layers',
            'account_for_embedding_in_pipeline_split',
            'account_for_loss_in_pipeline_split',
            'overlap_p2p_comm',
            'batch_p2p_comm',
            'tp_comm_overlap',
        )
    }
    kwargs = {name: value for name, value in kwargs.items() if value is not None}
    # The CP layout reaches the model as the one the processor cuts the batch in; the bridge mirrors
    # it to the core's layouts and rejects it when the installed core cannot run it.
    if _field_was_requested(distributed_config, 'cp_partition_mode'):
        kwargs['cp_partition_mode'] = distributed_config.cp_partition_mode
    aliases = {
        'decoder_first_pipeline_num_layers': 'num_layers_in_first_pipeline_stage',
        'decoder_last_pipeline_num_layers': 'num_layers_in_last_pipeline_stage',
    }
    strict = {aliases.get(name, name) for name in kwargs if _field_was_requested(distributed_config, name)}
    if strict:
        kwargs['_strict_distributed_kwargs'] = tuple(sorted(strict))
    return {aliases.get(name, name): value for name, value in kwargs.items()}


def _build_megatron_model(
    model_config: ModelConfig,
    distributed_config: DistributedConfig,
    train_config: Optional[TrainConfig] = None,
    *,
    megatron_config: Optional[MegatronConfig] = None,
    moe_config: Optional[MoEConfig] = None,
    remote_group: Optional[str] = None,
    instance_id: Optional[str] = None,
    enable_router_replay: bool = False,
) -> TrainableModel:
    """Build a MegatronModel via the selected bridge backend.

    twinkle must already be initialized in Ray mode so the 'model' DeviceGroup exists. The world
    size is the trainer's card count (== the DeviceGroup size); the driver is not part of the process group.
    """
    from twinkle.model.megatron import MegatronModel

    if not model_config.model:
        raise ValueError('ModelConfig.model (path/id) is required')

    device_mesh = build_parallel_mesh(distributed_config)
    model_loader = _resolve_model_loader(model_config)
    hf_config = _build_hf_config(model_config, model_loader)
    # Untie the head from the token embedding: mcore-bridge keys its seq_cls (score.weight)
    # branch off untied weights; left tied, the vocab-sized embedding lands in the head.
    if model_config.task_type in ('seq_cls', 'reranker'):
        hf_config.tie_word_embeddings = False

    mixed_precision = mixed_precision_for(model_config.torch_dtype)

    # High-frequency knobs flow straight into MegatronModel.__init__; forwarded only when set so the
    # bit-exact SFT baseline is unchanged unless opted in (use_distributed_optimizer has a real default).
    extra_kwargs: dict = {
        'use_distributed_optimizer':
        distributed_config.use_distributed_optimizer,
        'align_grad_reduce':
        distributed_config.align_grad_reduce,
        'nccl_comm_warmup':
        distributed_config.nccl_comm_warmup,
        **_drop_unsupported_bridge_kwargs(
            _megatron_model_kwargs(megatron_config, moe_config), distributed_config.bridge_backend),
    }
    strict_model_kwargs = set(extra_kwargs.pop('_strict_model_kwargs', ()))
    extra_kwargs.update(_distributed_model_kwargs(distributed_config))
    strict_model_kwargs.update(extra_kwargs.pop('_strict_distributed_kwargs', ()))

    if train_config is not None:
        if train_config.calculate_per_token_loss is not None:
            extra_kwargs['calculate_per_token_loss'] = train_config.calculate_per_token_loss
            strict_model_kwargs.add('calculate_per_token_loss')
        if train_config.microbatch_group_size_per_vp_stage is not None:
            extra_kwargs['microbatch_group_size_per_vp_stage'] = train_config.microbatch_group_size_per_vp_stage
            strict_model_kwargs.add('microbatch_group_size_per_vp_stage')
        # Per-tower vision checkpointing (the megatron counterpart of the transformers kwarg);
        # consumed worker-side against the live vision tower, so no strict check and no model_arch.
        if train_config.vit_gradient_checkpointing is not None:
            extra_kwargs['vit_gradient_checkpointing'] = train_config.vit_gradient_checkpointing
            if train_config.vit_gradient_checkpointing_kwargs:
                extra_kwargs['vit_gradient_checkpointing_kwargs'] = train_config.vit_gradient_checkpointing_kwargs
        if train_config.fused_log_probs:
            extra_kwargs['fused_log_probs'] = True

    if extra_kwargs.get('recompute_granularity') == 'selective':
        extra_kwargs['recompute_num_layers'] = None
        extra_kwargs['recompute_method'] = None

    ddp_config = {
        'grad_reduce_in_fp32': bool(train_config and train_config.accumulate_allreduce_grads_in_fp32),
        'overlap_grad_reduce': distributed_config.overlap_grad_reduce,
        'overlap_param_gather': distributed_config.overlap_param_gather,
        'align_param_gather': distributed_config.align_param_gather,
        'data_parallel_sharding_strategy': distributed_config.data_parallel_sharding_strategy,
    }
    if distributed_config.use_megatron_fsdp:
        ddp_config['use_megatron_fsdp'] = True
    extra_kwargs['ddp_config'] = ddp_config

    # The attention kernel is ALWAYS forwarded: the meaningful default is legacy's 'flash', not
    # mcore's auto (which picks a different kernel for a Qwen2.5 bf16 causal THD forward).
    from swift.dev.utils.naming import resolve_megatron_attn_backend

    extra_kwargs['attention_backend'] = resolve_megatron_attn_backend(
        model_config.attn_impl, mixed_precision=mixed_precision)
    if _field_was_requested(model_config, 'attn_impl'):
        strict_model_kwargs.add('attention_backend')
    # A flash_N value also pins the FA VERSION by mutating transformer_engine module globals -- a
    # per-process side effect that must run worker-side, so forward the raw string for MegatronStrategy.
    extra_kwargs['attn_impl'] = model_config.attn_impl

    # task_type/num_labels flow into mcore-bridge's ModelConfig, which builds the head; the bridge
    # has no plain 'reranker' task, so map it to seq_cls with num_labels=1 (legacy's same head).
    task_type = model_config.task_type
    if task_type == 'reranker':
        extra_kwargs['task_type'] = 'seq_cls'
        extra_kwargs['num_labels'] = model_config.num_labels or 1
    elif task_type in ('seq_cls', 'embedding', 'generative_reranker'):
        extra_kwargs['task_type'] = task_type
        if task_type == 'seq_cls':
            if model_config.num_labels is None:
                raise ValueError('ModelConfig.num_labels is required for task_type="seq_cls".')
            extra_kwargs['num_labels'] = model_config.num_labels
    elif task_type == 'decision':
        # Ship the head's (module, class) NAME -- a built nn.Module cannot cross the Ray boundary;
        # the worker replays the build and attaches the head to the last-PP chunk. Unsupported
        # families raise here, at build time, before Ray starts.
        from swift.dev.model.loader.decision import ScoringLoader

        if not isinstance(model_loader, ScoringLoader):
            raise ValueError(f'--backend megatron with task_type="decision" needs a decision family loader; '
                             f'model_type={model_config.model_type!r} resolved {model_loader!r}.')
        # VPP is fine: is_last_pp is judged per chunk and carries_task_head checks this chunk's
        # attribute, so non-last virtual chunks fall through to the hidden-states pass-through.
        extra_kwargs['task_head_loader'] = model_loader.task_head_loader()

    for name in ('vit_attn_impl', 'language_model_only'):
        value = getattr(model_config, name)
        if value:
            extra_kwargs[name] = value
        if _field_was_requested(model_config, name):
            strict_model_kwargs.add(name)

    # The loader's declared bridge key is authoritative: a variant whose hf model_type maps to the base family
    # (qwen3_emb -> 'qwen3') otherwise lands on the wrong bridge and KeyErrors on the checkpoint's prefixes.
    if model_loader is not None and getattr(model_loader, 'mcore_model_type', None):
        extra_kwargs['mcore_model_type'] = model_loader.mcore_model_type

    _apply_mtp_kwargs(extra_kwargs, model_config, strict_model_kwargs)
    _apply_fp4_kwargs(extra_kwargs, model_config, strict_model_kwargs)
    _apply_fp8_kwargs(extra_kwargs, model_config, strict_model_kwargs)
    # new_special_tokens: resolved driver-side (serializable strings only), consumed worker-side by
    # MegatronModel (extend tokenizer, raise vocab_size, re-init the new embedding rows).
    if model_config.new_special_tokens:
        extra_kwargs['new_special_tokens'] = resolve_new_special_tokens(model_config)
    # MoE routing replay: MegatronModel.__init__ pops enable_router_replay and translates it to the
    # mcore moe_enable_routing_replay field -- the counterpart of the transformers flag.
    if enable_router_replay:
        extra_kwargs['enable_router_replay'] = True
    if strict_model_kwargs:
        extra_kwargs['_strict_model_kwargs'] = tuple(sorted(strict_model_kwargs))

    # Ray mode places the model in a remote DeviceGroup; local (torchrun) builds in-process per rank.
    model_kwargs = dict(
        model_id=model_config.model,
        config=hf_config,
        revision=model_config.model_revision,
        device_mesh=device_mesh,
        mixed_precision=mixed_precision,
        # A NAME, not a built instance: only a string survives the Ray worker boundary
        # (@remote_class forwards constructor kwargs, not live objects).
        bridge_backend=distributed_config.bridge_backend,
        **extra_kwargs,
    )
    if distributed_config.mode != 'local':
        model_kwargs['remote_group'] = remote_group or 'model'
        # Same-group actor disambiguator, mirroring the transformers path's _apply_ray_placement.
        if instance_id is not None:
            model_kwargs['instance_id'] = instance_id
    return MegatronModel(**model_kwargs)
