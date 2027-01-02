# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import json
import os
import shutil
from typing import TYPE_CHECKING, Any, Dict, Optional

from swift.dev.utils.logger import get_logger
from .base import BaseWeightTransform, StreamingWeightTransform

if TYPE_CHECKING:
    from swift.dev.config import CheckpointConfig, ModelConfig, TemplateConfig, TunerConfig

logger = get_logger()


def _restore_trained_head(head, head_weights_path: str) -> None:
    """Write a trained attached head's rows into the model's own classification head."""
    from safetensors.torch import load_file

    state = load_file(head_weights_path)
    _restore_trained_head_from_state(head, state, head_weights_path)


def _restore_trained_head_from_state(head, state: Dict[str, Any], source: str) -> None:
    """Write a trained head's rows (sidecar ``task_head.<sub>.<leaf>`` or unified adapter head keys
    ``{<leaf>}``, relative to the head) into the model's own classification head, matching parameters by
    name."""
    for name, parameter in head.named_parameters():
        # The attached head is a SeqClsHead (``classifier.weight`` under ``task_head.``); the
        # model's head names its parameters ``weight`` / ``bias`` directly. Suffix matching cannot
        # tell two head submodules apart, so an ambiguous name is refused rather than guessed.
        candidates = [value for key, value in state.items() if key == name or key.endswith(f'.{name}')]
        if len(candidates) != 1:
            raise ValueError(f'{source} has {len(candidates)} tensors named .{name} for the model '
                             'head; the adapter was trained against a different task head. Merge with the task it '
                             'was trained for.')
        trained = candidates[0]
        rows = parameter.shape[0]
        if trained.shape[0] < rows:
            raise ValueError(f'the trained head\'s {name} has {trained.shape[0]} rows, fewer than the model head\'s '
                             f'{rows}: --num_labels does not match the adapter.')
        parameter.data.copy_(trained[:rows].to(parameter.dtype))


def _adapter_head_state(adapter: str) -> Dict[str, Any]:
    """The trained head weights carried as modules_to_save keys inside the adapter (unified format;
    keys relative to the head, e.g. ``weight``), or {} when the adapter has none (legacy sidecar /
    head-less)."""
    from twinkle.model.base import read_head_adapter_state
    from twinkle.model.tasks import NATIVE_HEAD_MODULE_NAMES

    return read_head_adapter_state(adapter, NATIVE_HEAD_MODULE_NAMES)


class Merger(BaseWeightTransform):
    """Fold ``tuner_config.adapters`` into the base weights of ``model_config``.

    The base is loaded in full precision (a quantized base cannot absorb adapter deltas
    correctly); adapters are merged in turn, which is additive.
    """

    def __init__(
        self,
        model_config: ModelConfig,
        tuner_config: TunerConfig,
        *,
        template_config: Optional[TemplateConfig] = None,
        checkpoint_config: Optional[CheckpointConfig] = None,
        output_dir: Optional[str] = None,
        device_map: Optional[Any] = None,
        replace_if_exists: bool = False,
        parallel_size: int = 1,
    ):
        super().__init__(model_config, output_dir=output_dir, checkpoint_config=checkpoint_config)
        self.tuner_config = tuner_config
        self.template_config = template_config
        #: Placement for this merge load; infer/deploy pass ``'cpu'`` to fold without touching the GPU.
        self.device_map = device_map
        self.replace_if_exists = replace_if_exists
        #: Streaming data-parallel workers; 1 merges in-process (see ``StreamingWeightTransform``).
        self.parallel_size = parallel_size

    def validate(self) -> None:
        if not self.tuner_config.adapters:
            raise ValueError('run_merge_lora needs TunerConfig.adapters: there is nothing to merge without '
                             'at least one adapter checkpoint.')
        if not self.model_config.model:
            raise ValueError('ModelConfig.model is required: the adapters are merged INTO this base model.')

    def default_output_dir(self) -> str:
        """Merge next to the first adapter, so no extra argument is needed."""
        return f'{self.tuner_config.adapters[0]}-merged'

    def skip(self, output_dir: str) -> bool:
        """An existing directory is left untouched unless ``replace_if_exists`` (merging is idempotent)."""
        if os.path.exists(output_dir) and not self.replace_if_exists:
            logger.info(f'The weight directory for the merged LoRA already exists in {output_dir}, '
                        'skipping the saving process.')
            return True
        return False

    def run(self, output_dir: str) -> str:
        """Merge through the streaming path when eligible, otherwise the materialized path.

        Streaming keeps peak memory at a single module; the materialized path loads the whole
        base and ``merge_and_unload``s it. The result is the same either way.
        """
        streaming = StreamingLoraMerge(
            self.model_config,
            self.tuner_config.adapters,
            checkpoint_config=self.checkpoint_config,
            parallel_size=self.parallel_size)
        if streaming.is_supported():
            logger.info('Merge LoRA (streaming, per-module)...')
            streaming.run(output_dir)
        else:
            self._run_materialized(output_dir)
        logger.info(f'Successfully merged LoRA and saved in `{output_dir}`.')
        self._write_family_record(output_dir)
        return output_dir

    def _write_family_record(self, output_dir: str) -> None:
        """Record the family the merged weights came from, so the directory describes itself.

        Without it a later deploy/infer of the merged directory cannot resolve a loader or
        template; an existing record (args.json beside the weights) is left alone.
        """
        from dataclasses import replace

        from swift.dev.config import TemplateConfig
        from swift.dev.model.loader import resolve_loader_cls
        from swift.dev.recipe.utils import write_ckpt_args_json

        # An args.json that is already there is the record (write_ckpt_args_json would replace it whole).
        if os.path.exists(os.path.join(output_dir, 'args.json')) or resolve_loader_cls(None, output_dir) is not None:
            return
        model_config = self.model_config
        if model_config.model_type is None:
            loader_cls = resolve_loader_cls(None, model_config.model)
            model_config = replace(model_config, model_type=getattr(loader_cls, 'model_type', None))
        # tuner_config stays None: merged weights are a full-parameter checkpoint, not an adapter.
        write_ckpt_args_json(output_dir, None, model_config, self.template_config or TemplateConfig())

    def _run_materialized(self, output_dir: str) -> str:
        from peft import PeftConfig, PeftModel

        from swift.dev.model import save_checkpoint

        model, processor = self._load_base_model()
        # Built (and attached) before merging because some multimodal templates patch the model on
        # attach; the template is not used afterwards, only that side effect on the model.
        self._build_template(processor, model)

        logger.info('Merge LoRA...')
        # The exported fused-expert LoRA follows the HF experts' [E, out, in] (F.linear) layout. peft < 0.20
        # read a 3D parameter as [E, in, out] unless its owner was flagged `is_transposed`; 0.20 (#3165)
        # aligned the flag with transformers (flagged == [E, in, out]) and reads [E, out, in] by default, so
        # the owner is flagged only for the older semantics. Either way a wrong reading fails peft's
        # lora_A/B size check loudly instead of folding a transposed delta.
        import peft
        from packaging.version import Version

        flag_expert_owner_transposed = Version(peft.__version__) < Version('0.20.0')
        # dev ships only peft adapters, so merge with peft directly: each adapter is wrapped,
        # merged into the base weights, and merge_and_unload returns the plain transformers model.
        for adapter in self.tuner_config.adapters:
            merge_config = PeftConfig.from_pretrained(adapter)
            # Merge folds the deterministic B@A delta into the base; dropout is an input-side training
            # regulariser that merge_and_unload already ignores. peft's parameter-target wrapper (fused
            # MoE experts) refuses dropout!=0 at construction, so reconstruct with dropout disabled.
            merge_config.lora_dropout = 0.0
            if flag_expert_owner_transposed:
                for target in getattr(merge_config, 'target_parameters', None) or []:
                    parent, _, param_name = target.rpartition('.')
                    module = model.get_submodule(parent) if parent else model
                    param = getattr(module, param_name, None)
                    if param is not None and param.ndim == 3:
                        module.is_transposed = True
            peft_model = PeftModel.from_pretrained(model, adapter, config=merge_config)
            self._check_adapter_mounted(peft_model, adapter)
            self._check_tie_word_embeddings(peft_model)
            model = peft_model.merge_and_unload()

        # A trained seq_cls/reranker/decision adapter carries its head either as a legacy
        # task_head.safetensors sidecar or (unified format) as modules_to_save keys inside the adapter.
        # The trained rows go into the model's own head, or ride beside the merged backbone when the
        # model has none (the generation-class fallback).
        head_weights = [os.path.join(adapter, 'task_head.safetensors') for adapter in self.tuner_config.adapters]
        head_weights = [path for path in head_weights if os.path.isfile(path)]
        adapter_head_states = [(adapter, _adapter_head_state(adapter)) for adapter in self.tuner_config.adapters]
        adapter_head_states = [(adapter, state) for adapter, state in adapter_head_states if state]
        if len(head_weights) + len(adapter_head_states) > 1:
            raise ValueError('Multiple adapters carry a trained readout head; the merged model has one '
                             'readout head, so merge one adapter at a time.')
        # A decision adapter's head never enters the backbone: it rides its own sidecar, written below
        # by export_merged_scoring_head. Branch on the task, not on get_scoring_head presence: that
        # helper matches the generic task_head name seq_cls/reranker also use.
        is_decision = self.model_config.task_type == 'decision'
        head_written_into_model = False
        head_source = head_weights[0] if head_weights else (adapter_head_states[0][0] if adapter_head_states else None)
        head_state = None
        if head_source and not is_decision:
            from safetensors.torch import load_file
            from twinkle.model.tasks import NATIVE_HEAD_MODULE_NAMES

            head_state = load_file(head_weights[0]) if head_weights else adapter_head_states[0][1]
            heads = {name: module for name, module in model.named_modules() if name in NATIVE_HEAD_MODULE_NAMES}
            if len(heads) == 1:
                _restore_trained_head_from_state(next(iter(heads.values())), head_state, head_source)
                head_written_into_model = True
                logger.info(f'Restored the trained classification head from {head_source}')
            elif not heads and getattr(model, 'task_head', None) is not None:
                # The twinkle readout head is not a native HF module; its trained rows are re-emitted
                # as task_head.safetensors below so the merged dir reloads through the attached-head
                # channel.
                logger.info(f'The classification head of {head_source} is re-emitted beside the merged weights.')
            else:
                raise ValueError(
                    f'The adapter carries a trained readout head but the merged model has no single '
                    f'classification head to write it into (found {sorted(heads)}). Merge with the task the '
                    'adapter was trained for (--task_type seq_cls/reranker and --num_labels, or --task_type '
                    'decision for a scoring head).')
        elif head_source and is_decision:
            logger.info(f'The decision head of {head_source} is exported beside the merged weights.')

        logger.info('Saving merged weights...')
        # The merged dir must ship a pure base; strip EVERY head mount prefix (state_dict emits a
        # key under each mount, so filtering only 'scoring_head.' would leak 'task_head.*').
        from twinkle.model.tasks import head_state_prefixes

        prefixes = head_state_prefixes(model)
        state_dict = None
        if prefixes:
            state_dict = {
                key: value
                for key, value in model.state_dict().items()
                if not any(key == prefix or key.startswith(f'{prefix}.') for prefix in prefixes)
            }

        save_checkpoint(
            model,
            processor,
            output_dir,
            safe_serialization=(self.checkpoint_config.safe_serialization if self.checkpoint_config else True),
            max_shard_size=(self.checkpoint_config.max_shard_size if self.checkpoint_config else '5GB'),
            # Copy the adapter dir's own extra files (args.json, chat template, ...) alongside the
            # weights, so the merged output is self-contained.
            model_dirs=list(self.tuner_config.adapters),
            additional_saved_files=model.model_meta.additional_saved_files,
            state_dict=state_dict)
        # The head sidecar: without it the merged model cannot score (the LoRA deltas folded
        # into the backbone; the head's trained state rides beside the adapter, not inside it).
        if is_decision:
            from swift.dev.model.decision_head import export_merged_scoring_head

            export_merged_scoring_head(model,
                                       getattr(model, 'model_dir', None) or self.model_config.model,
                                       self.tuner_config.adapters, output_dir)
        elif head_source and not head_written_into_model:
            # seq_cls/reranker on a headless fallback model: re-emit the trained head as a
            # task_head.safetensors sidecar (canonical ``task_head.classifier.<leaf>`` keys). The merged
            # dir then reloads through load_model_processor, which rebuilds the head and restores these
            # rows. Legacy sidecar copies verbatim; unified adapter keys are mapped to the slot keys.
            from safetensors.torch import save_file
            if head_weights:
                shutil.copyfile(head_weights[0], os.path.join(output_dir, 'task_head.safetensors'))
            else:
                sidecar = {f'task_head.classifier.{key.split(".")[-1]}': value for key, value in head_state.items()}
                save_file(sidecar, os.path.join(output_dir, 'task_head.safetensors'))
            logger.info(f'Re-emitted the trained classification head sidecar from {head_source}')
        return output_dir

    def _load_base_model(self):
        """Load the base model in full precision for the merge.

        A quantized base cannot absorb adapter deltas correctly; ``device_map`` rides in as a
        load override because ``ModelConfig`` no longer carries it.
        """
        from swift.dev.builder import apply_new_special_tokens, load_model_processor, resolve_new_special_tokens
        from swift.dev.builder.adapter import attached_head_checkpoint

        logger.info(f'merge_device_map: {self.device_map}')
        overrides = {} if self.device_map is None else {'device_map': self.device_map}
        # Default 'auto' placement: a raw load would materialize the whole base in host RAM; an
        # explicit map (infer/deploy pin 'cpu') or model_kwargs entry wins.
        if 'device_map' not in overrides and 'device_map' not in (self.model_config.model_kwargs or {}):
            overrides['device_map'] = 'auto'
        # A trained seq_cls/reranker adapter whose head rides task_head.safetensors needs the readout
        # head rebuilt on load when the family has no native class (the plain load refuses it); an
        # adapter with its head in modules_to_save keeps the plain load.
        if self.model_config.task_type in ('seq_cls', 'reranker') and any(
                attached_head_checkpoint(adapter) for adapter in self.tuner_config.adapters):
            overrides['build_seq_cls_head'] = True
        model, processor = load_model_processor(self.model_config, load_model=True, **overrides)
        # The base must carry the adapter's vocabulary before peft injects against it: a resized
        # embedding only lines up after the same resize here.
        apply_new_special_tokens(model, processor, model.config, resolve_new_special_tokens(self.model_config))
        return model, processor

    def _build_template(self, processor, model):
        """Build the template and attach the model when the template needs it.

        Matters here only for the attach-time patching some multimodal templates do.
        """
        from swift.dev.builder import build_template
        from swift.dev.config import TemplateConfig

        template = build_template(self.template_config or TemplateConfig(), processor)
        if getattr(template, 'use_model', False):
            template.model = model
        return template

    @staticmethod
    def _check_adapter_mounted(peft_model, adapter_dir: str, adapter_name: str = 'default') -> None:
        """Refuse a merge that would silently drop adapter weights.

        peft only warns about keys it cannot place. A Megatron per-expert MoE adapter names
        experts.<i>.<proj>, which a fused-HF base has no module for, so every expert delta would be
        skipped while the merge still reported success.
        """
        from peft.tuners.tuners_utils import BaseTunerLayer
        from safetensors import safe_open

        # peft writes a Linear / parameter-target delta as '<module>.lora_A.weight' but an Embedding
        # delta as '<module>.lora_embedding_A' -- a bare Parameter, no '.weight' -- and keeps it in its
        # own container pair. Read both forms, and check each against the containers that form uses.
        key_forms = {
            '.lora_A.weight': ('lora_A', 'lora_B'),
            '.lora_embedding_A': ('lora_embedding_A', 'lora_embedding_B'),
        }
        path = os.path.join(adapter_dir, 'adapter_model.safetensors')
        if not os.path.isfile(path):
            return
        wanted = {}
        with safe_open(path, 'pt') as handle:
            for key in handle.keys():
                for suffix, containers in key_forms.items():
                    if key.endswith(suffix):
                        wanted[key[:-len(suffix)]] = containers
        if not wanted:
            return
        mounted = {name: module for name, module in peft_model.named_modules() if isinstance(module, BaseTunerLayer)}
        # A parameter-target adapter may name the targeted parameter instead of its owning wrapper.
        by_parameter = {
            f'{name}.{layer.parameter_name}': layer
            for name, layer in mounted.items() if getattr(layer, 'parameter_name', None)
        }

        def holds_adapter(layer, containers):
            for attr in containers:
                container = getattr(layer, attr, None)
                if container is None or adapter_name not in container:
                    return False
                entry = container[adapter_name]
                weight = getattr(entry, 'weight', entry)
                if weight is None or weight.numel() == 0:
                    return False
            return True

        missing, unmounted = [], []
        for prefix, containers in sorted(wanted.items()):
            layer = mounted.get(prefix) or by_parameter.get(prefix)
            if layer is None:
                missing.append(prefix)
            elif not holds_adapter(layer, containers):
                unmounted.append(prefix)
        if missing:
            raise ValueError(f'{len(missing)} LoRA targets in {adapter_dir} have no module in the base model, so '
                             f'their trained deltas would be silently dropped: {missing[:8]}. A per-expert MoE '
                             'adapter needs a base whose experts are per-expert modules, or the fused '
                             'parameter-target form.')
        if unmounted:
            raise ValueError(f'{len(unmounted)} LoRA targets in {adapter_dir} match a base module but peft mounted no '
                             f"'{adapter_name}' LoRA weights on it, so their trained deltas would be silently "
                             f'dropped: {unmounted[:8]}. The adapter key names must match the base module names.')

    @staticmethod
    def _check_tie_word_embeddings(model) -> None:
        """Untie word embeddings when only ONE side of the tie was actually trained.

        modules_to_save breaks the shared tensor while the config still claims
        tie_word_embeddings=True; flipping the flag keeps both trained sides on reload.
        Best-effort, guarded broadly.
        """
        from swift.dev.utils import HfConfigFactory

        config = model.config
        try:
            from peft.utils import ModulesToSaveWrapper
            if not HfConfigFactory.get_config_attr(config, 'tie_word_embeddings'):
                return
            for module in [model.get_input_embeddings(), model.get_output_embeddings()]:
                if not isinstance(module, ModulesToSaveWrapper):
                    return
            HfConfigFactory.set_config_attr(config, 'tie_word_embeddings', False)
        except Exception:
            pass


def _is_weightless(module) -> bool:
    """A dummy/meta model without parameters or buffers (no materialized HF architecture)."""
    return next(iter(module.parameters()), None) is None and next(iter(module.buffers()), None) is None


class StreamingLoraMerge(StreamingWeightTransform):
    """Fold LoRA adapters into the base weights one module at a time, never holding the whole model.

    A meta base supplies the architecture; each LoRA target is materialized alone, merged via
    peft's ``LoraLayer.merge()``, emitted, and released. Scope: ``is_supported``.
    """

    #: peft nests the wrapped transformers model under ``base_model.model.``, so stripping this prefix
    #: turns a peft module name back into the base-model module path used by the checkpoint keys.
    _PEFT_BASE_PREFIX = 'base_model.model.'

    def __init__(
        self,
        model_config: ModelConfig,
        adapters,
        *,
        checkpoint_config: Optional[CheckpointConfig] = None,
        parallel_size: int = 1,
    ):
        super().__init__(model_config, checkpoint_config=checkpoint_config, parallel_size=parallel_size)
        self.adapters = list(adapters)
        self._base_model = None
        self._base_dir = None
        self._processor = None
        self._peft_model = None
        #: base-model module path -> the peft LoRA layer wrapping it.
        self._lora_modules = {}
        #: base-model module path -> its merged ``{'weight', 'bias'?}``, held only until fully emitted.
        self._merged_cache = {}
        #: peft adapter names loaded onto the base, in ``self.adapters`` order; passed to ``merge()``.
        self._adapter_names = []
        self._target_dtype = model_config.torch_dtype

    def _cast(self, tensor):
        """Match the materialized base dtype without changing adapter computation precision."""
        import torch
        dtype = self._target_dtype
        if isinstance(dtype, str):
            dtype = getattr(torch, dtype)
        return tensor.to(dtype) if dtype is not None and torch.is_floating_point(tensor) else tensor

    def _clone_for_worker(self):
        """Rebuild an unprepared ``StreamingLoraMerge`` for a Ray worker (the base clone cannot pass adapters)."""
        return StreamingLoraMerge(self.model_config, self.adapters, checkpoint_config=self.checkpoint_config)

    def is_supported(self) -> bool:
        """Streaming-compatible? LoRA-family only; no modules_to_save, DoRA, or base-modifying init."""
        from peft import PeftConfig
        from peft.utils import PeftType

        from swift.dev.builder.adapter import attached_head_checkpoint, is_base_modifying_init

        if self.checkpoint_config is not None and self.checkpoint_config.safe_serialization is False:
            # The streaming saver only writes safetensors; pickle ``.bin`` output needs the
            # materialized path.
            return False
        if self.model_config.new_special_tokens:
            # The merge needs the base embedding resized to the adapter's vocabulary; the meta
            # base streams the checkpoint's own row count, so the shapes would not line up.
            return False
        for adapter in self.adapters:
            if attached_head_checkpoint(adapter):
                # The trained head rides beside the LoRA weights (task_head.safetensors); writing it
                # into the model needs the materialized head, so take the path that loads it.
                return False
            config = PeftConfig.from_pretrained(adapter)
            if config.peft_type != PeftType.LORA:
                return False
            # modules_to_save can untie embeddings and add output keys absent from the base
            # checkpoint, which a writer streaming the base key set cannot reproduce.
            if getattr(config, 'modules_to_save', None):
                return False
            if getattr(config, 'target_parameters', None):
                # A parameter target names a bare parameter (experts.down_proj), not a module's
                # .weight/.bias, so stream_tensors passes it through and its delta is never folded.
                logger.warning(f'`{adapter}` targets parameters directly: merging via the materialized path, '
                               'which folds them through peft instead of dropping them.')
                return False
            if getattr(config, 'use_dora', False):
                # DoRA's magnitude vector is derived from the base weight and saved under a bare key
                # the generic loader cannot place onto a meta base; fall back, do not special-case.
                return False
            init = getattr(config, 'init_lora_weights', True)
            if is_base_modifying_init(init):
                # These inits read or rewrite the base weight at injection: broken on a meta base, and
                # the raw adapter only fits the residual base they produce. Materialized re-runs the init.
                logger.warning(f'`{adapter}` uses base-modifying LoRA init ({init!r}): merging via the materialized '
                               'path, which re-runs that init and is only correct against the base checkpoint (same '
                               'dtype) the adapter was trained on.')
                return False
        return True

    def prepare(self) -> None:
        """Build the weightless base, inject every adapter, and index the LoRA target modules."""
        from accelerate import init_empty_weights
        from peft import PeftModel
        from peft.tuners.lora import LoraLayer

        from swift.dev.builder import load_model_processor

        # return_dummy_model builds ``cls(config)`` without reading the checkpoint; under
        # init_empty_weights every parameter lands on meta. download_model=True still fetches it.
        with init_empty_weights():
            base, self._processor = load_model_processor(
                self.model_config, load_model=True, return_dummy_model=True, download_model=True)
        if _is_weightless(base):
            raise NotImplementedError(
                'this model family has no materialized HF architecture; merge its Megatron LoRA checkpoint with '
                '`swift export --to_hf true --mcore_adapter <adapter_dir>` instead of the HF merge path.')
        self._base_model = base
        self._base_dir = base.model_dir

        first, *rest = self.adapters
        peft_model = PeftModel.from_pretrained(base, first, adapter_name='adapter_0', low_cpu_mem_usage=True)
        Merger._check_adapter_mounted(peft_model, first, 'adapter_0')
        self._rematerialize_adapter(peft_model, first, 'adapter_0')
        for index, adapter in enumerate(rest, start=1):
            name = f'adapter_{index}'
            peft_model.load_adapter(adapter, adapter_name=name, low_cpu_mem_usage=True)
            Merger._check_adapter_mounted(peft_model, adapter, name)
            self._rematerialize_adapter(peft_model, adapter, name)
        # Every adapter is merged by name per module: PeftModel.set_adapter takes one name, and
        # LoRA deltas are additive, so merging the list per module equals merge-one-then-next.
        self._adapter_names = [f'adapter_{index}' for index in range(len(self.adapters))]
        self._peft_model = peft_model

        for name, module in peft_model.named_modules():
            if isinstance(module, LoraLayer):
                self._lora_modules[name.removeprefix(self._PEFT_BASE_PREFIX)] = module

    @staticmethod
    def _rematerialize_adapter(peft_model, adapter_dir: str, adapter_name: str) -> None:
        """Pull one adapter's weights off meta and onto CPU, leaving the base weightless.

        peft couples an adapter's device to its base layer's, so injecting onto a meta base parks
        the LoRA weights on meta; reload them and assign directly with peft's own key remapping.
        """
        from peft.utils import load_peft_weights
        from peft.utils.save_and_load import _insert_adapter_name_into_state_dict

        weights = load_peft_weights(adapter_dir, device='cpu')
        weights = _insert_adapter_name_into_state_dict(weights, adapter_name, 'lora_')
        peft_model.load_state_dict(weights, strict=False, assign=True)
        # Assignment bypasses PEFT's load-time autocast; use the same adapter precision policy.
        peft_model.base_model._cast_adapter_dtype(adapter_name=adapter_name, autocast_adapter_dtype=True)

    def source_model_dir(self) -> str:
        return self._base_dir

    def max_shard_size(self) -> str:
        return self.checkpoint_config.max_shard_size if self.checkpoint_config else '5GB'

    def stream_tensors(self, state: dict):
        """Yield every base key, merging LoRA targets in place and passing the rest through.

        The output key set is exactly the base checkpoint's; a module's merged tensors are freed
        once all its keys have been emitted, capping peak memory at one shard plus one module.
        """
        pending = {}
        for key in state:
            module_path, _, suffix = key.rpartition('.')
            if suffix in ('weight', 'bias') and module_path in self._lora_modules:
                pending.setdefault(module_path, set()).add(key)

        for key, lazy in state.items():
            module_path, _, suffix = key.rpartition('.')
            if suffix in ('weight', 'bias') and module_path in self._lora_modules:
                yield key, self._merge_module(module_path, state)[suffix]
                pending[module_path].discard(key)
                if not pending[module_path]:
                    self._merged_cache.pop(module_path, None)
            else:
                yield key, self._cast(lazy.load())

    def _merge_module(self, module_path: str, state: dict) -> dict:
        """Materialize one module's base weight, fold in the LoRA delta via peft, and cache it.

        Cached until every key of the module has been emitted; the base layer is then reset to a
        meta parameter so peft holds no materialized weight while the next module runs.
        """
        cached = self._merged_cache.get(module_path)
        if cached is not None:
            return cached
        import torch

        module = self._lora_modules[module_path]
        base_layer = module.get_base_layer()
        # Base precision must match from_pretrained; adapter deltas keep PEFT's own precision.
        weight = self._cast(state[f'{module_path}.weight'].load())
        base_layer.weight = torch.nn.Parameter(weight, requires_grad=False)
        bias_key = f'{module_path}.bias'
        has_bias = bias_key in state
        bias = self._cast(state[bias_key].load()) if has_bias else None
        if has_bias:
            base_layer.bias = torch.nn.Parameter(bias, requires_grad=False)

        module.merge(adapter_names=self._adapter_names)
        result = {'weight': base_layer.weight.data}
        if has_bias:
            result['bias'] = base_layer.bias.data
        self._merged_cache[module_path] = result

        base_layer.weight = torch.nn.Parameter(
            torch.empty(weight.shape, device='meta', dtype=weight.dtype), requires_grad=False)
        if has_bias:
            base_layer.bias = torch.nn.Parameter(
                torch.empty(bias.shape, device='meta', dtype=bias.dtype), requires_grad=False)
        return result

    def save_metadata(self, output_dir: str) -> None:
        """Write config / generation_config / tokenizer and copy the adapters' sidecar files.

        The non-weight half of ``save_checkpoint``, keeping the sidecar set identical to the
        materialized output.
        """
        from swift.dev.model import save_checkpoint

        base = self._base_model
        base.config.save_pretrained(output_dir)
        if getattr(base, 'generation_config', None) is not None:
            base.generation_config.save_pretrained(output_dir)
        model_meta = getattr(base, 'model_meta', None)
        save_checkpoint(
            None,
            self._processor,
            output_dir,
            model_dirs=list(self.adapters) + [self._base_dir],
            additional_saved_files=(model_meta.additional_saved_files if model_meta is not None else None))
        from swift.dev.model.decision_head import export_merged_scoring_head

        export_merged_scoring_head(base, self._base_dir, self.adapters, output_dir)


#: One adapter directory's on-disk names (peft's layout; a swift-format checkpoint uses the same
#: file names inside its per-adapter subdirectories).
_ADAPTER_CONFIG_NAME = 'adapter_config.json'
_ADAPTER_WEIGHTS_NAME = 'adapter_model.safetensors'
#: Legacy swift checkpoints park per-adapter side state (activations of extra_state_keys) here;
#: peft's layout has no counterpart, so a checkpoint carrying it cannot be converted.
_EXTRA_STATE_DIR = 'extra_states'
#: The adapter-name segment peeled off each LoRA parameter key when rewriting into peft's form.
_KEY_REWRITES = ('lora_A', 'lora_B', 'lora_embedding_A', 'lora_embedding_B')


def run_merge_lora(
    model_config: ModelConfig,
    tuner_config: TunerConfig,
    *,
    template_config: Optional[TemplateConfig] = None,
    checkpoint_config: Optional[CheckpointConfig] = None,
    output_dir: Optional[str] = None,
    device_map: Optional[Any] = None,
    replace_if_exists: bool = False,
    parallel_size: int = 1,
) -> str:
    """Merge ``tuner_config.adapters`` into the base model and save it; returns the output directory.

    Defaults to ``'{first adapter}-merged'`` so a merge next to the checkpoint needs no argument;
    an existing directory is left untouched unless ``replace_if_exists`` (merging is idempotent,
    and accidentally re-writing multi-GB weights is expensive).
    """
    merger = Merger(
        model_config,
        tuner_config,
        template_config=template_config,
        checkpoint_config=checkpoint_config,
        output_dir=output_dir,
        device_map=device_map,
        replace_if_exists=replace_if_exists,
        parallel_size=parallel_size)
    return merger().path


def run_to_peft_format(adapter: str, output_dir: str) -> str:
    """Convert a Swift-format adapter to PEFT's directory layout; returns the converted directory.

    A directory without a ``default/`` subdirectory is already in peft layout and is returned
    unchanged; otherwise every per-adapter subdirectory is rewritten in place into the copy at
    ``output_dir`` and the ``default`` adapter is hoisted to the top level.
    """
    os.makedirs(output_dir, exist_ok=True)
    if 'default' not in os.listdir(adapter):
        logger.info('The format of the checkpoint is already in peft format.')
        return adapter
    _save_to_peft_format(adapter, output_dir)
    logger.info(f'Converting the swift format checkpoint to peft format, and saving it to: `{output_dir}`')
    return output_dir


def _reject_unconvertible(adapter_config: Dict[str, Any]) -> None:
    """Refuse adapter configs the peft layout cannot represent, naming the reason."""
    tuner = adapter_config.get('peft_type')
    if tuner != 'LORA':
        raise ValueError(f'Only LoRA can be converted to peft format, got {tuner!r}.')
    if adapter_config.get('use_qa_lora') or adapter_config.get('use_merged_linear'):
        raise ValueError('Cannot convert to peft format: use_qa_lora / use_merged_linear produce parameter '
                         'shapes the peft layout has no counterpart for.')


def _peft_state_dict(state_dict: Dict[str, Any], adapter: str) -> Dict[str, Any]:
    """Rewrite one adapter's swift-format keys into peft's naming.

    Two mechanical rules: keys gain the ``base_model.model.`` prefix peft expects, and the
    adapter-name segment (``lora_A.<adapter>.``) is peeled off every tuner parameter. DoRA's
    ``lora_magnitude_vector`` carries the adapter name without a trailing dot.
    """
    rewritten: Dict[str, Any] = {}
    for key, value in state_dict.items():
        if not key.startswith('base_model.model.'):
            key = 'base_model.model.' + key
        for part in _KEY_REWRITES:
            key = key.replace(f'{part}.{adapter}.', f'{part}.')
        key = key.replace(f'lora_magnitude_vector.{adapter}', 'lora_magnitude_vector')
        rewritten[key] = value
    return rewritten


def _write_peft_adapter_config(adapter_config: Dict[str, Any], adapter_dir: str) -> None:
    """Write ``adapter_config.json`` in plain peft form, dropping swift's own keys.

    Swift-only knobs with no peft field (LoRA+ lr ratios, lora dtype, ...) ride the sibling
    ``additional_config.json``.
    """
    import dataclasses
    from peft import LoraConfig

    field_names = {field.name for field in dataclasses.fields(LoraConfig)}
    filtered = {key: value for key, value in adapter_config.items() if key in field_names and key != 'peft_type'}
    filtered['peft_type'] = 'LORA'
    LoraConfig(**filtered).save_pretrained(adapter_dir)
    additional = {
        'lora_dtype': adapter_config.get('lora_dtype'),
        'lorap_lr_ratio': adapter_config.get('lorap_lr_ratio', 16.0),
        'lorap_emb_lr': adapter_config.get('lorap_emb_lr', 1e-6),
    }
    with open(os.path.join(adapter_dir, 'additional_config.json'), 'w', encoding='utf-8') as stream:
        json.dump(additional, stream)


def _load_adapter_state(adapter_dir: str) -> Dict[str, Any]:
    """Load one adapter directory's weights (safetensors only; the .bin form is refused)."""
    weights_path = os.path.join(adapter_dir, _ADAPTER_WEIGHTS_NAME)
    if not os.path.isfile(weights_path):
        raise ValueError(f'{adapter_dir} carries no {_ADAPTER_WEIGHTS_NAME}: the safetensors file is '
                         'required to convert the adapter (the .bin form is refused to prevent '
                         'malicious code).')
    from safetensors.torch import load_file

    return load_file(weights_path)


def _save_adapter_state(state_dict: Dict[str, Any], adapter_dir: str) -> None:
    from safetensors.torch import save_file

    save_file(state_dict, os.path.join(adapter_dir, _ADAPTER_WEIGHTS_NAME), metadata={'format': 'pt'})


def _save_to_peft_format(ckpt_dir: str, output_dir: str) -> None:
    """The conversion kernel: validate, copy, rewrite each adapter, hoist ``default`` to the top."""
    if not os.path.exists(ckpt_dir):
        raise ValueError(f'ckpt_dir: {ckpt_dir} must exist on local disk.')
    if os.path.exists(os.path.join(ckpt_dir, _EXTRA_STATE_DIR)):
        raise ValueError('Cannot convert to peft format: the checkpoint carries extra state dicts '
                         f'({_EXTRA_STATE_DIR}/) that the peft layout has no place for.')
    adapter_names = [
        sub_dir for sub_dir in os.listdir(ckpt_dir)
        if os.path.isfile(os.path.join(ckpt_dir, sub_dir, _ADAPTER_CONFIG_NAME))
    ]
    configs = {}
    for adapter in adapter_names:
        with open(os.path.join(ckpt_dir, adapter, _ADAPTER_CONFIG_NAME), encoding='utf-8') as stream:
            configs[adapter] = json.load(stream)
        _reject_unconvertible(configs[adapter])

    os.makedirs(output_dir, exist_ok=True)
    if ckpt_dir != output_dir:
        shutil.copytree(ckpt_dir, output_dir, dirs_exist_ok=True)

    for adapter in adapter_names:
        adapter_dir = os.path.join(output_dir, adapter)
        _save_adapter_state(_peft_state_dict(_load_adapter_state(adapter_dir), adapter), adapter_dir)
        _write_peft_adapter_config(configs[adapter], adapter_dir)

    if 'default' in adapter_names:
        # Hoist the default adapter to the top level: peft expects config and weights side by side;
        # only adapter_config.json moves explicitly, the rest of the subdirectory leaves with rmtree.
        default_dir = os.path.join(output_dir, 'default')
        shutil.move(os.path.join(default_dir, _ADAPTER_CONFIG_NAME), os.path.join(output_dir, _ADAPTER_CONFIG_NAME))
        _save_adapter_state(_load_adapter_state(default_dir), output_dir)
        shutil.rmtree(default_dir)
