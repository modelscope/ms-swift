# Copyright (c) ModelScope Contributors. All rights reserved.
import inspect
import torch
from contextlib import contextmanager
from importlib import import_module

from .base import ModelArch, ModelLoader, register_model


def _generic_init_handles_axial() -> bool:
    """Whether this transformers' generic ``_init_weights`` dispatches the custom ``axial`` rope.

    transformers >=5.19 resolves custom rotary types through the module's own
    ``compute_*_rope_parameters``; older versions only know ``ROPE_INIT_FUNCTIONS`` and raise
    ``KeyError('axial')`` re-initializing a vision rotary's nonpersistent buffers.
    """
    from transformers.modeling_utils import PreTrainedModel

    try:
        return 'compute_axial_rope_parameters' in inspect.getsource(PreTrainedModel._init_weights)
    except (OSError, TypeError):
        return False


@register_model
class LFM3Loader(ModelLoader):
    model_type = 'lfm3'
    # Register BOTH native and remote paths: prefer the native class, else Auto* resolves the
    # checkpoint's remote code. Config/model must resolve on the SAME side; ordered candidates pair them.
    config_cls = ['transformers:Lfm3Config', 'transformers:AutoConfig']
    model_cls = ['transformers:Lfm3ForCausalLM', 'transformers:AutoModelForCausalLM']
    trust_remote_code = True
    architectures = ['Lfm3ForCausalLM']
    template = 'lfm3'
    # Floor of the shipped remote code (checkpoint transformers_version 5.12.1); the native
    # in-tree path is preferred automatically from 5.23.
    requires = ['transformers>=5.12']
    models = ['LiquidAI/LFM3-1.7B', 'LiquidAI/LFM3-1.7B-Base']

    def process_config(self, config):
        # Generic validation remaps "conv" -> "linear_attention", but the remote code keys its mask
        # dict on "conv"; restore it on REMOTE configs only -- native classes use the current convention.
        for cfg in (config, getattr(config, 'text_config', None)):
            if cfg is None or not type(cfg).__module__.startswith('transformers_modules'):
                continue
            layer_types = getattr(cfg, 'layer_types', None)
            if isinstance(layer_types, list) and 'linear_attention' in layer_types:
                cfg.layer_types = ['conv' if t == 'linear_attention' else t for t in layer_types]
        return config


@register_model
class LFM3VLLoader(LFM3Loader):
    model_type = 'lfm3_vl'
    # Declared explicitly (not only inherited): _remote_vl_init_compat resolves remote code itself,
    # so the exhaustive remote-code guard scans this class's own body for the flag.
    trust_remote_code = True
    config_cls = ['transformers:Lfm3VlConfig', 'transformers:AutoConfig']
    # The VL checkpoint's auto_map registers AutoModelForImageTextToText (not AutoModelForCausalLM).
    model_cls = ['transformers:Lfm3VlForConditionalGeneration', 'transformers:AutoModelForImageTextToText']
    architectures = ['Lfm3VlForConditionalGeneration']
    template = 'lfm3_vl'
    # The VL remote code targets transformers 5.19; the bridges below are measured on 5.16.1, so the
    # text family's 5.12 floor does not apply here.
    requires = ['transformers>=5.16']
    is_multimodal = True
    tags = ['vision', 'video']
    models = ['LiquidAI/LFM3-VL-2B']

    @property
    def model_arch(self) -> ModelArch:
        return ModelArch(
            language_model=['model.language_model', 'lm_head'],
            aligner='model.multi_modal_projector',
            vision_tower='model.vision_tower',
        )

    @contextmanager
    def _remote_vl_init_compat(self, model_dir, config):
        """Bridge older transformers' generic rotary re-init for the shipped axial vision RoPE.

        On transformers <5.19 ``from_pretrained`` dies with ``KeyError('axial')`` re-initializing the
        vision rotary's nonpersistent buffers (never in the checkpoint, so the missing-key init pass
        always visits them). Install the missing dispatch on the REMOTE ``Lfm3VlPreTrainedModel``
        class only -- never a native class, never another family. Idempotent and stays installed:
        later missing-key init passes (reload, meta materialization) need the same branch. No-op on
        the native path or on transformers that already dispatch axial.
        """
        from .base import _import_candidates

        try:
            _import_candidates('transformers:Lfm3VlForConditionalGeneration', type(self), 'model_cls')
            native = True
        except ImportError:
            native = False
        # ``yield`` stays outside the ``try``: an ImportError raised by the ``with`` body must reach
        # the caller, not be swallowed as "no native class" and turn into a contextlib error.
        if native or _generic_init_handles_axial():
            yield  # native class resolved, or transformers already dispatches axial
            return
        class_ref = (getattr(config, 'auto_map', None) or {}).get('AutoModelForImageTextToText')
        if not class_ref:
            yield
            return
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        remote_cls = get_class_from_dynamic_module(class_ref, model_dir)
        modeling = import_module(remote_cls.__module__)
        base = modeling.Lfm3VlPreTrainedModel
        rotary = modeling.Lfm3VlVisionRotaryEmbedding
        if not getattr(base, '_swift_lfm3vl_axial_init', False):
            original_init = base._init_weights

            def _init_weights(self, module):
                if isinstance(module, rotary):
                    inv_freq, scaling = module.compute_axial_rope_parameters(module.config)
                    with torch.no_grad():
                        module.inv_freq.copy_(inv_freq)
                        module.original_inv_freq.copy_(inv_freq)
                    module.attention_scaling = scaling
                    return
                return original_init(self, module)

            base._init_weights = _init_weights
            base._swift_lfm3vl_axial_init = True
        yield

    def _install_remote_generation_compat(self, model_dir, config):
        """Drop grid companions when transformers drops their pixels outside prefill.

        The generic ``prepare_inputs_for_generation`` drops ``pixel_values`` after prefill but keeps
        ``image_grid_thw`` / ``video_grid_thw``; the shipped LFM3-VL REMOTE forward requires pixels
        and grid together and dies on decode step 2. Bridge it on the REMOTE
        ``Lfm3VlForConditionalGeneration`` class only (never a native class, never another family):
        remove a grid companion whose pixel tensor is absent. No-op when both or neither are present,
        and on transformers versions that forward pixels every step. Idempotent.
        """
        from .base import _import_candidates

        try:
            _import_candidates('transformers:Lfm3VlForConditionalGeneration', type(self), 'model_cls')
            return  # native forward tolerates grid-without-pixels; nothing to bridge
        except ImportError:
            pass
        class_ref = (getattr(config, 'auto_map', None) or {}).get('AutoModelForImageTextToText')
        if not class_ref:
            return
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        remote_cls = get_class_from_dynamic_module(class_ref, model_dir)
        # ``prepare_inputs_for_generation`` comes from GenerationMixin, which only the
        # ForConditionalGeneration class mixes in (the remote PreTrainedModel base does not).
        if getattr(remote_cls, '_swift_lfm3vl_grid_prepare', False):
            return
        original_prepare = remote_cls.prepare_inputs_for_generation

        def prepare_inputs_for_generation(self, *args, **kwargs):
            inputs = original_prepare(self, *args, **kwargs)
            if inputs.get('pixel_values') is None:
                inputs.pop('image_grid_thw', None)
            if inputs.get('pixel_values_videos') is None:
                inputs.pop('video_grid_thw', None)
            return inputs

        remote_cls.prepare_inputs_for_generation = prepare_inputs_for_generation
        remote_cls._swift_lfm3vl_grid_prepare = True

    def build_model(self, model_dir, config, processor, **kwargs):
        with self._remote_vl_init_compat(model_dir, config):
            self._install_remote_generation_compat(model_dir, config)
            return super().build_model(model_dir, config, processor, **kwargs)

    def build_model_from_config(self, config, processor, **kwargs):
        with self._remote_vl_init_compat(self.model_info.model_dir, config):
            self._install_remote_generation_compat(self.model_info.model_dir, config)
            return super().build_model_from_config(config, processor, **kwargs)
