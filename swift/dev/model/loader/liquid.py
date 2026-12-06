# Copyright (c) ModelScope Contributors. All rights reserved.
import inspect
from contextlib import contextmanager
from importlib import import_module

import torch

from .base import ModelArch, ModelLoader, register_model


def _generic_init_handles_axial() -> bool:
    """Whether this transformers' generic ``_init_weights`` dispatches the custom ``axial`` rope.

    transformers >=5.19 resolves custom rotary types through the module's own
    ``compute_*_rope_parameters``; older versions only know ``ROPE_INIT_FUNCTIONS`` and raise
    ``KeyError('axial')`` re-initializing a vision rotary's nonpersistent buffers.
    """
    from transformers.modeling_utils import PreTrainedModel

    try:
        return "compute_axial_rope_parameters" in inspect.getsource(PreTrainedModel._init_weights)
    except (OSError, TypeError):
        return False


@register_model
class LFM3Loader(ModelLoader):
    model_type = "lfm3"
    # Published LFM3 checkpoints ship their own code (config.json auto_map, written against
    # transformers 5.12); the in-tree classes only exist from transformers 5.23. Register BOTH
    # paths: prefer the native class when this process has it, else fall back to the Auto* class,
    # which resolves the checkpoint's remote code under trust_remote_code (H24 F1: the family was
    # registered in-tree-only with trust_remote_code=False, so on transformers<5.23 AutoConfig fell
    # to the auto_map path and refused it -- unusable as shipped, with no CLI flag to opt in).
    # Config and model must resolve on the SAME side: a native model reading a remote config (or
    # vice versa) hits fields the other side never declares (H24 F2: remote Lfm3VlConfig lacks
    # ``attention_dropout`` that native modeling reads). The ordered config_cls candidates keep
    # them paired -- native config when the native model resolves, remote config otherwise.
    config_cls = ["transformers:Lfm3Config", "transformers:AutoConfig"]
    model_cls = ["transformers:Lfm3ForCausalLM", "transformers:AutoModelForCausalLM"]
    trust_remote_code = True
    architectures = ["Lfm3ForCausalLM"]
    template = "lfm3"
    # Floor of the shipped remote code (checkpoint transformers_version 5.12.1); the native
    # in-tree path is preferred automatically from 5.23. The old ">=5.23" bound warned users of
    # older transformers to upgrade even though the remote path loads fine there.
    requires = ["transformers>=5.12"]
    models = ["LiquidAI/LFM3-1.7B", "LiquidAI/LFM3-1.7B-Base"]

    def process_config(self, config):
        # Generic config validation on transformers >=5.1x remaps legacy layer-type names
        # ("conv" -> "linear_attention", the LFMv2 convention). The shipped LFM3 remote code
        # owns "conv" as its short-convolution layer type and keys its per-layer-type mask dict
        # on it, so the remap makes the remote forward die with KeyError('linear_attention').
        # Restore the family's own vocabulary on REMOTE configs only -- native in-tree classes
        # use the current convention and must not be touched.
        for cfg in (config, getattr(config, "text_config", None)):
            if cfg is None or not type(cfg).__module__.startswith("transformers_modules"):
                continue
            layer_types = getattr(cfg, "layer_types", None)
            if isinstance(layer_types, list) and "linear_attention" in layer_types:
                cfg.layer_types = ["conv" if t == "linear_attention" else t for t in layer_types]
        return config


@register_model
class LFM3VLLoader(LFM3Loader):
    model_type = "lfm3_vl"
    # Declared explicitly (not only inherited from LFM3Loader): _remote_vl_init_compat below
    # resolves the checkpoint's remote code itself, so the exhaustive remote-code guard scans
    # this class's own body for the flag.
    trust_remote_code = True
    config_cls = ["transformers:Lfm3VlConfig", "transformers:AutoConfig"]
    # The VL checkpoint's auto_map registers AutoModelForImageTextToText (not AutoModelForCausalLM).
    model_cls = ["transformers:Lfm3VlForConditionalGeneration", "transformers:AutoModelForImageTextToText"]
    architectures = ["Lfm3VlForConditionalGeneration"]
    template = "lfm3_vl"
    # The VL checkpoint's remote code is written against transformers 5.19 (config.json
    # transformers_version 5.19.0.dev0); the bridges below are measured on 5.16.1 and nothing
    # older is known to load, so the text family's 5.12 floor does not apply here.
    requires = ["transformers>=5.16"]
    is_multimodal = True
    tags = ["vision"]
    models = ["LiquidAI/LFM3-VL-2B"]

    @property
    def model_arch(self) -> ModelArch:
        return ModelArch(
            language_model=["model.language_model", "lm_head"],
            aligner="model.multi_modal_projector",
            vision_tower="model.vision_tower",
        )

    @contextmanager
    def _remote_vl_init_compat(self, model_dir, config):
        """Bridge older transformers' generic rotary re-init for the shipped axial vision RoPE.

        The checkpoint's remote modeling relies on transformers >=5.19's ``_init_weights``
        dispatching custom rope types through the module's own ``compute_axial_rope_parameters``;
        on older transformers ``from_pretrained`` dies with ``KeyError('axial')`` while
        re-initializing the vision rotary's nonpersistent buffers (they are never in the
        checkpoint, so the missing-key init pass always visits them). Install the missing
        dispatch on the REMOTE ``Lfm3VlPreTrainedModel`` class only -- never a native class,
        never another family -- delegating every other module to the original generic init.
        Idempotent, and stays installed: later missing-key init passes (reload, meta
        materialization) need the same branch. No-op on the native path or on transformers
        that already dispatch axial.
        """
        from .base import _import_candidates

        try:
            _import_candidates("transformers:Lfm3VlForConditionalGeneration", type(self), "model_cls")
            native = True
        except ImportError:
            native = False
        # ``yield`` stays outside the ``try``: an ImportError raised by the ``with`` body must reach
        # the caller, not be swallowed as "no native class" and turn into a contextlib error.
        if native or _generic_init_handles_axial():
            yield  # native class resolved, or transformers already dispatches axial
            return
        class_ref = (getattr(config, "auto_map", None) or {}).get("AutoModelForImageTextToText")
        if not class_ref:
            yield
            return
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        remote_cls = get_class_from_dynamic_module(class_ref, model_dir)
        modeling = import_module(remote_cls.__module__)
        base = modeling.Lfm3VlPreTrainedModel
        rotary = modeling.Lfm3VlVisionRotaryEmbedding
        if not getattr(base, "_swift_lfm3vl_axial_init", False):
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
        """Drop grid companions when transformers drops their pixels outside prefill (Z07-5).

        transformers' generic ``prepare_inputs_for_generation`` forwards multimodal kwargs only
        during prefill for the keys it knows (``MULTIMODAL_INPUTS_TO_DROP_OUTSIDE_PREFILL``:
        ``pixel_values``, ``pixel_values_videos``, ...). ``image_grid_thw`` / ``video_grid_thw``
        are NOT in that list, so on every decode step the model still receives the grid while the
        pixels are gone. Native in-tree VL forwards tolerate that (they key on the pixels alone),
        but the shipped LFM3-VL REMOTE forward enforces ``pixel_values`` and ``image_grid_thw``
        supplied together and dies on decode step 2 with ``ValueError: pixel_values and
        image_grid_thw must be supplied together`` -- every image infer through the transformers
        sampler. Bridge it on the REMOTE ``Lfm3VlForConditionalGeneration`` class only (never a
        native class, never another family): after the original prepare has decided what to forward,
        remove a grid companion whose pixel tensor is absent, restoring the remote forward's own
        invariant. A no-op when both are present (prefill), when neither was passed (text rows),
        and on transformers versions that forward pixels every step. Idempotent.
        """
        from .base import _import_candidates

        try:
            _import_candidates("transformers:Lfm3VlForConditionalGeneration", type(self), "model_cls")
            return  # native forward tolerates grid-without-pixels; nothing to bridge
        except ImportError:
            pass
        class_ref = (getattr(config, "auto_map", None) or {}).get("AutoModelForImageTextToText")
        if not class_ref:
            return
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        remote_cls = get_class_from_dynamic_module(class_ref, model_dir)
        # ``prepare_inputs_for_generation`` comes from GenerationMixin, which only the
        # ForConditionalGeneration class mixes in (the remote PreTrainedModel base does not).
        if getattr(remote_cls, "_swift_lfm3vl_grid_prepare", False):
            return
        original_prepare = remote_cls.prepare_inputs_for_generation

        def prepare_inputs_for_generation(self, *args, **kwargs):
            inputs = original_prepare(self, *args, **kwargs)
            if inputs.get("pixel_values") is None:
                inputs.pop("image_grid_thw", None)
            if inputs.get("pixel_values_videos") is None:
                inputs.pop("video_grid_thw", None)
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
