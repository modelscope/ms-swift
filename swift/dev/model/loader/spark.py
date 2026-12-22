# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

from .base import ModelLoader, register_model


@register_model
class Spark2_5Loader(ModelLoader):
    """Spark-X2.5: remote-code ``modeling_spark.py``, exported by transformers 4.57.1.

    ``build_config`` patches the remote module in place so it imports under transformers>=5 (the
    tied-weights mapping shape and the renamed mask helpers); patching before ``from_pretrained``
    resolves the classes keeps the loading path -- and therefore remote-code saving -- unchanged.
    ``modeling_spark.py`` calls ``eager_attention_forward`` directly and declares neither sdpa nor
    flash_attn support, so eager is the only implementation it accepts.
    """

    model_type = 'spark2_5'
    model_cls = 'transformers:AutoModelForCausalLM'
    trust_remote_code = True
    architectures = ['Spark2_5ForCausalLM']
    template = 'spark2_5'
    # `modeling_spark.py` imports `transformers.masking_utils.create_sliding_window_causal_mask`
    # and `transformers.utils.TransformersKwargs`; config.json was exported by 4.57.1.
    requires = ['transformers>=4.57']
    models = [
        'XHToken/Spark-X2.5-1.7B-Base',
        'XHToken/Spark-X2.5-1.7B',
        'XHToken/Spark-X2.5-4B-Base',
        'XHToken/Spark-X2.5-4B',
    ]

    def build_config(self, model_dir: str, **kwargs):
        self._patch_remote_code(model_dir)
        return super().build_config(model_dir, **kwargs)

    @classmethod
    def postprocess_load_config(cls, config, *, torch_dtype=None, attn_impl=None, trust_remote_code=False):
        super().postprocess_load_config(
            config, torch_dtype=torch_dtype, attn_impl='eager', trust_remote_code=trust_remote_code)

    @staticmethod
    def _patch_remote_code(model_dir: str) -> None:
        import sys
        import transformers
        from packaging import version
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        if version.parse(transformers.__version__) < version.parse('5.0.0.dev'):
            return
        model_cls = get_class_from_dynamic_module('modeling_spark.Spark2_5ForCausalLM', model_dir)
        modeling_module = sys.modules[model_cls.__module__]
        if getattr(modeling_module, '_swift_patched', False):
            return
        modeling_module._swift_patched = True

        # transformers>=5 expects a {tied_weight: source_weight} mapping, and `post_init` calls
        # `.keys()` on it, so the 4.x list form cannot even be constructed.
        if isinstance(model_cls._tied_weights_keys, list):
            # `Spark2_5Model` names its embedding `embedding`, not `embed_tokens`.
            model_cls._tied_weights_keys = {'lm_head.weight': 'model.embedding.weight'}

        # transformers>=5 renamed `input_embeds` to `inputs_embeds` and dropped `cache_position`.
        for name in ['create_causal_mask', 'create_sliding_window_causal_mask']:
            setattr(modeling_module, name, Spark2_5Loader._compat_mask_fn(getattr(modeling_module, name)))

    @staticmethod
    def _compat_mask_fn(mask_fn):

        def new_mask_fn(*args, **kwargs):
            if 'input_embeds' in kwargs:
                kwargs['inputs_embeds'] = kwargs.pop('input_embeds')
            kwargs.pop('cache_position', None)
            return mask_fn(*args, **kwargs)

        return new_mask_fn
