# Copyright (c) ModelScope Contributors. All rights reserved.
from contextlib import nullcontext

from swift.dev.utils import get_logger
from .base import ModelLoader, register_model

logger = get_logger()


@register_model
class Ling3Loader(ModelLoader):
    model_type = 'ling3'
    model_cls = 'transformers:AutoModelForCausalLM'
    trust_remote_code = True
    architectures = ['BailingMoeV3ForCausalLM']
    template = 'ling3'
    is_moe = True
    mcore_model_type = 'bailing_hybrid'
    requires = ['transformers>=4.57.1,<6', 'einops', 'flash-linear-attention']
    models = ['inclusionAI/Ling-3.0-tiny', 'inclusionAI/Ling-3.0-flash']

    @staticmethod
    def _ensure_torch_fx_flag():
        # transformers 5.x dropped is_torch_fx_available; the published 4.x-era remote modeling
        # imports it at module scope. process_config runs driver-side while the remote module is
        # resolved actor-side, so both entries need the shim in their own process.
        import transformers.utils.import_utils as import_utils

        if not hasattr(import_utils, 'is_torch_fx_available'):
            import_utils.is_torch_fx_available = lambda: True

    def process_config(self, config):
        self._ensure_torch_fx_flag()
        if getattr(config, 'rope_parameters', None) is None:
            config.rope_parameters = {'rope_type': 'default', 'rope_theta': config.rope_theta}
        # postprocess_load_config runs after this hook and its 4.x compat step nulls rope_scaling,
        # which 5.x aliases to rope_parameters -- so the repair above (and the injected default the
        # tf5 shim needs) is undone before build_model. Keep the pre-null dict to restore there.
        self._ling3_rope_parameters = getattr(config, 'rope_parameters', None)
        return config

    @staticmethod
    def _mirror_legacy_flash_attn_flag(model_dir, config):
        """Carry the checkpoint's legacy FA2 declaration over to the name transformers 5.x gates on.

        The published remote code declares ``_supports_flash_attn_2 = True`` on
        ``BailingMoeV3PreTrainedModel``. transformers 5.16 renamed the flag to
        ``_supports_flash_attn`` and its attention gate reads only the new name
        (``modeling_utils.py``: ``if not self._supports_flash_attn: raise``), while the legacy
        alias is honoured elsewhere in the same file. So a model that does implement FA2 is
        refused at load with "does not support Flash Attention 2 yet", and the shipped example
        (which asks for ``--attn_impl flash_attention_2``) cannot run.

        Mirror onto the class that *declares* the legacy flag, not onto the auto-map leaf: the
        gate also runs for sibling subclasses (``BailingMoeV3Model``), which inherit from the
        declaring base but not from the leaf. Mirror only when the checkpoint explicitly claims
        the legacy flag and the new one is unset there; never invent support. Idempotent.
        """
        auto_map = getattr(config, 'auto_map', None) or {}
        reference = auto_map.get('AutoModelForCausalLM')
        if not reference:
            return
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        try:
            model_cls = get_class_from_dynamic_module(reference, model_dir, local_files_only=True)
        except Exception as e:  # noqa: BLE001
            # Best effort: the real load below fails on the same cause and reports it.
            logger.debug('Ling-3 remote class %s could not be resolved for the FA2 flag mirror: %r', reference, e)
            return
        for klass in model_cls.__mro__:
            if not klass.__dict__.get('_supports_flash_attn_2', False):
                continue
            if not klass.__dict__.get('_supports_flash_attn', False):
                klass._supports_flash_attn = True
            break

    def _construction_context(self, model_dir, config, kwargs):
        from transformers import __version__

        from ._ling3_compat import is_ling3_tiny
        from ._ling3_rope import ling3_rope_construction, transformers_compatibility

        self._ensure_torch_fx_flag()
        self._mirror_legacy_flash_attn_flag(model_dir, config)
        tiny = is_ling3_tiny(config)
        path = transformers_compatibility(__version__, warn=True) if tiny else None
        if tiny and path == 'tf5' and getattr(config, 'rope_parameters', None) is None:
            # The tf5 shim reads rope_parameters['rope_theta'] and the remote MLA constructor reads
            # rope_scaling; the 4.x compat step nulled both. Restore the checkpoint's own flat dict.
            params = getattr(self, '_ling3_rope_parameters', None)
            if params is not None:
                config.rope_parameters = dict(params)
        rope = getattr(config, 'rope_scaling', None)
        if isinstance(rope, dict) and 'factor' not in rope:
            if not tiny or (path == 'tf4' and rope.get('rope_type', 'default') == 'default'
                            and rope.get('type', 'default') == 'default'):
                config.rope_scaling = dict(rope, factor=1.0, rope_type='linear')
        return ling3_rope_construction(model_dir, config, kwargs) if tiny else nullcontext(None)

    def build_model(self, model_dir, config, processor, **kwargs):
        with self._construction_context(model_dir, config, kwargs) as finalize:
            model = super().build_model(model_dir, config, processor, **kwargs)
            if finalize is not None:
                finalize(model)
        return model

    def build_model_from_config(self, config, processor, **kwargs):
        self._apply_trust_remote_code(kwargs)
        with self._construction_context(self.model_info.model_dir, config, kwargs):
            model = self.resolve_model_cls().from_config(config, **kwargs)
            # Meta peers rebuild RoPE when FSDP materializes their buffers via _apply.
            model._tied_weights_keys = {}
        return model

    @staticmethod
    def _extend_mtp_cache(model):
        import sys
        from transformers.cache_utils import DynamicCache

        class MtpDynamicCache(DynamicCache):

            def update(self, key_states, value_states, layer_idx, *args, **kwargs):
                if hasattr(self, 'layers'):
                    from transformers.cache_utils import DynamicLayer

                    while len(self.layers) <= layer_idx:
                        self.layers.append(DynamicLayer())
                return super().update(key_states, value_states, layer_idx, *args, **kwargs)

        # Only the loaded remote-code modules use this cache; other families retain the native class.
        for module in model.modules():
            namespace = sys.modules[type(module).__module__]
            if getattr(namespace, 'DynamicCache', None) is DynamicCache:
                namespace.DynamicCache = MtpDynamicCache

    def process_model(self, model):
        model = super().process_model(model)
        from ._ling3_compat import install_ling3_compat, is_ling3_tiny, patch_ling3_packing

        if getattr(model.config, 'num_nextn_predict_layers', 0):
            self._extend_mtp_cache(model)
        if is_ling3_tiny(model.config):
            if not getattr(model.config, 'num_nextn_predict_layers', 0):
                install_ling3_compat(model)
            patch_ling3_packing(model)
        return model
