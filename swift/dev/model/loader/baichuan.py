# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

from .base import ModelLoader, register_model


@register_model
class BaichuanM1Loader(ModelLoader):
    model_type = 'baichuan_m1'
    model_cls = 'transformers:AutoModelForCausalLM'
    architectures = ['BaichuanM1ForCausalLM']
    template = 'baichuan_m1'
    requires = ['transformers>=4.48']
    # The checkpoint ships its own modeling_baichuan; config/processor/model load via remote code.
    trust_remote_code = True
    models = [('baichuan-inc/Baichuan-M1-14B-Instruct', 'baichuan-inc/Baichuan-M1-14B-Instruct')]

    def build_model(self, model_dir, config, processor, **kwargs):
        # Cast q to k's dtype before the remote RotaryEmbedding; patch the class before weights load.
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        rotary_embedding = get_class_from_dynamic_module('modeling_baichuan.RotaryEmbedding', model_dir)
        _old_forward = rotary_embedding.forward

        def _new_forward(self, q, k, seqlen_offset=None, cu_seqlens=None, max_seqlen=None):
            q = q.to(k.dtype)
            return _old_forward(self, q, k, seqlen_offset, cu_seqlens, max_seqlen)

        rotary_embedding.forward = _new_forward
        return super().build_model(model_dir, config, processor, **kwargs)
