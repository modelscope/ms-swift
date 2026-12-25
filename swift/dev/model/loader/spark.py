# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

from .base import ModelLoader, register_model


@register_model
class Spark2_5Loader(ModelLoader):
    """Spark-X2.5: remote-code ``modeling_spark.py``, exported by transformers 4.57.1.

    ``modeling_spark.py`` calls ``eager_attention_forward`` directly and declares neither sdpa nor
    flash_attn support, so eager is the only implementation it accepts.
    """

    model_type = 'spark2_5'
    model_cls = 'transformers:AutoModelForCausalLM'
    trust_remote_code = True
    architectures = ['Spark2_5ForCausalLM']
    template = 'spark2_5'
    # `modeling_spark.py` imports the 4.57 mask helpers by their 4.x names (`input_embeds`) and
    # declares `_tied_weights_keys` as a list; transformers 5.x breaks both.
    requires = ['transformers>=4.57,<5']
    models = [
        'XHToken/Spark-X2.5-1.7B-Base',
        'XHToken/Spark-X2.5-1.7B',
        'XHToken/Spark-X2.5-4B-Base',
        'XHToken/Spark-X2.5-4B',
    ]

    @classmethod
    def postprocess_load_config(cls, config, *, torch_dtype=None, attn_impl=None, trust_remote_code=False):
        super().postprocess_load_config(
            config, torch_dtype=torch_dtype, attn_impl='eager', trust_remote_code=trust_remote_code)
