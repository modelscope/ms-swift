# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

from .base import ModelArch, ModelLoader, register_model


def _silence_remote_tokenizer_logger(processor):
    """The remote-code tokenizer (``tokenization_kimi.py`` / tiktoken) warns on every
    ``encode(..., add_special_tokens=False)`` call, which spams streaming inference; silence it."""
    import logging

    from swift.dev.template.processor import unwrap_tokenizer

    tokenizer = unwrap_tokenizer(processor)
    logging.getLogger(type(tokenizer).__module__).setLevel(logging.ERROR)


@register_model
class KimiK3Loader(ModelLoader):
    model_type = 'kimi_k3'
    # The checkpoint's auto_map registers AutoModel/AutoModelForCausalLM (not
    # AutoModelForImageTextToText); loading must use an Auto class the remote code actually maps.
    model_cls = 'transformers:AutoModelForCausalLM'
    trust_remote_code = True
    architectures = ['KimiK3ForConditionalGeneration']
    template = 'kimi_k3'
    requires = ['transformers>=5', 'tiktoken']
    tags = ['vision']
    is_multimodal = True
    models = [('moonshotai/Kimi-K3', 'moonshotai/Kimi-K3')]

    @property
    def model_arch(self) -> ModelArch:
        # Bare top-level parts on the remote-code class.
        return ModelArch(
            language_model='language_model',
            aligner='mm_projector',
            vision_tower='vision_tower',
        )

    @staticmethod
    def compat_output_recorder():
        """kimi_k3 remote code imports ``OutputRecorder`` from ``transformers.utils.generic``; 5.x moved
        it to ``transformers.utils.output_capturing``. Re-export so the vendored import resolves."""
        import transformers.utils.generic as generic
        if not hasattr(generic, 'OutputRecorder'):
            from transformers.utils.output_capturing import OutputRecorder
            generic.OutputRecorder = OutputRecorder

    @staticmethod
    def compat_tie_weights(config, model_dir):
        """Widen the remote 4.x ``tie_weights`` signature for 5.x post_init (shared base compat)."""
        ModelLoader.compat_tie_weights(config, model_dir)

    def build_config(self, model_dir, **kwargs):
        self.compat_output_recorder()
        config = super().build_config(model_dir, **kwargs)
        self.compat_tie_weights(config, model_dir)
        return config

    def build_model(self, model_dir, config, processor, **kwargs):
        self.compat_output_recorder()
        self.compat_tie_weights(config, model_dir)
        return super().build_model(model_dir, config, processor, **kwargs)

    def build_processor(self, model_dir, config, **kwargs):
        self.compat_output_recorder()
        processor = super().build_processor(model_dir, config, **kwargs)
        _silence_remote_tokenizer_logger(processor)
        return processor

    def process_model(self, model):
        # The remote Learnable2DInterpPosEmbDivided_fixed computes the non-persistent ``time_weight``
        # buffer in __init__ from get_1d_sincos_pos_embed(dim, num_frames); 5.x meta loading leaves it
        # uninitialized, so compat_non_persistent_buffers (run by super().process_model) would raise
        # on the non-finite buffer. Recompute it through the remote initializer first (M31).
        import importlib
        import torch
        for module in model.modules():
            buf = getattr(module, 'time_weight', None)
            if not isinstance(buf, torch.Tensor) or buf.device.type == 'meta' or torch.isfinite(buf).all():
                continue
            remote = importlib.import_module(type(module).__module__)
            fn = getattr(remote, 'get_1d_sincos_pos_embed', None)
            if fn is None or not hasattr(module, 'dim') or not hasattr(module, 'num_frames'):
                continue
            time_weight = torch.from_numpy(fn(module.dim, module.num_frames)).float().unsqueeze(1)
            module.register_buffer('time_weight', time_weight.to(device=buf.device, dtype=buf.dtype), persistent=False)
        return super().process_model(model)


@register_model
class KimiK25Loader(ModelLoader):
    """Kimi-K2.5 on the in-tree transformers class (``Kimi_K25ForConditionalGeneration``,
    transformers>=5.16); both architecture spellings reverse-lookup here. ``config_cls`` is pinned
    to the native config so ``trust_remote_code`` (needed for the remote processor/tokenizer) does
    not drag in the remote modeling's 4.x-era config class. The native model nests the parts under
    ``model.``, which ``model_arch`` and the template's ``_post_encode`` read.
    """

    model_type = 'kimi_k25'
    config_cls = 'transformers.models.kimi_k25:Kimi_K25Config'
    model_cls = 'transformers:Kimi_K25ForConditionalGeneration'
    trust_remote_code = True
    architectures = ['KimiK25ForConditionalGeneration', 'Kimi_K25ForConditionalGeneration']
    template = 'kimi_k25'
    requires = ['transformers>=5.16', 'tiktoken']
    tags = ['vision']
    is_multimodal = True
    models = [
        ('moonshotai/Kimi-K2.5', 'moonshotai/Kimi-K2.5'),
        ('moonshotai/Kimi-K2.6', 'moonshotai/Kimi-K2.6'),
        ('moonshotai/Kimi-K2.7-Code', 'moonshotai/Kimi-K2.7-Code'),
    ]

    @property
    def model_arch(self) -> ModelArch:
        return ModelArch(
            language_model=['model.language_model', 'lm_head'],
            aligner='model.mm_projector',
            vision_tower='model.vision_tower',
        )

    def process_config(self, config):
        # compressed_tensors matches `re:` ignore entries anchored, so root-level `re:vision_tower.*`
        # stops matching under the native `model.` nesting; add the native-namespace equivalents.
        quant_config = getattr(config, 'quantization_config', None)
        if quant_config is None:
            quant_config = getattr(getattr(config, 'text_config', None), 'quantization_config', None)
        ignore = (quant_config or {}).get('ignore') or []
        for part in ('vision_tower', 'mm_projector', 'language_model'):
            pattern = f're:{part}.*'
            if pattern in ignore:
                ignore.append(f're:model\\.{part}.*')
        return config

    def build_processor(self, model_dir, config, **kwargs):
        processor = super().build_processor(model_dir, config, **kwargs)
        _silence_remote_tokenizer_logger(processor)
        return processor
