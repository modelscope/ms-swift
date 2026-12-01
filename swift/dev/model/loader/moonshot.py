# Copyright (c) ModelScope Contributors. All rights reserved.
"""Loaders for the Moonshot Kimi multimodal families (from ``swift/model/models/moonshot.py``).

``kimi_k3``: remote-code ``KimiK3ForConditionalGeneration`` (no in-tree class on transformers 5.5)
loaded via ``AutoModelForImageTextToText`` + the ``trust_remote_code`` flag. Its sole legacy seam is
silencing a chatty remote-code tokenizer logger, which fits ``build_processor``.

``kimi_k25``: the legacy ``transformers>=4.57.1,<5.0.0`` pin targeted the checkpoint's remote-code
modeling. transformers 5.16 ships the family in-tree (``Kimi_K25ForConditionalGeneration``), so the
config/model resolve to the native classes while the processor/tokenizer stay remote code
(``KimiK25Processor`` / ``TikTokenTokenizer`` -- measured loading cleanly on 5.16.1, and the remote
image processor still emits the ``grid_thws`` key the template collates).

Not migrated here (see MODEL_MIGRATION.md):
  * ``kimi_vl`` -- pinned ``transformers<4.49`` (dead on dev's 5.5); its loader also deletes
    ``_supports_sdpa`` off the dynamic class and applies ``patch_get_input_embeddings``, the latter
    obsolete per PATCH_INVENTORY.
"""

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
    model_type = "kimi_k3"
    model_cls = "transformers:AutoModelForImageTextToText"
    trust_remote_code = True
    architectures = ["KimiK3ForConditionalGeneration"]
    template = "kimi_k3"
    requires = ["transformers>=5", "tiktoken"]
    tags = ["vision"]
    is_multimodal = True
    models = [("moonshotai/Kimi-K3", "moonshotai/Kimi-K3")]

    @property
    def model_arch(self) -> ModelArch:
        # legacy `ModelArch.kimi_k25` layout: bare top-level parts on the remote-code class.
        return ModelArch(
            language_model="language_model",
            aligner="mm_projector",
            vision_tower="vision_tower",
        )

    def build_processor(self, model_dir, config, **kwargs):
        processor = super().build_processor(model_dir, config, **kwargs)
        _silence_remote_tokenizer_logger(processor)
        return processor


@register_model
class KimiK25Loader(ModelLoader):
    """Kimi-K2.5 on the in-tree transformers class (``Kimi_K25ForConditionalGeneration``,
    transformers>=5.16). The checkpoint's ``architectures`` still names the remote-code class
    (``KimiK25ForConditionalGeneration``); both spellings reverse-lookup here. ``config_cls`` is
    pinned to the native config so ``trust_remote_code`` (needed for the remote processor/tokenizer)
    does not drag in the remote modeling's 4.x-era config class. The native model nests the parts
    under ``model.`` (``model.language_model`` / ``model.vision_tower`` / ``model.mm_projector``),
    which is what ``model_arch`` and the template's ``_post_encode`` read.
    """

    model_type = "kimi_k25"
    config_cls = "transformers.models.kimi_k25:Kimi_K25Config"
    model_cls = "transformers:Kimi_K25ForConditionalGeneration"
    trust_remote_code = True
    architectures = ["KimiK25ForConditionalGeneration", "Kimi_K25ForConditionalGeneration"]
    template = "kimi_k25"
    requires = ["transformers>=5.16", "tiktoken"]
    tags = ["vision"]
    is_multimodal = True
    models = [("moonshotai/Kimi-K2.5", "moonshotai/Kimi-K2.5")]

    @property
    def model_arch(self) -> ModelArch:
        return ModelArch(
            language_model=["model.language_model", "lm_head"],
            aligner="model.mm_projector",
            vision_tower="model.vision_tower",
        )

    def process_config(self, config):
        # The checkpoint's quantization ignore list is written for the remote-code layout, where the
        # parts sit at the root. compressed_tensors matches `re:` entries with re.match (anchored),
        # so `re:vision_tower.*` / `re:mm_projector.*` stop matching once the native class nests them
        # under `model.` -- the vision tower then gets group-quantized and its 4304-wide projection
        # fails the group_size=32 divisibility check. Express the same exclusions in the native
        # namespace; entries already starting with `.*` match at any depth and are left alone.
        quant_config = getattr(config, "quantization_config", None)
        if quant_config is None:
            quant_config = getattr(getattr(config, "text_config", None), "quantization_config", None)
        ignore = (quant_config or {}).get("ignore") or []
        for part in ("vision_tower", "mm_projector", "language_model"):
            pattern = f"re:{part}.*"
            if pattern in ignore:
                ignore.append(f"re:model\\.{part}.*")
        return config

    def build_processor(self, model_dir, config, **kwargs):
        processor = super().build_processor(model_dir, config, **kwargs)
        _silence_remote_tokenizer_logger(processor)
        return processor
