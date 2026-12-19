# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

from .base import ModelArch, ModelLoader, register_model


class _EagerAttnDefault:
    """Default the attention kernel to ``eager`` (Gemma-3's recommended impl) unless the user picked
    one; ``setdefault`` never overrides an explicit ``--attn_impl``."""

    def build_model(self, model_dir, config, processor, **kwargs):
        kwargs.setdefault('attn_implementation', 'eager')
        return super().build_model(model_dir, config, processor, **kwargs)


@register_model
class GemmaLoader(ModelLoader):
    model_type = 'gemma'
    model_cls = 'transformers:AutoModelForCausalLM'
    architectures = ['GemmaForCausalLM']
    template = 'gemma'
    requires = ['transformers>=4.38']
    models = [
        ('AI-ModelScope/gemma-2b-it', 'google/gemma-2b-it'),
        ('AI-ModelScope/gemma-2b', 'google/gemma-2b'),
        ('AI-ModelScope/gemma-7b', 'google/gemma-7b'),
        ('AI-ModelScope/gemma-7b-it', 'google/gemma-7b-it'),
    ]


@register_model
class Gemma2Loader(ModelLoader):
    model_type = 'gemma2'
    model_cls = 'transformers:AutoModelForCausalLM'
    architectures = ['Gemma2ForCausalLM']
    template = 'gemma'
    requires = ['transformers>=4.42']
    models = [
        ('LLM-Research/gemma-2-2b-it', 'google/gemma-2-2b-it'),
        ('LLM-Research/gemma-2-2b', 'google/gemma-2-2b'),
        ('LLM-Research/gemma-2-9b', 'google/gemma-2-9b'),
        ('LLM-Research/gemma-2-9b-it', 'google/gemma-2-9b-it'),
        ('LLM-Research/gemma-2-27b', 'google/gemma-2-27b'),
        ('LLM-Research/gemma-2-27b-it', 'google/gemma-2-27b-it'),
    ]


@register_model
class Gemma3TextLoader(_EagerAttnDefault, ModelLoader):
    model_type = 'gemma3_text'
    model_cls = 'transformers:AutoModelForCausalLM'
    architectures = ['Gemma3ForCausalLM']
    template = 'gemma3_text'
    requires = ['transformers>=4.49']
    models = [
        ('LLM-Research/gemma-3-1b-pt', 'google/gemma-3-1b-pt'),
        ('LLM-Research/gemma-3-1b-it', 'google/gemma-3-1b-it'),
        ('google/gemma-3-270m', 'google/gemma-3-270m'),
        ('google/gemma-3-270m-it', 'google/gemma-3-270m-it'),
        ('google/medgemma-27b-text-it', 'google/medgemma-27b-text-it'),
    ]


@register_model
class PaligemmaLoader(ModelLoader):
    model_type = 'paligemma'
    model_cls = 'transformers:PaliGemmaForConditionalGeneration'
    architectures = ['PaliGemmaForConditionalGeneration']
    template = 'paligemma'
    requires = ['transformers>=4.41']
    tags = ['vision']
    is_multimodal = True
    models = [
        ('AI-ModelScope/paligemma-3b-pt-224', 'google/paligemma-3b-pt-224'),
        ('AI-ModelScope/paligemma-3b-pt-448', 'google/paligemma-3b-pt-448'),
        ('AI-ModelScope/paligemma-3b-pt-896', 'google/paligemma-3b-pt-896'),
        ('AI-ModelScope/paligemma-3b-mix-224', 'google/paligemma-3b-mix-224'),
        ('AI-ModelScope/paligemma-3b-mix-448', 'google/paligemma-3b-mix-448'),
        ('AI-ModelScope/paligemma2-3b-pt-224', 'google/paligemma2-3b-pt-224'),
        ('AI-ModelScope/paligemma2-3b-pt-448', 'google/paligemma2-3b-pt-448'),
        ('AI-ModelScope/paligemma2-3b-pt-896', 'google/paligemma2-3b-pt-896'),
        ('AI-ModelScope/paligemma2-10b-pt-224', 'google/paligemma2-10b-pt-224'),
        ('AI-ModelScope/paligemma2-10b-pt-448', 'google/paligemma2-10b-pt-448'),
        ('AI-ModelScope/paligemma2-10b-pt-896', 'google/paligemma2-10b-pt-896'),
        ('AI-ModelScope/paligemma2-28b-pt-224', 'google/paligemma2-28b-pt-224'),
        ('AI-ModelScope/paligemma2-28b-pt-448', 'google/paligemma2-28b-pt-448'),
        ('AI-ModelScope/paligemma2-28b-pt-896', 'google/paligemma2-28b-pt-896'),
        ('AI-ModelScope/paligemma2-3b-ft-docci-448', 'google/paligemma2-3b-ft-docci-448'),
        ('AI-ModelScope/paligemma2-10b-ft-docci-448', 'google/paligemma2-10b-ft-docci-448'),
    ]

    @property
    def model_arch(self) -> ModelArch:
        # transformers>=4.52 layout: model.* prefix.
        return ModelArch(
            language_model=['model.language_model', 'lm_head'],
            aligner='model.multi_modal_projector',
            vision_tower='model.vision_tower',
        )


@register_model
class Gemma3VisionLoader(_EagerAttnDefault, ModelLoader):
    model_type = 'gemma3_vision'
    model_cls = 'transformers:Gemma3ForConditionalGeneration'
    architectures = ['Gemma3ForConditionalGeneration']
    template = 'gemma3_vision'
    requires = ['transformers>=4.49']
    tags = ['vision']
    is_multimodal = True
    models = [
        ('LLM-Research/gemma-3-4b-pt', 'google/gemma-3-4b-pt'),
        ('LLM-Research/gemma-3-4b-it', 'google/gemma-3-4b-it'),
        ('LLM-Research/gemma-3-12b-pt', 'google/gemma-3-12b-pt'),
        ('LLM-Research/gemma-3-12b-it', 'google/gemma-3-12b-it'),
        ('LLM-Research/gemma-3-27b-pt', 'google/gemma-3-27b-pt'),
        ('LLM-Research/gemma-3-27b-it', 'google/gemma-3-27b-it'),
        ('google/medgemma-4b-pt', 'google/medgemma-4b-pt'),
        ('google/medgemma-4b-it', 'google/medgemma-4b-it'),
        ('google/medgemma-27b-it', 'google/medgemma-27b-it'),
    ]

    @property
    def model_arch(self) -> ModelArch:
        # transformers>=4.52 layout: model.* prefix.
        return ModelArch(
            language_model=['model.language_model', 'lm_head'],
            aligner='model.multi_modal_projector',
            vision_tower='model.vision_tower',
        )


@register_model
class Gemma3nLoader(ModelLoader):
    """Gemma-3n (vision + audio)."""

    model_type = 'gemma3n'
    model_cls = 'transformers:Gemma3nForConditionalGeneration'
    architectures = ['Gemma3nForConditionalGeneration']
    template = 'gemma3n'
    requires = ['transformers>=4.53.1']
    is_multimodal = True
    tags = ['vision', 'audio']
    models = [
        ('google/gemma-3n-E2B', 'google/gemma-3n-E2B'),
        ('google/gemma-3n-E4B', 'google/gemma-3n-E4B'),
        ('google/gemma-3n-E2B-it', 'google/gemma-3n-E2B-it'),
        ('google/gemma-3n-E4B-it', 'google/gemma-3n-E4B-it'),
    ]

    @property
    def model_arch(self) -> ModelArch:
        return ModelArch(
            language_model=['model.language_model', 'lm_head'],
            aligner=['model.embed_vision', 'model.embed_audio'],
            vision_tower=['model.vision_tower', 'model.audio_tower'],
        )

    def build_model(self, model_dir, config, processor, **kwargs):
        # The vision/audio towers are timm wrappers (sdpa only); transformers 5.x applies a scalar
        # attn_implementation to every sub-config, so FA2 is refused by the timm tower at init. Route
        # per-subconfig via the 5.x dict form: the LLM keeps FA2, vision/audio fall back to sdpa (N35t).
        import transformers
        from packaging.version import Version
        attn = kwargs.get('attn_implementation')
        if Version(transformers.__version__) >= Version('5.0') and attn in ('flash_attention_2', 'flash_attn'):
            kwargs['attn_implementation'] = {'': 'flash_attention_2', 'vision_config': 'sdpa', 'audio_config': 'sdpa'}
        return super().build_model(model_dir, config, processor, **kwargs)


@register_model
class GemmaEmbLoader(ModelLoader):
    """EmbeddingGemma: a ``Gemma3TextModel`` backbone served as a sentence embedder; the pipeline
    construction lives at the model layer (``swift/dev/model/sentence_transformer_model.py``).
    ``Gemma3TextModel`` is distinct from ``gemma3_text``'s ``Gemma3ForCausalLM``, so reverse-lookup
    does not collide."""

    model_type = 'gemma_emb'
    model_cls = 'transformers:Gemma3TextModel'
    architectures = ['Gemma3TextModel']
    template = 'dummy'
    task_type = 'embedding'
    tags = ['embedding']
    model_framework = 'sentence_transformers'
    models = [('google/embeddinggemma-300m', 'google/embeddinggemma-300m')]


@register_model
class Gemma4Loader(ModelLoader):
    """Gemma-4 (vision + audio, MoE). Reverse-lookup owner for ``Gemma4ForConditionalGeneration``;
    base group uses the ``gemma4_nothinking`` (E2B/E4B) template. MoE sparse block:
    ``Gemma4TextExperts``. Shares the ``gemma3n`` module layout."""

    model_type = 'gemma4'
    model_cls = 'transformers:Gemma4ForConditionalGeneration'
    architectures = ['Gemma4ForConditionalGeneration']
    template = 'gemma4_nothinking'
    tags = ['vision', 'audio']
    is_multimodal = True
    is_moe = True

    @property
    def model_arch(self) -> ModelArch:
        return ModelArch(
            language_model=['model.language_model', 'lm_head'],
            aligner=['model.embed_vision', 'model.embed_audio'],
            vision_tower=['model.vision_tower', 'model.audio_tower'],
            moe_block=['Gemma4TextExperts'],
        )

    def build_multimodal_graph_adapter(self, processor, config):
        adapter = super().build_multimodal_graph_adapter(processor, config)
        if adapter is None:
            return None
        # Soft-token schema (no image_grid_thw): placeholder count = num_soft_tokens_per_image,
        # matching Gemma4Processor's <|image|> expansion; the count key itself is not a model input.
        image_processor = processor.image_processor

        def make_dummy():
            from PIL import Image
            dummy = dict(image_processor(images=[Image.new('RGB', (32, 32))], return_tensors='pt'))
            dummy['num_tokens'] = int(dummy.pop('num_soft_tokens_per_image').sum())
            return dummy

        adapter.make_dummy = make_dummy
        return adapter

    models = [
        ('google/gemma-4-E2B', 'google/gemma-4-E2B'),
        ('google/gemma-4-E2B-it', 'google/gemma-4-E2B-it'),
        ('google/gemma-4-E4B', 'google/gemma-4-E4B'),
        ('google/gemma-4-E4B-it', 'google/gemma-4-E4B-it'),
    ]


@register_model
class Gemma4ThinkingLoader(Gemma4Loader):
    """The larger gemma4 checkpoints, which speak the (thinking) ``gemma4`` template."""

    model_type = 'gemma4_thinking'
    architectures = []  # template variant of the gemma4 architecture; owner stays `gemma4`
    template = 'gemma4'
    models = [
        ('google/gemma-4-31B', 'google/gemma-4-31B'),
        ('google/gemma-4-31B-it', 'google/gemma-4-31B-it'),
        ('google/gemma-4-26B-A4B', 'google/gemma-4-26B-A4B'),
        ('google/gemma-4-26B-A4B-it', 'google/gemma-4-26B-A4B-it'),
    ]


@register_model
class Gemma4UnifiedLoader(ModelLoader):
    """Gemma-4 Unified: text+vision variant whose layout drops the separate vision_tower part
    (LLM + embed_vision/embed_audio aligners only). ``Gemma4Unified*`` needs transformers>=5.10.1;
    ``model_cls`` resolves lazily so the absent class costs nothing."""

    model_type = 'gemma4_unified'
    model_cls = 'transformers:Gemma4UnifiedForConditionalGeneration'
    architectures = ['Gemma4UnifiedForConditionalGeneration']
    template = 'gemma4'
    requires = ['transformers>=5.10.1']
    tags = ['vision', 'audio']
    is_multimodal = True

    @property
    def model_arch(self) -> ModelArch:
        return ModelArch(
            language_model=['model.language_model', 'lm_head'],
            aligner=['model.embed_vision', 'model.embed_audio'],
        )

    def build_multimodal_graph_adapter(self, processor, config):
        # No vision keep-alive: Gemma4Unified.forward runs get_image_features only when pixel_values
        # is present, so a text-only batch skips the vision path naturally (frozen aligner is FSDP-
        # ignored). Injecting a dummy would force the vision path and trip transformers'
        # get_image_features return_dict propagation bug (embed_vision gets a non-ModelOutput).
        return None

    models = [
        ('google/gemma-4-12B', 'google/gemma-4-12B'),
        ('google/gemma-4-12B-it', 'google/gemma-4-12B-it'),
    ]


@register_model
class DiffusionGemmaLoader(ModelLoader):
    """DiffusionGemma: block-diffusion generation (encoder LLM + decoder), not autoregressive.
    Needs transformers>=5.11; ``model_cls`` resolves lazily. ``process_model`` clears the AR
    ``prepare_inputs_for_generation`` path and enables the KV cache (``use_cache=True``). No vision
    keep-alive: its forward does not branch on media presence."""

    model_type = 'diffusion_gemma'
    model_cls = 'transformers:DiffusionGemmaForBlockDiffusion'
    architectures = ['DiffusionGemmaForBlockDiffusion']
    template = 'diffusion_gemma'
    requires = ['transformers>=5.11']
    tags = ['vision']
    is_multimodal = True

    @property
    def model_arch(self) -> ModelArch:
        return ModelArch(
            language_model=['model.encoder.language_model', 'model.decoder', 'lm_head'],
            aligner=['model.encoder.embed_vision'],
            vision_tower=['model.encoder.vision_tower'],
        )

    models = [('google/diffusiongemma-26B-A4B-it', 'google/diffusiongemma-26B-A4B-it')]

    def process_model(self, model):
        model = super().process_model(model)
        model.prepare_inputs_for_generation = None
        model.config.use_cache = True
        return model
