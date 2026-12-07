# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

from swift.dev.patch import TransformersIgnoreCheckImportsPatch
from twinkle.patch import apply_context
from .base import ModelArch, ModelLoader, register_model


@register_model
class Idefics3Loader(ModelLoader):
    model_type = "idefics3"
    model_cls = "transformers:AutoModelForVision2Seq"
    architectures = ["Idefics3ForConditionalGeneration"]
    template = "idefics3"
    requires = ["transformers>=4.45"]
    tags = ["vision"]
    is_multimodal = True
    models = [("AI-ModelScope/Idefics3-8B-Llama3", "HuggingFaceM4/Idefics3-8B-Llama3")]

    @property
    def model_arch(self) -> ModelArch:
        return ModelArch(
            language_model="model.text_model",
            aligner="model.connector",
            vision_tower="model.vision_model",
        )


@register_model
class PixtralLoader(ModelLoader):
    model_type = "pixtral"
    model_cls = "transformers:LlavaForConditionalGeneration"
    architectures = ["LlavaForConditionalGeneration"]
    template = "pixtral"
    requires = ["transformers>=4.45"]
    tags = ["vision"]
    is_multimodal = True
    models = [("AI-ModelScope/pixtral-12b", "mistral-community/pixtral-12b")]

    @property
    def model_arch(self) -> ModelArch:
        # transformers>=4.52 layout: model.* prefix.
        return ModelArch(
            language_model=["model.language_model", "lm_head"],
            aligner="model.multi_modal_projector",
            vision_tower="model.vision_tower",
        )


@register_model
class KeyeVLLoader(ModelLoader):
    """Keye-VL: remote-code ``KeyeForConditionalGeneration``."""

    model_type = "keye_vl"
    model_cls = "transformers:AutoModelForCausalLM"
    trust_remote_code = True
    architectures = ["KeyeForConditionalGeneration"]
    template = "keye_vl"
    requires = ["keye_vl_utils"]
    tags = ["vision"]
    is_multimodal = True
    models = [("Kwai-Keye/Keye-VL-8B-Preview", "Kwai-Keye/Keye-VL-8B-Preview")]

    @property
    def model_arch(self) -> ModelArch:
        return ModelArch(language_model=["model", "lm_head"], aligner="mlp_AR", vision_tower="visual")


@register_model
class MolmoLoader(ModelLoader):
    """Molmo: remote-code ``MolmoForCausalLM``."""

    model_type = "molmo"
    model_cls = "transformers:AutoModelForCausalLM"
    trust_remote_code = True
    architectures = ["MolmoForCausalLM"]
    template = "molmo"
    requires = ["transformers>=4.45"]
    tags = ["vision"]
    is_multimodal = True
    models = [
        ("LLM-Research/Molmo-7B-O-0924", "allenai/Molmo-7B-O-0924"),
        ("LLM-Research/Molmo-7B-D-0924", "allenai/Molmo-7B-D-0924"),
        ("LLM-Research/Molmo-72B-0924", "allenai/Molmo-72B-0924"),
    ]

    @property
    def model_arch(self) -> ModelArch:
        return ModelArch(
            language_model="model.transformer",
            aligner="model.vision_backbone.image_projector",
            vision_tower="model.vision_backbone",
        )


@register_model
class Molmo2Loader(MolmoLoader):
    """Molmo2 shares the molmo ``model_arch`` but loads via AutoModelForImageTextToText."""

    model_type = "molmo2"
    model_cls = "transformers:AutoModelForImageTextToText"
    architectures = ["Molmo2ForConditionalGeneration"]
    template = "molmo2"
    requires = ["transformers>=4.57.1,<5", "decord"]
    tags = ["vision", "video"]
    models = [
        ("allenai/Molmo2-4B", "allenai/Molmo2-4B"),
        ("allenai/Molmo2-8B", "allenai/Molmo2-8B"),
        ("allenai/Molmo2-O-7B", "allenai/Molmo2-O-7B"),
    ]


@register_model
class FlorenceLoader(ModelLoader):
    """Florence-2: remote-code ``Florence2ForConditionalGeneration``, a wrapper whose real decoder is
    ``language_model`` (a BART-style seq2seq), so ``process_model`` proxies forward/generate there.

    Required fixups: ``ignore_check_imports`` around the load (the checkpoint declares imports,
    flash-attn among them, that the dependency check would otherwise refuse);
    ``config.vision_config.model_type='davit'`` (the shipped config leaves it unset, breaking
    merge-lora re-instantiation); and ``vision_tower.enable_checkpoint=True`` (the DaViT tower's own
    gradient-checkpointing switch, which the generic ``gradient_checkpointing_enable`` does not reach).
    """

    model_type = "florence"
    model_cls = "transformers:AutoModelForCausalLM"
    trust_remote_code = True
    architectures = ["Florence2ForConditionalGeneration"]
    template = "florence"
    tags = ["vision"]
    is_multimodal = True
    models = [
        ("AI-ModelScope/Florence-2-base-ft", "microsoft/Florence-2-base-ft"),
        ("AI-ModelScope/Florence-2-base", "microsoft/Florence-2-base"),
        ("AI-ModelScope/Florence-2-large", "microsoft/Florence-2-large"),
        ("AI-ModelScope/Florence-2-large-ft", "microsoft/Florence-2-large-ft"),
    ]

    @property
    def model_arch(self) -> ModelArch:
        # No aligner partition declared.
        return ModelArch(language_model=["language_model"], vision_tower=["vision_tower"])

    def process_config(self, config):
        config.vision_config.model_type = "davit"  # fix merge-lora
        return config

    def build_model(self, model_dir: str, config, processor, **kwargs):
        with apply_context(None, TransformersIgnoreCheckImportsPatch()):
            return super().build_model(model_dir, config, processor, **kwargs)

    def process_model(self, model):
        model.vision_tower.enable_checkpoint = True
        self.delegate_to_submodel(model, "language_model", ["generate", "forward"])
        return model


@register_model
class MolmoELoader(MolmoLoader):
    """MolmoE-1B: the MoE sibling of Molmo; its remote-code class is ``OLMoForCausalLM``, so it owns
    that architecture name for reverse-lookup. Shares the ``molmo`` template and module layout.

    Two required fixups: fp32 weights (the checkpoint is numerically unstable in bf16/fp16; injected
    via ``setdefault`` so an explicit ``--torch_dtype`` wins), and a ``config.to_dict`` repair --
    ``vision_backbone`` is a plain object rather than a nested config, so stock ``to_dict()`` omits
    it and save/serialize round-trips lose the vision settings.
    """

    model_type = "molmoe"
    architectures = ["OLMoForCausalLM"]
    template = "molmo"
    requires = ["transformers>=4.45"]
    tags = ["vision"]
    is_moe = True
    models = [("LLM-Research/MolmoE-1B-0924", "allenai/MolmoE-1B-0924")]

    def build_model(self, model_dir: str, config, processor, **kwargs):
        import torch

        kwargs.setdefault("dtype", torch.float32)
        return super().build_model(model_dir, config, processor, **kwargs)

    def process_model(self, model):
        from types import MethodType

        config = model.config
        if hasattr(config, "_to_dict"):
            return model

        def to_dict(self, *args, **kwargs):
            res = self._to_dict(*args, **kwargs)
            res["vision_backbone"] = self.vision_backbone.__dict__
            res.pop("to_dict", None)
            res.pop("_to_dict", None)
            return res

        config._to_dict = config.to_dict
        config.to_dict = MethodType(to_dict, config)
        return model


@register_model
class DotsOCRLoader(ModelLoader):
    """dots.ocr: remote-code ``DotsOCRForCausalLM``."""

    model_type = "dots_ocr"
    model_cls = "transformers:AutoModelForCausalLM"
    trust_remote_code = True
    architectures = ["DotsOCRForCausalLM"]
    template = "dots_ocr"
    requires = ["transformers>=4.51.0"]
    is_multimodal = True
    tags = ["vision"]
    models = [("rednote-hilab/dots.ocr", "rednote-hilab/dots.ocr")]

    @property
    def model_arch(self) -> ModelArch:
        return ModelArch(language_model="model")


@register_model
class MegrezOmniLoader(ModelLoader):
    """Megrez-3B-Omni: remote-code ``MegrezO``, a thin wrapper whose real language model hangs off
    ``model.llm``; ``process_model`` proxies forward/generate/get_input_embeddings there.

    Megrez builds its processor *from the loaded model* (``model._get_or_init_processor()``), the
    reverse of the usual config->processor->model order, so ``build_processor`` instantiates the
    model to obtain its processor.
    """

    model_type = "megrez_omni"
    model_cls = "transformers:AutoModel"
    trust_remote_code = True
    architectures = ["MegrezO"]
    template = "megrez_omni"
    tags = ["vision", "audio"]
    is_multimodal = True
    models = [("InfiniAI/Megrez-3B-Omni", "Infinigence/Megrez-3B-Omni")]

    @property
    def model_arch(self) -> ModelArch:
        return ModelArch(language_model=["llm"], vision_tower=["vision", "audio"])

    def build_processor(self, model_dir: str, config, **kwargs):
        kwargs.setdefault("trust_remote_code", True)
        from transformers import AutoModel

        model = AutoModel.from_pretrained(model_dir, config=config, **kwargs)
        return model._get_or_init_processor()

    def process_model(self, model):
        self.delegate_to_submodel(model, "llm")
        return model


@register_model
class JinaRerankerM0Loader(ModelLoader):
    """jina-reranker-m0: a multimodal reranker; remote-code, loaded via ``AutoModel`` +
    trust_remote_code so the checkpoint's own head is used.

    ``process_model`` wraps ``forward`` to emit a ``SequenceClassifierOutputWithPast`` whose logits
    are the scalar score minus a fixed ``logit_bias`` (2.65), and installs the ``padding_free_fn``
    the packed path calls to score the last non-pad token.
    """

    model_type = "jina_reranker_m0"
    model_cls = "transformers:AutoModel"
    trust_remote_code = True
    architectures = ["JinaRerankerM0ForConditionalGeneration"]
    template = "jina_reranker_m0"
    task_type = "reranker"
    tags = ["vision", "reranker"]
    is_multimodal = True
    models = [("JinaAI/jina-reranker-m0", "jinaai/jina-reranker-m0")]

    @property
    def model_arch(self) -> ModelArch:
        return ModelArch(
            language_model=["model.language_model", "lm_head"],
            aligner=["model.visual.merger"],
            vision_tower=["model.visual"],
        )

    def process_model(self, model):
        from types import MethodType

        from transformers.modeling_outputs import SequenceClassifierOutputWithPast

        if hasattr(model, "_forward_origin"):
            return model
        model._forward_origin = model.forward
        model.logit_bias = 2.65

        def forward(
            self,
            input_ids=None,
            attention_mask=None,
            position_ids=None,
            inputs_embeds=None,
            pixel_values=None,
            image_grid_thw=None,
            video_grid_thw=None,
            output_attentions=None,
            output_hidden_states=None,
            return_dict=None,
            **kwargs,
        ):
            kwargs.pop("labels", None)  # ranking models have no LM labels
            if return_dict is None:
                return_dict = True
            out = self._forward_origin(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                inputs_embeds=inputs_embeds,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
                **kwargs,
            )
            logits = out.unsqueeze(-1) - self.logit_bias
            if not return_dict:
                return (logits,)
            return SequenceClassifierOutputWithPast(logits=logits)

        model.forward = MethodType(forward, model)

        def padding_free_fn(self, output, kwargs, padding_side):
            return_dict = kwargs.get("return_dict", None)
            output.logits = output["last_hidden_state"][:, -1]
            logits = self.score(output.logits) - self.logit_bias
            if not return_dict:
                return (logits,)
            return SequenceClassifierOutputWithPast(logits=logits)

        model.padding_free_fn = MethodType(padding_free_fn, model)
        return model
