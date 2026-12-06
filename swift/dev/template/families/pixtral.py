# Copyright (c) ModelScope Contributors. All rights reserved.
from typing import Any, Dict, List, Optional

import torch

from ..base import Template
from ..constant import MLLMTemplateType
from ..inputs import StdTemplateInputs
from ..register import TemplateMeta, register_template
from ..utils import findall


class PixtralTemplate(Template):
    image_placeholder = ["[IMG]"]
    placeholder_tokens = ["[IMG]"]

    def _get_system(self, inputs: StdTemplateInputs) -> Optional[str]:
        # rendered inside the last `[INST]` turn by `_preprocess_inputs`
        return None

    def _preprocess_inputs(self, inputs: StdTemplateInputs) -> None:
        super()._preprocess_inputs(inputs)
        if not self.use_chat_template or self.template_backend != "swift":
            return  # raw text and the official renderer keep `inputs.system` untouched
        # the jinja puts the system prompt in the last `[INST]`, only when the last turn is user
        system = inputs.system if inputs.system is not None else self.template_meta.default_system
        if not system:
            return
        inputs.system = None
        last = next((m for m in reversed(inputs.messages) if m.get("content") is not None), None)
        if last is not None and last["role"] == "user" and isinstance(last["content"], str):
            last["content"] = f'{system}\n\n{last["content"]}'

    def _encode(self, inputs: StdTemplateInputs) -> Dict[str, Any]:
        encoded = super()._encode(inputs)
        processor = self.processor
        images = inputs.images
        input_ids = encoded["input_ids"]
        labels = encoded["labels"]
        loss_scale = encoded.get("loss_scale", None)
        idx_list = findall(input_ids, 10)
        if idx_list:
            image_inputs = processor.image_processor(images, patch_size=processor.patch_size, return_tensors="pt")
            encoded["pixel_values"] = image_inputs["pixel_values"].to(dtype=self.model_info.torch_dtype)
            encoded["image_sizes"] = image_sizes = image_inputs["image_sizes"]

            def _get_new_tokens(i):
                height, width = image_sizes[i]
                num_height_tokens = height // processor.patch_size
                num_width_tokens = width // processor.patch_size
                replace_tokens = [processor.image_token * num_width_tokens + processor.image_break_token] * (
                    num_height_tokens - 1
                )
                replace_tokens += [processor.image_token * num_width_tokens + processor.image_end_token]
                # Flatten list
                replace_str = "".join(replace_tokens)
                # The image markers are special tokens in the tokenizer vocab; the HF processor
                # (PixtralProcessor) exposes no ``encode`` on transformers 5.x, so encode via the
                # tokenizer the ProcessorMixin unwraps (each marker maps to a single id).
                img_tokens: List[int] = self.tokenizer.encode(replace_str, add_special_tokens=False)
                return img_tokens

            encoded["input_ids"], encoded["labels"], encoded["loss_scale"] = self._extend_tokens(
                input_ids, labels, loss_scale, idx_list, _get_new_tokens
            )

        return encoded

    def _data_collator_mm_data(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        pixel_values = self.gather_list(batch, "pixel_values")
        image_sizes = self.gather_list(batch, "image_sizes")
        res = super()._data_collator_mm_data(batch)
        if pixel_values:
            res["pixel_values"] = torch.stack(pixel_values)
        if image_sizes:
            res["image_sizes"] = torch.stack(image_sizes)
        return res


register_template(
    TemplateMeta(
        MLLMTemplateType.pixtral,
        # Each chat marker is its own piece, so it is emitted as its token id on a tekken
        # tokenizer, whose text path splits it (``TemplateMeta.wire_tokens``).
        prefix=["<s>"],
        # empty: the system prompt is rendered inside the last `[INST]` turn
        system_prefix=[],
        prompt=["[INST]", "{{QUERY}}", "[/INST]"],
        wire_tokens=("<s>", "</s>", "[INST]", "[/INST]"),
        chat_sep=["</s>"],
        suffix=["</s>"],
        template_cls=PixtralTemplate,
    )
)
