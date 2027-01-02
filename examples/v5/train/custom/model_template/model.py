# Copyright (c) ModelScope Contributors. All rights reserved.
# Custom model family + chat template plugin, loaded with --external_plugins. A custom model_type or
# template must register in BOTH the dev registries and the legacy swift.model / swift.template ones.

from swift.dev.model.loader import ModelLoader, register_model
from swift.dev.template import TemplateMeta as DevTemplateMeta
from swift.dev.template import register_template as register_dev_template
from swift.model import Model, ModelGroup, ModelMeta
from swift.model import register_model as register_legacy_model
from swift.template import TemplateMeta, register_template


@register_model(exist_ok=True)
class CustomIMLoader(ModelLoader):
    model_type = 'custom_im'
    model_cls = 'transformers:AutoModelForCausalLM'
    template = 'custom_im'
    models = ['Qwen/Qwen2.5-0.5B-Instruct']


register_legacy_model(
    ModelMeta(
        model_type='custom_im',
        model_groups=[ModelGroup([
            Model('Qwen/Qwen2.5-0.5B-Instruct', 'Qwen/Qwen2.5-0.5B-Instruct'),
        ])],
        template='custom_im',
        architectures=['Qwen2ForCausalLM'],
    ),
    exist_ok=True)

register_template(
    TemplateMeta(
        template_type='custom_im',
        prefix=['<|im_start|>system\n{{SYSTEM}}<|im_end|>\n'],
        prompt=['<|im_start|>user\n{{QUERY}}<|im_end|>\n<|im_start|>assistant\n'],
        chat_sep=['<|im_end|>\n'],
        default_system='You are a helpful assistant.'))

register_dev_template(
    DevTemplateMeta(
        template_type='custom_im',
        prefix=['<|im_start|>system\n{{SYSTEM}}<|im_end|>\n'],
        prompt=['<|im_start|>user\n{{QUERY}}<|im_end|>\n<|im_start|>assistant\n'],
        chat_sep=['<|im_end|>\n'],
        default_system='You are a helpful assistant.'))
