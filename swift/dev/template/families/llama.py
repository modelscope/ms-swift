# Copyright (c) ModelScope Contributors. All rights reserved.

import datetime as dt
import torch
import torch.nn as nn
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional

from ..base import Template
from ..constant import LLMTemplateType, MLLMTemplateType
from ..inputs import StdTemplateInputs
from ..media import load_batch
from ..register import TemplateMeta, register_template
from ..runtime import get_env_args
from ..utils import Context, Prompt, Word, findall

# ref: https://github.com/facebookresearch/llama/blob/main/llama/generation.py
LLAMA_DEFAULT_SYSTEM = (
    'You are a helpful, respectful and honest assistant. '
    'Always answer as helpfully as possible, while being safe. '
    'Your answers should not include any harmful, unethical, racist, sexist, toxic, dangerous, or illegal content. '
    'Please ensure that your responses are socially unbiased and positive in nature.\n\n'
    'If a question does not make any sense, or is not factually coherent, '
    'explain why instead of answering something not correct. '
    "If you don't know the answer to a question, please don't share false information.")

register_template(
    TemplateMeta(
        LLMTemplateType.llama,
        ['<s>[INST] '],
        ['{{QUERY}} [/INST]'],
        ['</s><s>[INST] '],
        ['</s> '],
        system_prefix=['<s>[INST] <<SYS>>\n{{SYSTEM}}\n<</SYS>>\n\n'],
    ))


@dataclass
class Llama3TemplateMeta(TemplateMeta):
    prefix: Prompt = field(default_factory=lambda: ['<|begin_of_text|>'])
    prompt: Prompt = field(default_factory=lambda: ['<|start_header_id|>user<|end_header_id|>\n\n{{QUERY}}<|eot_id|>'])
    response_opener: Optional[Prompt] = field(
        default_factory=lambda: ['<|start_header_id|>assistant<|end_header_id|>\n\n'])
    chat_sep: Optional[Prompt] = field(default_factory=lambda: ['<|eot_id|>'])
    suffix: Prompt = field(default_factory=lambda: ['<|eot_id|>'])
    system_prefix: Optional[Prompt] = field(
        default_factory=lambda: ['<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{{SYSTEM}}<|eot_id|>'])
    agent_template: str = 'llama3'


register_template(Llama3TemplateMeta(LLMTemplateType.llama3))


@dataclass
class Llama3_2TemplateMeta(Llama3TemplateMeta):
    # the text jinja hardcodes this date while the mllama processor one takes transformers'
    # default (today, '%d %b %Y'); keep the two apart so each render matches its own jinja
    date_string: str = field(default_factory=lambda: get_env_args('today_date', str, '26 Jul 2024'))


@dataclass
class Llama3_2VisionTemplateMeta(Llama3_2TemplateMeta):
    date_string: str = field(default_factory=lambda: get_env_args('today_date', str,
                                                                  dt.date.today().strftime('%d %b %Y')))


class Llama3_2Template(Template):
    """The date block belongs to the system content, not the static prefix.

    The official jinja orders the system block 'Environment: ipython' (tools only) -> date block
    -> system message. Baking the date into the prefix would force the agent's Environment line
    after it; _get_system composes the pieces in the jinja's order instead.
    """

    def _get_system(self, inputs: StdTemplateInputs) -> Optional[str]:
        system = super()._get_system(inputs)
        date_prompt = f'Cutting Knowledge Date: December 2023\nToday Date: {self.template_meta.date_string}'
        if inputs.tools and system.startswith('Environment: ipython\n'):
            env, rest = system.split('\n', 1)
            return env + '\n' + date_prompt + '\n\n' + rest
        return date_prompt + '\n\n' + (system or '')


register_template(Llama3_2TemplateMeta(LLMTemplateType.llama3_2, template_cls=Llama3_2Template))


class Llama3_2VisionTemplate(Llama3_2Template):

    def replace_tag(self, media_type: Literal['image', 'video', 'audio'], index: int,
                    inputs: StdTemplateInputs) -> List[Context]:
        assert media_type == 'image'
        return ['<|image|>']

    def _encode(self, inputs: StdTemplateInputs) -> Dict[str, Any]:
        from transformers.models.mllama.processing_mllama import (convert_sparse_cross_attention_mask_to_dense,
                                                                  get_cross_attention_token_mask)

        encoded = super()._encode(inputs)
        images = inputs.images
        if images:
            input_ids = encoded['input_ids']
            processor = self.processor
            image_features = processor.image_processor(images, return_tensors='pt')
            num_tiles = image_features.pop('num_tiles')
            encoded.update(image_features)

            cross_attention_token_mask = [get_cross_attention_token_mask(input_ids, processor.image_token_id)]
            cross_attention_mask = convert_sparse_cross_attention_mask_to_dense(
                cross_attention_token_mask,
                num_tiles=num_tiles,
                max_num_tiles=processor.image_processor.max_image_tiles,
                length=len(input_ids),
            )
            encoded['cross_attention_mask'] = torch.tensor(cross_attention_mask)

        return encoded

    def _data_collator_mm_data(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        res = super()._data_collator_mm_data(batch)
        for key in ['aspect_ratio_ids', 'aspect_ratio_mask']:
            value = [row.pop(key) for row in batch if row.get(key) is not None]
            if value:
                res[key] = torch.concat(value)
        cross_attention_mask = [
            row.pop('cross_attention_mask')[0] for row in batch if row.get('cross_attention_mask') is not None
        ]
        if cross_attention_mask:
            res['cross_attention_mask'] = self._pad_sequence(cross_attention_mask, 0)
        return res


register_template(Llama3_2VisionTemplateMeta(MLLMTemplateType.llama3_2_vision, template_cls=Llama3_2VisionTemplate))


class Llama4Template(Template):
    placeholder_tokens = ['<|patch|>']

    def replace_tag(self, media_type: Literal['image', 'video', 'audio'], index: int,
                    inputs: StdTemplateInputs) -> List[Context]:
        assert media_type == 'image'
        if self.mode == 'vllm':
            return ['<|image|>']
        return [[-100]]

    def _encode(self, inputs: StdTemplateInputs) -> Dict[str, Any]:
        encoded = super()._encode(inputs)
        images = inputs.images
        if images:
            split_token = self._tokenize('\n')
            input_ids, labels = encoded['input_ids'], encoded['labels']
            loss_scale = encoded['loss_scale']
            idx_list = findall(input_ids, -100)
            media_inputs = self.processor(
                text='\n'.join(['<|image|>'] * len(idx_list)),
                images=images,
                add_special_tokens=False,
                return_tensors='pt',
            )
            splited_tokens = self._split_list(media_inputs['input_ids'][0].tolist(), split_token)

            encoded['input_ids'], encoded['labels'], encoded['loss_scale'] = self._extend_tokens(
                input_ids, labels, loss_scale, idx_list, lambda i: splited_tokens[i])
            encoded['pixel_values'] = media_inputs['pixel_values']
        return encoded


@dataclass
class Llama4TemplateMeta(TemplateMeta):
    prefix: Prompt = field(default_factory=lambda: ['<|begin_of_text|>'])
    # the user block closes with <|eot|>: the jinja writes the assistant header once, right before
    # the response, so consecutive user messages render back to back
    prompt: Prompt = field(default_factory=lambda: ['<|header_start|>user<|header_end|>\n\n{{QUERY}}<|eot|>'])
    response_opener: Optional[Prompt] = field(default_factory=lambda: ['<|header_start|>assistant<|header_end|>\n\n'])
    chat_sep: Optional[Prompt] = field(default_factory=lambda: ['<|eot|>'])
    suffix: Prompt = field(default_factory=lambda: ['<|eot|>'])
    stop_words: List[Word] = field(default_factory=lambda: ['<|end_of_text|>', '<|eom|>'])
    system_prefix: Optional[Prompt] = field(
        default_factory=lambda: ['<|begin_of_text|><|header_start|>system<|header_end|>\n\n{{SYSTEM}}<|eot|>'])
    agent_template: str = 'llama4'


register_template(Llama4TemplateMeta(MLLMTemplateType.llama4, template_cls=Llama4Template))

# the official Reflection tokenizer template renders no default system
register_template(Llama3TemplateMeta(LLMTemplateType.reflection))


class Llama3_1OmniTemplate(Template):
    skip_prompt = False
    audio_placeholder = [[-200]]

    def _encode(self, inputs: StdTemplateInputs) -> Dict[str, Any]:
        import whisper

        encoded = super()._encode(inputs)
        audios = inputs.audios
        if audios:
            audios = load_batch(audios, whisper.load_audio)
            n_mels = get_env_args('n_mels', int, 128)
            for i, audio in enumerate(audios):
                audio = whisper.pad_or_trim(audio)
                audios[i] = whisper.log_mel_spectrogram(audio, n_mels=n_mels).permute(1, 0)
            audios = torch.stack(audios)
            encoded.update({'speech': audios, 'speech_lengths': torch.tensor([[audios.shape[1]]])})

        return encoded

    def _post_encode(self, model: nn.Module, inputs: Dict[str, Any]) -> Dict[str, Any]:
        speech = inputs.get('speech')
        input_ids = inputs['input_ids']
        labels = inputs.get('labels')
        if speech is not None:
            speech_lengths = inputs['speech_lengths']
            speech = speech.to(model.dtype)
            inputs_embeds, labels = model.prepare_inputs_labels_for_speech_and_text(input_ids, None, None, None, labels,
                                                                                    speech, speech_lengths)[4:]
        else:
            inputs_embeds = model.get_model().embed_tokens(input_ids)
        res = {'inputs_embeds': inputs_embeds}
        if labels is not None:
            res['labels'] = labels[0]
        return res


register_template(
    Llama3TemplateMeta(
        MLLMTemplateType.llama3_1_omni,
        default_system=('You are a helpful language and speech assistant. '
                        'You are able to understand the speech content that the user provides, '
                        'and assist the user with a variety of tasks using natural language.'),
        template_cls=Llama3_1OmniTemplate,
    ))
