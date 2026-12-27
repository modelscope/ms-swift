# Copyright (c) ModelScope Contributors. All rights reserved.
"""GLM-5.4 (``glm_loop``) v5 loader/config registration and GLM-5.3-identical chat template."""
import pytest
import torch
from types import SimpleNamespace

from swift.dev.builder import build_template
from swift.dev.config import TemplateConfig
from swift.dev.model.loader import LoaderModelInfo, get_model_loader
from swift.dev.model.loader.base import match_model_type
from swift.dev.model.loader.glm import (GlmLoopConfig, GlmLoopLoader, GlmLoopTextConfig, GlmLoopVisionConfig,
                                        _GlmLoopMetaModel)
from swift.dev.template import INFER, TRAIN
from swift.dev.template.families.glm import GLM5_4Template

EXPECTED_SINGLE_TURN = '[gMASK]<sop><|system|>Reasoning Effort: Max<|user|>hi<|assistant|><think>'


class _Tokenizer:
    """A picklable character tokenizer; the native family renderers are not mocked."""

    eos_token = '<eos>'
    eos_token_id = 2
    pad_token_id = 0

    def encode(self, text, **kwargs):
        return [ord(char) + 16 for char in text]

    def __call__(self, text, **kwargs):
        return {'input_ids': self.encode(text)}

    def decode(self, ids, **kwargs):
        return ''.join(self.eos_token if token == self.eos_token_id else chr(token - 16) for token in ids)

    def convert_tokens_to_ids(self, token):
        return {
            '<|endoftext|>': 2,
            '<|user|>': 10,
            '<|assistant|>': 11,
            '<|system|>': 12,
            '<|observation|>': 13,
            '[gMASK]': 20,
            '<sop>': 21,
            '<think>': 22,
            '</think>': 23,
        }.get(token)

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, **kwargs):
        from jinja2 import Template

        text = Template('JINJA|{% for m in messages %}{{ m.role }}={{ m.content }}|{% endfor %}').render(
            messages=messages)
        return self.encode(text) if tokenize else text


def _processor(template='glm5_4'):
    return SimpleNamespace(
        tokenizer=_Tokenizer(),
        model_info=LoaderModelInfo(
            model_type='glm_loop',
            model_dir='/nonexistent/glm-loop-test',
            config=None,
            task_type='causal_lm',
            max_model_len=1024,
            torch_dtype=torch.float32),
        model_meta=SimpleNamespace(model_type='glm_loop', is_multimodal=False, template=template))


def test_glm_loop_loader_and_auto_config_registration():
    from transformers import AutoConfig

    loader = get_model_loader('glm_loop')
    assert loader is GlmLoopLoader
    assert loader.template == 'glm5_4'
    assert loader.mcore_model_type == 'glm_loop'
    assert loader.is_moe is True
    assert loader.architectures == ['GlmLoopForConditionalGeneration']
    assert match_model_type('ZhipuAI/GLM-5.4-BF16') == 'glm_loop'

    if not hasattr(__import__('transformers'), 'GlmLoopForCausalLM'):
        assert GlmLoopLoader.resolve_model_cls() is _GlmLoopMetaModel
    config = GlmLoopConfig()
    meta_model = _GlmLoopMetaModel(config)
    assert meta_model.config is config and meta_model.generation_config is None
    with pytest.raises(NotImplementedError, match='native transformers implementation'):
        meta_model(torch.zeros(1, 2, dtype=torch.long))

    assert AutoConfig.for_model('glm_loop').model_type == 'glm_loop'
    assert AutoConfig.for_model('glm_loop_text').model_type == 'glm_loop_text'
    assert AutoConfig.for_model('glm_loop_vision').model_type == 'glm_loop_vision'


def test_glm_loop_config_matches_reference_architecture():
    text = GlmLoopTextConfig()
    assert (text.num_hidden_layers, text.loop_prelude_layers, text.loop_layers, text.loop_cycles,
            text.loop_coda_layers) == (78, 26, 28, 2, 24)
    assert text.mlp_layer_types == ['dense'] * 3 + ['sparse'] * 75
    assert text.first_k_dense_replace == 3
    assert text.indexer_types == ['full' if i < 3 or i % 4 == 2 else 'shared' for i in range(78)]
    assert text.qk_head_dim == text.qk_nope_head_dim + text.qk_rope_head_dim == 256
    assert text.head_dim == 64

    config = GlmLoopConfig(
        text_config={
            'num_hidden_layers': 6,
            'loop_prelude_layers': 2,
            'loop_layers': 2,
            'loop_cycles': 2,
            'loop_coda_layers': 2,
            'first_k_dense_replace': 2,
        },
        vision_config={
            'model_type': 'glm_loop_vision',
            'swiglu_limit': 7.0,
            'hidden_size': 32
        })
    assert config.text_config.mlp_layer_types == ['dense', 'dense', 'sparse', 'sparse', 'sparse', 'sparse']
    assert config.text_config.indexer_types == ['full' if i < 3 or i % 4 == 2 else 'shared' for i in range(6)]
    assert config.hidden_size == GlmLoopTextConfig().hidden_size  # top-level delegates to text_config
    assert isinstance(config.vision_config, GlmLoopVisionConfig)
    assert config.vision_config.hidden_size == 32 and not hasattr(config.vision_config, 'swiglu_limit')

    from_pattern = GlmLoopTextConfig(
        num_hidden_layers=6,
        loop_prelude_layers=2,
        loop_layers=2,
        loop_coda_layers=2,
        first_k_dense_replace=2,
        index_topk_pattern='FFSFFS')
    assert from_pattern.indexer_types == ['full', 'full', 'shared', 'full', 'full', 'shared']
    from_freq = GlmLoopTextConfig(
        num_hidden_layers=6,
        loop_prelude_layers=2,
        loop_layers=2,
        loop_coda_layers=2,
        first_k_dense_replace=2,
        index_topk_freq=2,
        index_skip_topk_offset=2)
    assert from_freq.indexer_types == ['full' if max(i - 1, 0) % 2 == 0 else 'shared' for i in range(6)]


def test_glm_loop_config_guards():
    tiny = dict(num_hidden_layers=6, loop_prelude_layers=2, loop_layers=2, loop_coda_layers=2, first_k_dense_replace=2)
    with pytest.raises(ValueError, match='Loop regions must add up'):
        GlmLoopTextConfig(**{**tiny, 'num_hidden_layers': 8})
    with pytest.raises(ValueError, match='first Loop attention layer requires a full indexer'):
        GlmLoopTextConfig(**tiny, indexer_types=['shared'] * 6)
    with pytest.raises(ValueError, match='dense prefix'):
        GlmLoopTextConfig(**tiny, mlp_layer_types=['sparse'] * 6)
    with pytest.raises(ValueError, match='mrope_section'):
        GlmLoopTextConfig(rope_parameters={'rope_type': 'default', 'mrope_section': [8, 8, 8]})
    with pytest.raises(ValueError, match='interleaved MRoPE'):
        GlmLoopTextConfig(rope_interleave=False)


def test_glm5_4_template_renders_like_glm5_3():
    processor = _processor()
    template = build_template(TemplateConfig(template='glm5_4', max_length=256), processor)
    assert isinstance(template, GLM5_4Template)
    assert template.template_meta.force_thinking is True
    assert template.template_meta.agent_template == 'glm5_1'
    assert template.support_padding_free is True

    # Text-only prompts must stay byte-identical to GLM-5.3 (the official GLM-5.4 jinja only changed
    # multimodal content emission).
    messages = [{'role': 'user', 'content': 'hi'}]
    encoded = template.encode({'messages': messages}, intent=INFER)
    assert template.safe_decode(encoded['input_ids']) == EXPECTED_SINGLE_TURN

    glm5_3 = build_template(TemplateConfig(template='glm5_3', max_length=256), processor)
    train_messages = messages + [{'role': 'assistant', 'content': 'hello'}, {'role': 'user', 'content': 'bye'}]
    assert template.encode({'messages': train_messages}, intent=INFER) == glm5_3.encode({'messages': train_messages},
                                                                                        intent=INFER)
    train_messages.append({'role': 'assistant', 'content': 'bye'})
    assert template.encode({'messages': train_messages}, intent=TRAIN) == glm5_3.encode({'messages': train_messages},
                                                                                        intent=TRAIN)
