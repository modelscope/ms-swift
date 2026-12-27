# Copyright (c) ModelScope Contributors. All rights reserved.
"""GLM-5.4 (``glm_loop``) v4 model registration, config validation, and GLM-5.3-identical template."""
import pytest
from types import SimpleNamespace

from swift.model import MODEL_MAPPING
from swift.model.models.glm import (GlmLoopConfig, GlmLoopLoader, GlmLoopTextConfig, GlmLoopVisionConfig,
                                    _GlmLoopMetaModel)
from swift.template import TemplateInputs, get_template
from swift.template.templates.glm import GLM5_4Template

EXPECTED_TRAIN = ('[gMASK]<sop><|system|>Reasoning Effort: Max<|user|>hi<|assistant|><think></think>hello'
                  '<|user|>')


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


def _processor():
    return SimpleNamespace(
        tokenizer=_Tokenizer(),
        model_info=SimpleNamespace(
            model_type='glm_loop',
            model_dir='/nonexistent/glm-loop-test',
            config=None,
            task_type='causal_lm',
            max_model_len=1024),
        model_meta=SimpleNamespace(model_type='glm_loop', template='glm5_4', is_multimodal=False))


def test_glm_loop_model_meta_and_loader():
    meta = MODEL_MAPPING['glm_loop']
    assert meta.template == 'glm5_4'
    assert meta.mcore_model_type == 'glm_loop'
    assert meta.architectures == ['GlmLoopForConditionalGeneration']
    group = meta.get_matched_model_group('glm-5.4-bf16')
    assert group is not None
    assert [model.ms_model_id for model in group.models] == ['ZhipuAI/GLM-5.4', 'ZhipuAI/GLM-5.4-BF16']

    config = GlmLoopConfig()
    loader = object.__new__(GlmLoopLoader)
    loader.return_dummy_model = True
    model = loader.get_model('/nonexistent', config, None, {})
    assert isinstance(model, _GlmLoopMetaModel) and model.config is config
    loader.return_dummy_model = False
    with pytest.raises(NotImplementedError, match='Megatron backend'):
        loader.get_model('/nonexistent', config, None, {})


def test_glm_loop_config_parses_composite_and_validates():
    text = GlmLoopTextConfig()
    assert (text.num_hidden_layers, text.loop_prelude_layers, text.loop_layers, text.loop_cycles,
            text.loop_coda_layers) == (78, 26, 28, 2, 24)
    assert text.mlp_layer_types == ['dense'] * 3 + ['sparse'] * 75
    assert text.indexer_types == ['full' if i < 3 or i % 4 == 2 else 'shared' for i in range(78)]
    assert text.qk_head_dim == 256 and text.head_dim == 64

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
    assert config.hidden_size == text.hidden_size  # top-level delegates to text_config
    assert isinstance(config.vision_config, GlmLoopVisionConfig)
    assert config.vision_config.hidden_size == 32 and not hasattr(config.vision_config, 'swiglu_limit')

    from transformers import AutoConfig

    assert AutoConfig.for_model('glm_loop').model_type == 'glm_loop'
    assert AutoConfig.for_model('glm_loop_text').model_type == 'glm_loop_text'
    assert AutoConfig.for_model('glm_loop_vision').model_type == 'glm_loop_vision'

    tiny = dict(num_hidden_layers=6, loop_prelude_layers=2, loop_layers=2, loop_coda_layers=2, first_k_dense_replace=2)
    with pytest.raises(ValueError, match='Loop regions must add up'):
        GlmLoopTextConfig(**{**tiny, 'num_hidden_layers': 8})
    with pytest.raises(ValueError, match='first Loop attention layer requires a full indexer'):
        GlmLoopTextConfig(**tiny, indexer_types=['shared'] * 6)
    with pytest.raises(ValueError, match='mrope_section'):
        GlmLoopTextConfig(rope_parameters={'rope_type': 'default', 'mrope_section': [8, 8, 8]})


def test_glm5_4_template_matches_glm5_3_and_auto_resolves():
    processor = _processor()
    template = get_template(processor, max_length=256)
    assert isinstance(template, GLM5_4Template)
    assert template.template_meta.preserve_thinking is True
    assert template.template_meta.force_thinking is True
    assert template.template_meta.agent_template == 'glm5_1'

    glm5_3 = get_template(processor, template_type='glm5_3', max_length=256)
    messages = [{'role': 'user', 'content': 'hi'}, {'role': 'assistant', 'content': 'hello'}]
    for tpl in (template, glm5_3):
        tpl.set_mode('train')
    encoded = template.encode(TemplateInputs({'messages': messages}))
    assert template.safe_decode(encoded['input_ids']) == EXPECTED_TRAIN
    assert encoded == glm5_3.encode(TemplateInputs({'messages': messages}))
    assert get_template(processor, template_type='glm5_4', max_length=256).__class__ is GLM5_4Template
