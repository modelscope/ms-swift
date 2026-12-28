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
    assert loader.is_multimodal is True
    assert loader.tags == ['vision', 'video']
    arch = object.__new__(GlmLoopLoader).model_arch
    assert arch.vision_tower == ['model.visual']
    assert arch.aligner == ['model.visual.merger']
    assert arch.language_model == ['model.language_model', 'lm_head']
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
    assert config.vision_config.hidden_size == 32 and config.vision_config.swiglu_limit is None
    vision = GlmLoopVisionConfig()
    assert (vision.depth, vision.hidden_size, vision.image_size, vision.patch_size, vision.spatial_merge_size,
            vision.temporal_patch_size, vision.out_hidden_size,
            vision.projection_intermediate_size) == (24, 1024, 448, 14, 2, 2, 6144, 10240)
    assert vision.swiglu_limit is None
    assert vision.rope_parameters == {'rope_type': 'axial', 'rope_theta': 10000.0}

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

    def _check(messages_, intent, check_positions=False):
        row = template.encode({'messages': messages_}, intent=intent)
        ref = glm5_3.encode({'messages': messages_}, intent=intent)
        assert row['input_ids'] == ref['input_ids']
        assert row.get('labels') == ref.get('labels')
        if check_positions:
            # GLM-5.4 additionally emits the 4-row MRoPE positions (text row + 3 axes).
            pos = torch.as_tensor(row['position_ids'])
            assert pos.shape == (4, 1, len(row['input_ids']))
            torch.testing.assert_close(pos, torch.arange(pos.shape[-1]).view(1, 1, -1).expand(4, 1, -1))
        return row

    _check(train_messages, INFER, check_positions=True)
    train_messages.append({'role': 'assistant', 'content': 'bye'})
    row = _check(train_messages, TRAIN, check_positions=True)
    ref = glm5_3.encode({'messages': train_messages}, intent=TRAIN)
    assert template.safe_decode(row['input_ids']) == template.safe_decode(ref['input_ids'])


# --- v5 multimodal template tests (image + video, MRoPE positions, packed bounds) ---

from PIL import Image  # noqa: E402

_MM_SPECIAL = {
    '<|endoftext|>': 2,
    '<|user|>': 10,
    '<|assistant|>': 11,
    '<|system|>': 12,
    '<|observation|>': 13,
    '[gMASK]': 20,
    '<sop>': 21,
    '<think>': 22,
    '</think>': 23,
    '<|image|>': 200,
    '<|video|>': 201,
    '<|begin_of_image|>': 202,
    '<|end_of_image|>': 203,
    '<|begin_of_video|>': 204,
    '<|end_of_video|>': 205,
}


class _MMTokenizer(_Tokenizer):
    eos_token = '<eos>'
    eos_token_id = 2
    pad_token_id = 0

    def __init__(self):
        self.special = dict(_MM_SPECIAL)
        self.id_to_token = {v: k for k, v in self.special.items()}
        self._tokens_by_len = sorted(self.special, key=len, reverse=True)

    def encode(self, text, **kwargs):
        ids = []
        i = 0
        while i < len(text):
            for token in self._tokens_by_len:
                if text.startswith(token, i):
                    ids.append(self.special[token])
                    i += len(token)
                    break
            else:
                ids.append(ord(text[i]) + 1000)
                i += 1
        return ids

    def decode(self, ids, **kwargs):
        out = []
        for token in ids:
            if token in self.id_to_token:
                out.append(self.id_to_token[token])
            if token == self.eos_token_id:
                out.append(self.eos_token)
        return ''.join(out)

    def convert_tokens_to_ids(self, token):
        return self.special.get(token)


class _MMProcessor:
    image_token = '<|image|>'
    video_token = '<|video|>'
    image_token_id = 200
    video_token_id = 201
    video_start_id = 204
    video_end_id = 205

    def __init__(self):
        self.tokenizer = _MMTokenizer()
        self.image_processor = SimpleNamespace(merge_size=2)
        self.video_processor = SimpleNamespace(merge_size=2)
        self.model_info = LoaderModelInfo(
            model_type='glm_loop',
            model_dir='/nonexistent/glm-loop-test',
            config=None,
            task_type='causal_lm',
            max_model_len=1024,
            torch_dtype=torch.float32)
        self.model_meta = SimpleNamespace(model_type='glm_loop', is_multimodal=True, template='glm5_4')

    def create_mm_token_type_ids(self, input_ids):
        result = []
        for row in input_ids:
            arr = torch.tensor(row)
            starts = torch.cumsum((arr == self.video_start_id).long(), dim=0)
            ends = torch.cumsum((arr == self.video_end_id).long(), dim=0)
            in_video = starts > ends
            types = torch.zeros_like(arr)
            types[(arr == self.image_token_id) & in_video] = 2
            types[(arr == self.image_token_id) & ~in_video] = 1
            result.append(types.tolist())
        return result

    def _video_frame_tokens(self):
        ts = self.tokenizer.encode('0.0 seconds')
        frame = [202] + [200] * 4 + [203] + ts
        return frame * 2

    def __call__(self, text=None, return_tensors='pt', images=None, videos=None, video_metadata=None, **kwargs):
        lines = text.split('\n') if text is not None else ['']
        ids = []
        for i, line in enumerate(lines):
            if i:
                ids.extend(self.tokenizer.encode('\n'))
            if '<|image|>' in line:
                ids.extend([200] * 4 * line.count('<|image|>'))
            elif '<|video|>' in line:
                for _ in range(line.count('<|video|>')):
                    ids.extend(self._video_frame_tokens())
            else:
                ids.extend(self.tokenizer.encode(line))
        result = {'input_ids': torch.tensor([ids], dtype=torch.long)}
        if images is not None:
            n = len(images)
            result['pixel_values'] = torch.zeros(16 * n, 3 * 2 * 14 * 14)
            result['image_grid_thw'] = torch.tensor([[1, 4, 4]] * n)
            result['mm_token_type_ids'] = torch.zeros(1, len(ids), dtype=torch.long)
        if videos is not None:
            n = len(videos)
            result['pixel_values_videos'] = torch.zeros(32 * n, 3 * 2 * 14 * 14)
            result['video_grid_thw'] = torch.tensor([[2, 4, 4]] * n)
            result['mm_token_type_ids'] = torch.zeros(1, len(ids), dtype=torch.long)
        return result


def _mm_v5_template():
    from swift.dev.template.families import glm as glm_module

    processor = _MMProcessor()
    template = build_template(TemplateConfig(template='glm5_4', max_length=256), processor)
    return template, glm_module


def test_glm5_4_template_encodes_image_and_video_with_rope_positions(monkeypatch):
    template, glm_module = _mm_v5_template()
    image_sample = {
        'messages': [
            {
                'role': 'user',
                'content': '<image>What is this?'
            },
            {
                'role': 'assistant',
                'content': 'A cat.'
            },
        ],
        'images': [Image.new('RGB', (28, 28), color=(10, 20, 30))],
    }
    encoded = template.encode(image_sample, intent=TRAIN)
    input_ids = list(encoded['input_ids'])
    mm_types = torch.as_tensor(encoded['mm_token_type_ids'])
    assert mm_types.shape == (len(input_ids), )
    assert int((mm_types == 1).sum()) == 4 and int((mm_types == 2).sum()) == 0
    assert encoded['image_grid_thw'].tolist() == [[1, 4, 4]]
    assert encoded['pixel_values'].shape == (16, 3 * 2 * 14 * 14)
    positions = torch.as_tensor(encoded['position_ids'])
    assert positions.shape == (4, 1, len(input_ids))
    torch.testing.assert_close(positions[0, 0], torch.arange(len(input_ids)))
    img_positions = [i for i, t in enumerate(input_ids) if t == 200]
    assert len(img_positions) == 4
    img_idx = torch.tensor(img_positions)
    start = img_positions[0]
    assert positions[1, 0, img_idx].tolist() == [start] * 4
    assert positions[2, 0, img_idx].tolist() == [start, start, start + 1, start + 1]
    assert positions[3, 0, img_idx].tolist() == [start, start + 1, start, start + 1]

    # Video: two timestamp-separated frames; the video span's image placeholders are type 2.
    monkeypatch.setattr(glm_module, 'load_video_hf', lambda videos: ([[object(), object()]], [None]))
    video_sample = {
        'messages': [
            {
                'role': 'user',
                'content': '<video>Describe it.'
            },
            {
                'role': 'assistant',
                'content': 'A clip.'
            },
        ],
        'videos': [['frame0.png', 'frame1.png']],
    }
    encoded = template.encode(video_sample, intent=TRAIN)
    input_ids = list(encoded['input_ids'])
    mm_types = torch.as_tensor(encoded['mm_token_type_ids'])
    assert mm_types.shape == (len(input_ids), )
    assert int((mm_types == 2).sum()) == 8 and int((mm_types == 1).sum()) == 0
    assert encoded['video_grid_thw'].tolist() == [[2, 4, 4]]
    assert encoded['pixel_values_videos'].shape == (32, 3 * 2 * 14 * 14)
    assert input_ids.count(204) == 1 and input_ids.count(205) == 1
    assert input_ids.count(202) == 2 and input_ids.count(203) == 2
    positions = torch.as_tensor(encoded['position_ids'])
    assert positions.shape == (4, 1, len(input_ids))
    frame_tokens = [i for i, t in enumerate(input_ids) if t == 200]
    assert len(frame_tokens) == 8
    first_start = frame_tokens[0]
    second_start = frame_tokens[4]
    gap = second_start - (first_start + 4)
    second_pos = first_start + 2 + gap
    assert positions[2, 0, frame_tokens[:4]].tolist() == [first_start, first_start, first_start + 1, first_start + 1]
    assert positions[2, 0, frame_tokens[4:]].tolist() == [second_pos, second_pos, second_pos + 1, second_pos + 1]
    assert positions[1, 0, frame_tokens[4:]].tolist() == [second_pos] * 4


def test_glm5_4_position_ids_with_padding_mask():
    template, _ = _mm_v5_template()
    row = template.encode(
        {
            'messages': [
                {
                    'role': 'user',
                    'content': '<image>What is this?'
                },
                {
                    'role': 'assistant',
                    'content': 'A cat.'
                },
            ],
            'images': [Image.new('RGB', (28, 28), color=(10, 20, 30))],
        },
        intent=TRAIN)
    ids = torch.as_tensor(row['input_ids']).unsqueeze(0)
    types = torch.as_tensor(row['mm_token_type_ids']).unsqueeze(0)
    grid = torch.as_tensor(row['image_grid_thw'])
    single = torch.as_tensor(
        template._get_position_ids({
            'input_ids': ids,
            'mm_token_type_ids': types,
            'image_grid_thw': grid
        })['position_ids'])[:, 0]
    pad = 2
    padded_ids = torch.cat([torch.zeros(1, pad, dtype=ids.dtype), ids], dim=1)
    padded_types = torch.cat([torch.zeros(1, pad, dtype=types.dtype), types], dim=1)
    mask = torch.cat([torch.zeros(1, pad, dtype=torch.long), torch.ones(1, ids.shape[1], dtype=torch.long)], dim=1)
    padded = torch.as_tensor(
        template._get_position_ids({
            'input_ids': padded_ids,
            'mm_token_type_ids': padded_types,
            'image_grid_thw': grid,
            'attention_mask': mask
        })['position_ids'])[:, 0]
    assert padded.shape == (4, pad + ids.shape[1])
    assert torch.count_nonzero(padded[1:, :pad]) == 0
    torch.testing.assert_close(padded[1:, pad:], single[1:])


def test_glm5_4_v5_position_slicing_and_packed_bounds():
    from twinkle.processor import InputProcessor

    template, _ = _mm_v5_template()
    row = template.encode(
        {
            'messages': [
                {
                    'role': 'user',
                    'content': '<image>What is this?'
                },
                {
                    'role': 'assistant',
                    'content': 'A cat.'
                },
            ],
            'images': [Image.new('RGB', (28, 28), color=(10, 20, 30))],
        },
        intent=TRAIN)
    pos = torch.as_tensor(row['position_ids'])
    assert pos.shape == (4, 1, len(row['input_ids']))
    # Twinkle trims row 0 (text positions) for the model and uses it for packed bounds.
    trimmed = dict(row, position_ids=pos)
    InputProcessor.prepare_outputs(SimpleNamespace(framework='megatron'), [trimmed])
    assert trimmed['position_ids'].shape == (3, 1, len(row['input_ids']))
    packed = InputProcessor._get_packed_seq_params(pos)
    assert packed.cu_seqlens_q.tolist() == [0, len(row['input_ids'])]
    # Two packed rows keep text-position resets for cu_seqlens.
    text_pos = torch.arange(len(row['input_ids'])).unsqueeze(0)
    packed2 = InputProcessor._get_packed_seq_params(torch.cat([text_pos, text_pos], dim=-1))
    assert packed2.cu_seqlens_q.tolist() == [0, len(row['input_ids']), 2 * len(row['input_ids'])]
