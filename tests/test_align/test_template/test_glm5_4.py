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
    assert meta.is_multimodal is True
    assert meta.tags == ['vision', 'video']
    assert meta.model_arch.vision_tower == ['model.visual']
    assert meta.model_arch.aligner == ['model.visual.merger']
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
    assert config.vision_config.hidden_size == 32 and config.vision_config.swiglu_limit is None
    vision = GlmLoopVisionConfig()
    assert (vision.depth, vision.hidden_size, vision.image_size, vision.patch_size, vision.spatial_merge_size,
            vision.temporal_patch_size, vision.out_hidden_size,
            vision.projection_intermediate_size) == (24, 1024, 448, 14, 2, 2, 6144, 10240)
    assert vision.swiglu_limit is None
    assert vision.rope_parameters == {'rope_type': 'axial', 'rope_theta': 10000.0}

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


# --- multimodal template tests (image + video, MRoPE positions, collation) ---

import torch  # noqa: E402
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
        self.model_info = SimpleNamespace(
            model_type='glm_loop',
            model_dir='/nonexistent/glm-loop-test',
            config=None,
            task_type='causal_lm',
            max_model_len=1024)
        self.model_meta = SimpleNamespace(model_type='glm_loop', template='glm5_4', is_multimodal=True)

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


def _mm_image():
    return Image.new('RGB', (28, 28), color=(10, 20, 30))


def _mm_template():
    from swift.template.templates import glm as glm_module

    processor = _MMProcessor()
    template = get_template(processor, template_type='glm5_4', max_length=256)
    template.set_mode('train')
    return template, processor, glm_module


def test_glm5_4_template_image_encode_and_rope_positions():
    template, _, _ = _mm_template()
    sample = {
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
        'images': [_mm_image()],
    }
    from swift.template import TemplateInputs
    encoded = template.encode(TemplateInputs(sample))
    input_ids = encoded['input_ids']
    mm_types = encoded['mm_token_type_ids']
    assert mm_types.shape == (len(input_ids), )
    assert int((mm_types == 1).sum()) == 4 and int((mm_types == 2).sum()) == 0
    assert encoded['image_grid_thw'].tolist() == [[1, 4, 4]]
    assert encoded['pixel_values'].shape == (16, 3 * 2 * 14 * 14)
    img_positions = [i for i, t in enumerate(input_ids) if t == 200]
    assert len(img_positions) == 4
    # The expanded placeholders sit inside one begin/end image pair.
    assert input_ids[img_positions[0] - 1] == 202 and input_ids[img_positions[-1] + 1] == 203
    positions = template._get_position_ids(encoded)['position_ids']
    assert positions.shape == (4, 1, len(input_ids))
    torch.testing.assert_close(positions[0, 0], torch.arange(len(input_ids)))
    start = img_positions[0]
    img_idx = torch.tensor(img_positions)
    # Rows after the text axis are T, H, W.
    assert positions[1, 0, img_idx].tolist() == [start] * 4
    assert positions[2, 0, img_idx].tolist() == [start, start, start + 1, start + 1]
    assert positions[3, 0, img_idx].tolist() == [start, start + 1, start, start + 1]
    # Text after the image continues from max(previous positions) + 1 = start + 2.
    tail = input_ids[img_positions[-1] + 2:]
    assert len(tail) > 0
    assert positions[1, 0, img_positions[-1] + 1].item() == start + 2
    assert positions[1, 0, img_positions[-1] + 2].item() == start + 3
    assert positions[1, 0, -1].item() == start + 2 + len(tail)


def test_glm5_4_template_video_encode_and_rope_positions(monkeypatch):
    template, _, glm_module = _mm_template()
    monkeypatch.setattr(glm_module, 'load_video_hf', lambda videos: ([[object(), object()]], [None]))
    sample = {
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
    from swift.template import TemplateInputs
    encoded = template.encode(TemplateInputs(sample))
    input_ids = encoded['input_ids']
    mm_types = encoded['mm_token_type_ids']
    assert mm_types.shape == (len(input_ids), )
    assert int((mm_types == 2).sum()) == 8 and int((mm_types == 1).sum()) == 0
    assert encoded['video_grid_thw'].tolist() == [[2, 4, 4]]
    assert encoded['pixel_values_videos'].shape == (32, 3 * 2 * 14 * 14)
    # Video span markers wrap the two timestamp-separated frames.
    assert input_ids.count(204) == 1 and input_ids.count(205) == 1
    assert input_ids.count(202) == 2 and input_ids.count(203) == 2
    frame_tokens = [i for i, t in enumerate(input_ids) if t == 200]
    assert len(frame_tokens) == 8
    positions = template._get_position_ids(encoded)['position_ids']
    assert positions.shape == (4, 1, len(input_ids))
    torch.testing.assert_close(positions[0, 0], torch.arange(len(input_ids)))
    # Each contiguous video-frame group consumes one flattened (1, 4, 4) grid.
    first_start = frame_tokens[0]
    second_start = frame_tokens[4]
    assert positions[1, 0, frame_tokens[:4]].tolist() == [first_start] * 4
    assert positions[2, 0, frame_tokens[:4]].tolist() == [first_start, first_start, first_start + 1, first_start + 1]
    assert positions[3, 0, frame_tokens[:4]].tolist() == [first_start, first_start + 1, first_start, first_start + 1]
    # Timestamp text between frames advances current_pos; the second frame restarts from that offset.
    gap = second_start - (first_start + 4)
    second_pos = first_start + 2 + gap
    assert positions[1, 0, frame_tokens[4:]].tolist() == [second_pos] * 4
    assert positions[2, 0, frame_tokens[4:]].tolist() == [second_pos, second_pos, second_pos + 1, second_pos + 1]
    assert positions[3, 0, frame_tokens[4:]].tolist() == [second_pos, second_pos + 1, second_pos, second_pos + 1]


def test_glm_loop_rope_index_mixed_modalities_and_token_type_fallback():
    from swift.template.templates.glm import _glm_loop_get_rope_index, _glm_loop_mm_token_type_ids

    # Two video frames followed by an image: each modality consumes its own grid iterator.
    frame = [202, 200, 200, 200, 200, 203]
    ids = torch.tensor([[30, 204] + frame + [40, 41] + frame + [42, 205] + frame + [31]])
    types = torch.zeros_like(ids)
    types[0, 3:7] = 2
    types[0, 11:15] = 2
    types[0, 19:23] = 1
    positions, deltas = _glm_loop_get_rope_index(
        ids, types, image_grid_thw=torch.tensor([[1, 4, 4]]), video_grid_thw=torch.tensor([[2, 4, 4]]))
    assert positions.shape == (3, 1, ids.shape[1])
    # Frame 1 starts at 3 (after three leading text tokens); frame 2 at 9; image at 15.
    assert positions[0, 0, 3:7].tolist() == [3, 3, 3, 3]
    assert positions[1, 0, 3:7].tolist() == [3, 3, 4, 4]
    assert positions[2, 0, 3:7].tolist() == [3, 4, 3, 4]
    assert positions[0, 0, 11:15].tolist() == [9, 9, 9, 9]
    assert positions[1, 0, 11:15].tolist() == [9, 9, 10, 10]
    assert positions[2, 0, 11:15].tolist() == [9, 10, 9, 10]
    assert positions[0, 0, 19:23].tolist() == [15, 15, 15, 15]
    assert positions[1, 0, 19:23].tolist() == [15, 15, 16, 16]
    assert positions[2, 0, 19:23].tolist() == [15, 16, 15, 16]
    assert positions[0, 0, -2:].tolist() == [17, 18]
    assert deltas.tolist() == [[-6]]

    # Fallback marker derivation when the processor has no create_mm_token_type_ids.
    class _FallbackTemplate:
        processor = SimpleNamespace(image_token_id=200, video_start_id=204, video_end_id=205)

    markers = torch.tensor([[30, 204, 200, 200, 205, 200]])
    assert _glm_loop_mm_token_type_ids(_FallbackTemplate(), markers).tolist() == [[0, 0, 2, 2, 0, 1]]


def test_glm5_4_template_multimodal_collator_padded_and_packed():
    template, _, _ = _mm_template()
    from swift.template import TemplateInputs
    image_row = template.encode(
        TemplateInputs({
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
            'images': [_mm_image()],
        }),
        return_length=True)
    text_row = template.encode(
        TemplateInputs({
            'messages': [
                {
                    'role': 'user',
                    'content': 'hi'
                },
                {
                    'role': 'assistant',
                    'content': 'hello'
                },
            ],
        }),
        return_length=True)

    # Padded Megatron batch: model positions are [3, B, S], text row 0 is text_position_ids.
    template.use_megatron = True
    padded = template.data_collator([dict(image_row), dict(text_row)])
    assert padded['position_ids'].shape[0] == 3 and padded['position_ids'].shape[1] == 2
    assert padded['text_position_ids'].shape == (2, padded['position_ids'].shape[-1])
    assert padded['mm_token_type_ids'].shape == (2, padded['position_ids'].shape[-1])
    assert padded['pixel_values'].shape == (16, 3 * 2 * 14 * 14)
    # Model positions equal the stacked rope rows; text row zeros in padding are preserved by the 3D pad.
    assert padded['position_ids'].shape[-1] == padded['text_position_ids'].shape[-1]

    # padding_free / packed: one logical row; cu_seqlens derived from text_position_ids resets.
    template.padding_free = True
    packed = template.data_collator([dict(image_row), dict(text_row)])
    total = len(image_row['input_ids']) + len(text_row['input_ids'])
    assert packed['position_ids'].shape == (3, 1, total)
    assert packed['text_position_ids'].shape == (1, total)
    assert packed['mm_token_type_ids'].shape == (1, total)
    assert packed.get('cu_seq_lens_q') is not None
    assert packed['cu_seq_lens_q'].tolist() == [0, len(image_row['input_ids']), total]
