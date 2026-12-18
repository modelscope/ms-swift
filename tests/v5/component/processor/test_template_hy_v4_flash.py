# Copyright (c) ModelScope Contributors. All rights reserved.
"""Offline unit tests for Hy4-flash V5 loader and template (zero network/checkpoint dependency)."""

import numpy as np
import pytest
import torch
from PIL import Image
from types import SimpleNamespace
from tokenizers import Tokenizer, decoders
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Split
from transformers import PreTrainedTokenizerFast

IMAGE_TOKEN = '<｜hy_image▁pad:opensource｜>'
VIDEO_TOKEN = '<｜hy_video▁pad:opensource｜>'
IMAGE_TOKEN_ID = 120120
VIDEO_TOKEN_ID = 120124

SPECIAL_TOKENS = [
    '<｜hy_start:opensource｜>',
    '<｜hy_middle:opensource｜>',
    '<｜hy_end:opensource｜>',
    '<｜hy_image▁start:opensource｜>',
    '<｜hy_image▁end:opensource｜>',
    '<｜hy_video▁start:opensource｜>',
    '<｜hy_video▁end:opensource｜>',
    '<think:opensource>',
    '</think:opensource>',
    '<｜reasoning_mode:opensource｜>',
]


def _build_stub_tokenizer() -> PreTrainedTokenizerFast:
    vocab = {'<unk>': 0, '<pad>': 1, '<eos>': 2}
    for ch in (
        'abcdefghijklmnopqrstuvwxyz'
        'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
        '0123456789'
        ' .,!?:;_-/\n'
    ):
        vocab.setdefault(ch, len(vocab))
    tok_obj = Tokenizer(WordLevel(vocab=vocab, unk_token='<unk>'))
    tok_obj.pre_tokenizer = Split('', behavior='isolated')
    tok_obj.decoder = decoders.Fuse()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_obj,
        unk_token='<unk>',
        pad_token='<pad>',
        eos_token='<eos>',
    )
    tok.add_special_tokens({'additional_special_tokens': SPECIAL_TOKENS})
    # Place image/video pad tokens at their canonical ids (120120 / 120124).
    cur = len(tok)
    pad_fill = [f'<filler_{i}>' for i in range(IMAGE_TOKEN_ID - cur)]
    if pad_fill:
        tok.add_tokens(pad_fill)
    tok.add_special_tokens({'additional_special_tokens': SPECIAL_TOKENS + [IMAGE_TOKEN]})
    assert tok.convert_tokens_to_ids(IMAGE_TOKEN) == IMAGE_TOKEN_ID
    cur = len(tok)
    pad_fill2 = [f'<filler2_{i}>' for i in range(VIDEO_TOKEN_ID - cur)]
    if pad_fill2:
        tok.add_tokens(pad_fill2)
    tok.add_special_tokens({'additional_special_tokens': SPECIAL_TOKENS + [IMAGE_TOKEN, VIDEO_TOKEN]})
    assert tok.convert_tokens_to_ids(VIDEO_TOKEN) == VIDEO_TOKEN_ID
    return tok


class _StubImageProcessor:
    merge_size = 2

    def __call__(self, images, return_tensors='pt'):
        n = len(images)
        return {
            'pixel_values': torch.zeros((n * 16, 48), dtype=torch.float32),
            'image_grid_thw': torch.tensor([[1, 4, 4]] * n, dtype=torch.long),
        }


class _StubVideoProcessor:
    merge_size = 2

    def __call__(self, videos, return_tensors='pt'):
        grids = []
        total_patches = 0
        for v in videos:
            t = len(v) if isinstance(v, (list, tuple)) else int(v.shape[0])
            grids.append([t, 4, 4])
            total_patches += t * 16
        return {
            'pixel_values_videos': torch.zeros((total_patches, 48), dtype=torch.float32),
            'video_grid_thw': torch.tensor(grids, dtype=torch.long),
        }


class _StubRopeModel:

    def get_rope_index(self, input_ids, mm_token_type_ids=None, image_grid_thw=None, video_grid_thw=None,
                       attention_mask=None):
        bsz, seq_len = input_ids.shape
        pos = torch.arange(seq_len, dtype=torch.long).view(1, 1, seq_len).expand(3, bsz, seq_len).clone()
        return pos, torch.zeros((bsz, 1), dtype=torch.long)


@pytest.fixture(scope='module')
def processor():
    tok = _build_stub_tokenizer()
    proc = SimpleNamespace(
        tokenizer=tok,
        image_token=IMAGE_TOKEN,
        video_token=VIDEO_TOKEN,
        image_token_id=IMAGE_TOKEN_ID,
        video_token_id=VIDEO_TOKEN_ID,
        image_processor=_StubImageProcessor(),
        video_processor=_StubVideoProcessor(),
        model_info=SimpleNamespace(
            model_type='hy_v4_flash',
            model_dir='',
            config=SimpleNamespace(),
            task_type='causal_lm',
            max_model_len=8192,
            is_multimodal=True,
            torch_dtype=torch.bfloat16,
        ),
        model_meta=SimpleNamespace(
            template='hy_v4_flash',
            candidate_templates=['hy_v4_flash'],
            model_type='hy_v4_flash',
            is_multimodal=True,
            tags=['vision', 'video'],
        ),
    )
    return proc


def _build_hy_template(processor, *, enable_thinking=None, loss_scale='default'):
    from swift.dev.builder import build_template
    from swift.dev.config import TemplateConfig

    tmpl = build_template(
        TemplateConfig(
            template='hy_v4_flash',
            max_length=4096,
            loss_scale=loss_scale,
        ),
        processor,
    )
    if enable_thinking is not None:
        tmpl.enable_thinking = enable_thinking
    tmpl.model = _StubRopeModel()
    return tmpl


def test_v5_loader_registration_and_config(monkeypatch):
    from swift.dev.model.loader import MODEL_MAPPING
    from swift.dev.model.loader.base import LoaderModelInfo, ModelLoader

    assert 'hy_v4_flash' in MODEL_MAPPING
    assert 'hy_v4_flash_vl' not in MODEL_MAPPING

    loader_cls = MODEL_MAPPING['hy_v4_flash']
    assert loader_cls.architectures == ['HYV4FlashForConditionalGeneration']
    assert loader_cls.template == 'hy_v4_flash'
    assert loader_cls.is_moe is True
    assert loader_cls.is_multimodal is True
    assert loader_cls.tags == ['vision', 'video']
    assert ('Tencent-Hunyuan/Hy4-flash', 'tencent/Hy4-flash') in loader_cls.models

    loader = loader_cls(LoaderModelInfo(model_type='hy_v4_flash', model_dir=''))
    assert loader.model_arch.moe_block == ['HYV4FlashMoE']
    assert loader.model_arch.vision_tower == ['model.vision_tower']

    cfg = SimpleNamespace(text_config=SimpleNamespace(output_router_logits=True, engram_layer_ids=[2, 12]))
    processed = loader.process_config(cfg)
    assert processed.text_config.output_router_logits is False
    assert processed.text_config.engram_layer_ids == [2, 12]

    captured = {}

    def _fake_build_model(self, model_dir, config, processor, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace()

    monkeypatch.setattr(ModelLoader, 'build_model', _fake_build_model)
    loader.build_model('dummy', cfg, None)
    assert captured['attn_implementation'] == 'eager'


def test_v5_thinking_modes_and_custom_system(processor, monkeypatch):
    from swift.dev.template import INFER

    tmpl = _build_hy_template(processor)
    enc_high = tmpl.encode({'messages': [{'role': 'user', 'content': 'hi'}]}, intent=INFER)
    text_high = processor.tokenizer.decode(enc_high['input_ids'])
    assert '<｜reasoning_mode:opensource｜>reasoning_effort:high' in text_high
    assert text_high.endswith('<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource>')

    enc_custom = tmpl.encode(
        {'messages': [{'role': 'system', 'content': 'custom sys'}, {'role': 'user', 'content': 'hi'}]},
        intent=INFER,
    )
    text_custom = processor.tokenizer.decode(enc_custom['input_ids'])
    assert 'custom sys<｜reasoning_mode:opensource｜>reasoning_effort:high' in text_custom

    enc_nothink = tmpl.encode(
        {
            'messages': [{'role': 'system', 'content': 'custom sys'}, {'role': 'user', 'content': 'hi'}],
            'chat_template_kwargs': {'reasoning_effort': 'no_think'},
        },
        intent=INFER,
    )
    text_nothink = processor.tokenizer.decode(enc_nothink['input_ids'])
    assert 'custom sys<｜reasoning_mode:opensource｜>reasoning_effort:no_think' in text_nothink
    assert text_nothink.endswith(
        '<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource></think:opensource>')

    monkeypatch.setenv('REASONING_EFFORT', 'no_think')
    tmpl_env = _build_hy_template(processor)
    assert tmpl_env.enable_thinking is False
    monkeypatch.delenv('REASONING_EFFORT', raising=False)


def test_v5_reasoning_folding_and_history_stripping(processor):
    from swift.dev.template import INFER

    tmpl = _build_hy_template(processor, loss_scale='last_round')

    # Train: reasoning_content folded under high, stripped under no_think
    enc = tmpl.encode({
        'messages': [
            {'role': 'user', 'content': 'q1'},
            {'role': 'assistant', 'reasoning_content': 't1', 'content': 'a1'},
            {'role': 'user', 'content': 'q2'},
            {'role': 'assistant', 'reasoning': 't2', 'content': 'a2'},
        ],
    })
    decoded = processor.tokenizer.decode(enc['input_ids'])
    assert '<think:opensource></think:opensource>a1' in decoded
    assert 't1' not in decoded
    assert '<think:opensource>t2</think:opensource>a2' in decoded

    # preserved_thinking (official jinja spelling) keeps history thinking in infer
    enc_keep = tmpl.encode(
        {
            'messages': [
                {'role': 'user', 'content': 'q1'},
                {'role': 'assistant', 'reasoning_content': 't1', 'content': 'a1'},
                {'role': 'user', 'content': 'q2'},
            ],
            'chat_template_kwargs': {'preserved_thinking': True},
        },
        intent=INFER,
    )
    assert '<think:opensource>t1</think:opensource>a1' in processor.tokenizer.decode(enc_keep['input_ids'])

    # no_think strips reasoning_content in train
    enc_nt = tmpl.encode({
        'messages': [
            {'role': 'user', 'content': 'q1'},
            {'role': 'assistant', 'reasoning_content': 't1', 'content': 'a1'},
        ],
        'chat_template_kwargs': {'reasoning_effort': 'no_think'},
    })
    decoded_nt = processor.tokenizer.decode(enc_nt['input_ids'])
    assert '<think:opensource></think:opensource>a1' in decoded_nt
    assert 't1' not in decoded_nt


def test_v5_multimodal_image_video_collation_and_positions(processor, tmp_path):
    tmpl = _build_hy_template(processor)
    img = Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8))

    # Image sample: 1 * (4 // 2) * (4 // 2 + 1) = 6 tokens, wrapped with start/end markers
    enc_img = tmpl.encode({
        'messages': [
            {'role': 'user', 'content': '<image>see'},
            {'role': 'assistant', 'content': 'ok'},
        ],
        'images': [img],
    })
    decoded_img = processor.tokenizer.decode(enc_img['input_ids'])
    assert '<｜hy_image▁start:opensource｜>' in decoded_img
    assert '<｜hy_image▁end:opensource｜>' in decoded_img
    assert enc_img['input_ids'].count(IMAGE_TOKEN_ID) == 6
    assert list(enc_img['mm_token_type_ids']).count(1) == 6
    # Visual tokens are excluded from labels (shifted by 1 in V5).
    for idx, tok_id in enumerate(enc_img['input_ids']):
        if tok_id == IMAGE_TOKEN_ID and idx > 0:
            assert enc_img['labels'][idx - 1] == -100

    # Video sample from frame PNG paths: 3 frames -> 3 * 6 = 18 video tokens
    frame_paths = []
    for i in range(3):
        p = tmp_path / f'f{i}.png'
        Image.fromarray(np.full((32, 32, 3), i * 30, dtype=np.uint8)).save(p)
        frame_paths.append(str(p))

    enc_vid = tmpl.encode({
        'messages': [
            {'role': 'user', 'content': '<video>watch'},
            {'role': 'assistant', 'content': 'done'},
        ],
        'videos': [frame_paths],
    })
    decoded_vid = processor.tokenizer.decode(enc_vid['input_ids'])
    assert '<｜hy_video▁start:opensource｜>' in decoded_vid
    assert '<｜hy_video▁end:opensource｜>' in decoded_vid
    assert enc_vid['input_ids'].count(VIDEO_TOKEN_ID) == 18
    assert list(enc_vid['mm_token_type_ids']).count(2) == 18

    # Mixed text + image batch collation and 4-channel position_ids via prepare_row
    enc_txt = tmpl.encode({'messages': [{'role': 'user', 'content': 'hi'}, {'role': 'assistant', 'content': 'ok'}]})
    row_img = tmpl.prepare_row(dict(enc_img))
    row_txt = tmpl.prepare_row(dict(enc_txt))
    assert row_img['position_ids'].shape == (4, 1, len(enc_img['input_ids']))
    assert row_txt['position_ids'].shape == (4, 1, len(enc_txt['input_ids']))

    collated_rows = tmpl.data_collator([row_txt, row_img])
    max_len = max(len(enc_txt['input_ids']), len(enc_img['input_ids']))
    assert collated_rows['position_ids'].shape == (4, 2, max_len)

    batch = tmpl.data_collator([enc_txt, enc_img])
    assert batch['mm_token_type_ids'].shape == batch['input_ids'].shape
    assert batch['mm_token_type_ids'][0].sum().item() == 0
    assert (batch['mm_token_type_ids'][1] == 1).sum().item() == 6
