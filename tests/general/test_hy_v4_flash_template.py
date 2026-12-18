# Copyright (c) ModelScope Contributors. All rights reserved.
import copy
import numpy as np
import os
import pytest
import re
import torch
from PIL import Image
from types import SimpleNamespace


def _resolve_model_dir():
    env_dir = os.environ.get('HY4_FLASH_MODEL_DIR')
    if env_dir and os.path.isdir(env_dir):
        return env_dir
    return 'Tencent-Hunyuan/Hy4-flash'


@pytest.fixture(scope='module')
def processor():
    try:
        from swift.model import get_model_processor

        _, proc = get_model_processor(_resolve_model_dir(), load_model=False)
        return proc
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f'Hy4-flash processor not available: {exc}')


def _to_hf_messages(messages, images=None, videos=None):
    hf_msgs = []
    img_idx = 0
    vid_idx = 0
    for msg in messages:
        m = dict(msg)
        if m['role'] == 'user' and isinstance(m.get('content'), str) and (
                '<image>' in m['content'] or '<video>' in m['content']):
            parts = []
            for seg in re.split(r'(<image>|<video>)', m['content']):
                if seg == '<image>':
                    parts.append({'type': 'image', 'image': images[img_idx]})
                    img_idx += 1
                elif seg == '<video>':
                    parts.append({'type': 'video', 'video': videos[vid_idx]})
                    vid_idx += 1
                elif seg:
                    parts.append({'type': 'text', 'text': seg})
            m['content'] = parts
        hf_msgs.append(m)
    return hf_msgs


def _assert_hf_parity(processor, messages, *, images=None, videos=None, template_kwargs=None, ct_kwargs=None,
                      jinja_kwargs=None, is_train=False):
    from swift.template import get_template

    tmpl = get_template(processor, **(template_kwargs or {}))
    if ct_kwargs:
        tmpl.chat_template_kwargs.update(ct_kwargs)
    tmpl.set_mode('train' if is_train else 'transformers')

    swift_inp = {'messages': copy.deepcopy(messages)}
    if images is not None:
        swift_inp['images'] = list(images)
    if videos is not None:
        swift_inp['videos'] = list(videos)
    enc = tmpl.encode(swift_inp)

    hf_msgs = _to_hf_messages(messages, images=images, videos=videos)
    hf_text = processor.apply_chat_template(
        hf_msgs,
        tokenize=False,
        add_generation_prompt=not is_train,
        **(jinja_kwargs or {}),
    )
    proc_kwargs = {'text': [hf_text], 'return_tensors': 'pt', 'add_special_tokens': False}
    if images is not None:
        proc_kwargs['images'] = images
    if videos is not None:
        proc_kwargs['videos'] = videos
    hf_enc = processor(**proc_kwargs)

    assert enc['input_ids'] == hf_enc['input_ids'][0].tolist()
    if 'mm_token_type_ids' in enc and 'mm_token_type_ids' in hf_enc:
        torch.testing.assert_close(enc['mm_token_type_ids'], hf_enc['mm_token_type_ids'][0], rtol=0, atol=0)
    return enc, hf_enc


def test_v4_model_and_template_registration(monkeypatch):
    from swift.model import MODEL_MAPPING, MLLMModelType, ModelArch, get_model_arch
    from swift.model.models.tencent import HYV4FlashLoader
    from swift.model.register import ModelLoader
    from swift.template import TEMPLATE_MAPPING, TemplateType

    assert MLLMModelType.hy_v4_flash == 'hy_v4_flash'
    assert TemplateType.hy_v4_flash == 'hy_v4_flash'
    assert 'hy_v4_flash' in MODEL_MAPPING
    assert 'hy_v4_flash' in TEMPLATE_MAPPING

    meta = MODEL_MAPPING['hy_v4_flash']
    assert meta.loader is HYV4FlashLoader
    assert meta.template == 'hy_v4_flash'
    assert meta.architectures == ['HYV4FlashForConditionalGeneration']
    assert meta.model_arch.arch_name == ModelArch.hy_v4_flash
    assert meta.tags == ['vision', 'video']
    model_ids = {m.ms_model_id: m.hf_model_id for g in meta.model_groups for m in g.models}
    assert model_ids['Tencent-Hunyuan/Hy4-flash'] == 'tencent/Hy4-flash'
    assert model_ids['Tencent-Hunyuan/Hy4-flash-FP8'] == 'tencent/Hy4-flash-FP8'

    arch = get_model_arch(ModelArch.hy_v4_flash)
    assert arch.language_model == ['model.language_model', 'lm_head']
    assert arch.vision_tower == ['model.vision_tower']

    fake_cfg = SimpleNamespace(text_config=SimpleNamespace(output_router_logits=True))
    monkeypatch.setattr(ModelLoader, 'get_config', lambda self, model_dir: fake_cfg)
    loader = HYV4FlashLoader.__new__(HYV4FlashLoader)
    loader.attn_impl = None
    out_cfg = loader.get_config('dummy')
    assert loader.attn_impl == 'eager'
    assert out_cfg.text_config.output_router_logits is False


def test_v4_text_thinking_and_system_parity(processor):
    _assert_hf_parity(processor, [{'role': 'user', 'content': 'Hi'}])
    _assert_hf_parity(
        processor,
        [{'role': 'user', 'content': 'Hi'}],
        template_kwargs={'enable_thinking': False},
        jinja_kwargs={'reasoning_effort': 'no_think'},
    )
    _assert_hf_parity(
        processor,
        [{'role': 'user', 'content': 'Hi'}],
        ct_kwargs={'reasoning_effort': 'no_think'},
        jinja_kwargs={'reasoning_effort': 'no_think'},
    )
    _assert_hf_parity(
        processor,
        [{'role': 'system', 'content': 'You are helpful.'}, {'role': 'user', 'content': 'Hi'}],
    )
    _assert_hf_parity(
        processor,
        [{'role': 'system', 'content': 'You are helpful.'}, {'role': 'user', 'content': 'Hi'}],
        template_kwargs={'enable_thinking': False},
        jinja_kwargs={'reasoning_effort': 'no_think'},
    )


def test_v4_train_reasoning_and_multiturn_parity(processor):
    enc_rc, _ = _assert_hf_parity(
        processor,
        [{'role': 'user', 'content': '1+1?'}, {'role': 'assistant', 'reasoning_content': 'step1', 'content': '2'}],
        is_train=True,
    )
    trained = processor.tokenizer.decode([t for t, lab in zip(enc_rc['input_ids'], enc_rc['labels']) if lab != -100])
    assert trained == '<think:opensource>step1</think:opensource>2<｜hy_end:opensource｜>'

    _assert_hf_parity(
        processor,
        [{'role': 'user', 'content': '1+1?'}, {'role': 'assistant', 'reasoning': 'step1', 'content': '2'}],
        is_train=True,
    )
    _assert_hf_parity(
        processor,
        [{'role': 'user', 'content': '1+1?'}, {'role': 'assistant', 'content': '2'}],
        is_train=True,
    )
    _assert_hf_parity(
        processor,
        [{'role': 'user', 'content': '1+1?'}, {'role': 'assistant', 'reasoning_content': 'step1', 'content': '2'}],
        template_kwargs={'enable_thinking': False},
        jinja_kwargs={'reasoning_effort': 'no_think'},
        is_train=True,
    )
    _assert_hf_parity(
        processor,
        [
            {'role': 'user', 'content': 'Q1'},
            {'role': 'assistant', 'reasoning_content': 'T1', 'content': 'A1'},
            {'role': 'user', 'content': 'Q2'},
            {'role': 'assistant', 'reasoning_content': 'T2', 'content': 'A2'},
        ],
        template_kwargs={'loss_scale': 'last_round'},
        is_train=True,
    )
    _assert_hf_parity(
        processor,
        [
            {'role': 'user', 'content': 'Q1'},
            {'role': 'assistant', 'reasoning_content': 'T1', 'content': 'A1'},
            {'role': 'user', 'content': 'Q2'},
        ],
    )
    for key in ('preserve_thinking', 'preserved_thinking'):
        _assert_hf_parity(
            processor,
            [
                {'role': 'user', 'content': 'Q1'},
                {'role': 'assistant', 'reasoning_content': 'T1', 'content': 'A1'},
                {'role': 'user', 'content': 'Q2'},
            ],
            ct_kwargs={key: True},
            jinja_kwargs={'preserved_thinking': True},
        )


def test_v4_jinja_backend_parity(processor):
    from swift.template import get_template

    tmpl = get_template(processor, template_backend='jinja', enable_thinking=False)
    tmpl.set_mode('transformers')
    enc = tmpl.encode({'messages': [{'role': 'user', 'content': 'Hi'}]})
    hf_text = processor.apply_chat_template(
        [{'role': 'user', 'content': 'Hi'}], tokenize=False, add_generation_prompt=True, reasoning_effort='no_think')
    hf_ids = processor(text=[hf_text], return_tensors='pt', add_special_tokens=False)['input_ids'][0].tolist()
    assert enc['input_ids'] == hf_ids

    tmpl_inline = get_template(processor, template_backend='jinja')
    tmpl_inline.set_mode('train')
    enc_inline = tmpl_inline.encode({
        'messages': [
            {'role': 'user', 'content': 'Q'},
            {'role': 'assistant', 'content': '<think:opensource>abc</think:opensource>ans'},
        ],
    })
    hf_inline = processor.apply_chat_template(
        [
            {'role': 'user', 'content': 'Q'},
            {'role': 'assistant', 'reasoning_content': 'abc', 'content': 'ans'},
        ],
        tokenize=False,
        add_generation_prompt=False,
    )
    hf_inline_ids = processor(text=[hf_inline], return_tensors='pt', add_special_tokens=False)['input_ids'][0].tolist()
    assert enc_inline['input_ids'] == hf_inline_ids


def test_v4_image_video_and_mixed_collation_parity(processor, tmp_path):
    from swift.template import get_template

    img1 = Image.new('RGB', (128, 128), color='red')
    img2 = Image.new('RGB', (160, 96), color='blue')
    enc1, hf1 = _assert_hf_parity(
        processor,
        [{'role': 'user', 'content': '<image>What color?'}, {'role': 'assistant', 'content': 'Red'}],
        images=[img1],
        is_train=True,
    )
    torch.testing.assert_close(enc1['pixel_values'], hf1['pixel_values'], rtol=0, atol=0)
    torch.testing.assert_close(enc1['image_grid_thw'], hf1['image_grid_thw'], rtol=0, atol=0)
    for tok_id, lab in zip(enc1['input_ids'], enc1['labels']):
        if tok_id == processor.image_token_id:
            assert lab == -100

    enc2, hf2 = _assert_hf_parity(
        processor,
        [{'role': 'user', 'content': '<image> and <image>'}, {'role': 'assistant', 'content': 'Two'}],
        images=[img1, img2],
        is_train=True,
    )
    torch.testing.assert_close(enc2['pixel_values'], hf2['pixel_values'], rtol=0, atol=0)
    torch.testing.assert_close(enc2['image_grid_thw'], hf2['image_grid_thw'], rtol=0, atol=0)

    # Video from PIL frames and from PNG frame path list
    frames = [Image.new('RGB', (128, 128), color=(i * 50, 0, 0)) for i in range(4)]
    enc_v1, hf_v1 = _assert_hf_parity(
        processor,
        [{'role': 'user', 'content': '<video>Describe'}, {'role': 'assistant', 'content': 'Video'}],
        videos=[frames],
        is_train=True,
    )
    torch.testing.assert_close(enc_v1['pixel_values_videos'], hf_v1['pixel_values_videos'], rtol=0, atol=0)
    torch.testing.assert_close(enc_v1['video_grid_thw'], hf_v1['video_grid_thw'], rtol=0, atol=0)

    frame_paths = []
    for i, frame in enumerate(frames):
        p = tmp_path / f'frame_{i}.png'
        frame.save(p)
        frame_paths.append(str(p))
    tmpl_v2 = get_template(processor)
    tmpl_v2.set_mode('train')
    enc_v2 = tmpl_v2.encode({
        'messages': [{'role': 'user', 'content': '<video>Describe'}, {'role': 'assistant', 'content': 'Video'}],
        'videos': [frame_paths],
    })
    assert enc_v2['input_ids'] == enc_v1['input_ids']
    torch.testing.assert_close(enc_v2['pixel_values_videos'], hf_v1['pixel_values_videos'], rtol=0, atol=0)

    # Mixed text + image collation with 4-channel position_ids
    tmpl = get_template(processor)
    tmpl.set_mode('train')

    class _StubRopeModel:

        def get_rope_index(self, input_ids, mm_token_type_ids=None, image_grid_thw=None, video_grid_thw=None,
                           attention_mask=None):
            bsz, seq_len = input_ids.shape
            pos = torch.arange(seq_len, dtype=torch.long).view(1, 1, seq_len).expand(3, bsz, seq_len).clone()
            return pos, torch.zeros((bsz, 1), dtype=torch.long)

    tmpl.model = _StubRopeModel()
    enc_txt = tmpl.encode({'messages': [{'role': 'user', 'content': 'Hi'}, {'role': 'assistant', 'content': 'Ok'}]})
    batch = tmpl.data_collator([enc_txt, enc1])
    max_len = max(len(enc_txt['input_ids']), len(enc1['input_ids']))
    assert batch['input_ids'].shape == (2, max_len)
    assert batch['mm_token_type_ids'].shape == (2, max_len)
    assert batch['mm_token_type_ids'][0].sum().item() == 0
    assert batch['position_ids'].shape == (4, 2, max_len)


def test_v4_vs_v5_parity(processor):
    twinkle = pytest.importorskip('twinkle')
    assert twinkle is not None
    from swift.dev.builder import build_template
    from swift.dev.config import TemplateConfig
    from swift.dev.template import INFER
    from swift.template import get_template

    v5_proc = copy.copy(processor)
    v5_proc.model_info = copy.copy(processor.model_info)
    v5_proc.model_meta = SimpleNamespace(
        template='hy_v4_flash',
        candidate_templates=['hy_v4_flash'],
        model_type='hy_v4_flash',
        is_multimodal=True,
        tags=['vision', 'video'],
    )
    v4_tmpl = get_template(processor, max_length=4096)
    v5_tmpl = build_template(TemplateConfig(template='hy_v4_flash', max_length=4096), v5_proc)

    msgs = [
        {'role': 'system', 'content': 'Sys'},
        {'role': 'user', 'content': 'Q1'},
        {'role': 'assistant', 'reasoning_content': 'T1', 'content': 'A1'},
    ]
    v4_tmpl.set_mode('train')
    v4_train = v4_tmpl.encode({'messages': copy.deepcopy(msgs)})
    v5_train = v5_tmpl.encode({'messages': copy.deepcopy(msgs)})
    assert v5_train['input_ids'] == v4_train['input_ids']
    assert list(v5_train['labels']) == list(v4_train['labels'])[1:] + [-100]

    v4_tmpl.set_mode('transformers')
    v4_infer = v4_tmpl.encode({'messages': copy.deepcopy(msgs[:2])})
    v5_infer = v5_tmpl.encode({'messages': copy.deepcopy(msgs[:2])}, intent=INFER)
    assert v5_infer['input_ids'] == v4_infer['input_ids']

    img = Image.new('RGB', (128, 128), color='green')
    mm_msgs = [
        {'role': 'user', 'content': '<image>What is this?'},
        {'role': 'assistant', 'content': 'Green'},
    ]
    v4_tmpl.set_mode('train')
    v4_mm = v4_tmpl.encode({'messages': copy.deepcopy(mm_msgs), 'images': [img]})
    v5_mm = v5_tmpl.encode({'messages': copy.deepcopy(mm_msgs), 'images': [img]})
    assert v5_mm['input_ids'] == v4_mm['input_ids']
    assert list(v5_mm['labels']) == list(v4_mm['labels'])[1:] + [-100]
    torch.testing.assert_close(v5_mm['pixel_values'], v4_mm['pixel_values'], rtol=0, atol=0)
