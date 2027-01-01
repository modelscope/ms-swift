# Copyright (c) ModelScope Contributors. All rights reserved.
"""VL encode/collate parity with legacy: media concatenated (not padded), mRoPE positions per row;
collate cases need one accelerator, engine round-trips are slow."""

import copy
import numpy as np
import pytest
import torch
from types import SimpleNamespace

VL_MODEL = 'Qwen/Qwen2.5-VL-3B-Instruct'
_ENGINE_MODE_CASES = {
    'llava1_5_hf': 'llava-hf/llava-1.5-7b-hf',
    'llava_onevision1_5': 'lmms-lab/LLaVA-OneVision-1.5-4B-Instruct',
    'llava_onevision_hf': 'llava-hf/llava-onevision-qwen2-0.5b-ov-hf',
    'qwen2_5_omni': 'Qwen/Qwen2.5-Omni-3B',
    'qwen2_5_vl': 'Qwen/Qwen2.5-VL-3B-Instruct',
    'qwen2_vl': 'Qwen/Qwen2-VL-2B-Instruct',
    'qwen3_5': 'Qwen/Qwen3.5-0.8B',
}


def _rand_image(sz=56):
    from PIL import Image

    return Image.fromarray((np.random.RandomState(sz).rand(sz, sz, 3) * 255).astype('uint8'))


def _sample(n_img, answer='A cat.'):
    return {
        'messages': [
            {
                'role': 'user',
                'content': '<image>' * n_img + 'What is this?'
            },
            {
                'role': 'assistant',
                'content': answer
            },
        ],
        'images': [_rand_image(56 + 28 * i) for i in range(n_img)],
    }


@pytest.fixture(scope='module')
def vl():
    """(dev Template, legacy train-mode template) for the SAME VL family, independent instances."""
    from swift.dev.builder import build_template
    from swift.dev.config import TemplateConfig
    from swift.model import get_model_processor
    from swift.template import get_template

    _, proc = get_model_processor(VL_MODEL, load_model=False)
    dev = build_template(TemplateConfig(template='qwen2_5_vl', max_length=1024), proc)
    legacy = get_template(proc, template_type='qwen2_5_vl', max_length=1024)
    legacy.set_mode('train')
    return dev, legacy


@pytest.mark.parametrize('legacy', [False, True])
def test_vl_merge_uses_token_masks_and_preserves_gradients(legacy):
    if legacy:
        from swift.template.base import Template
    else:
        from swift.dev.template.base import Template

    class Visual:
        dtype = torch.float32

        def __call__(self, pixels, grid_thw):
            return pixels.mean(dim=1)

    ids = torch.tensor([[8, 0, 7], [7, 8, 0]])
    text = torch.arange(18.).view(2, 3, 3).requires_grad_()
    pixels = torch.arange(84.).view(7, 4, 3).requires_grad_()
    inputs = {
        'input_ids': ids,
        'pixel_values': pixels[:3],
        'image_grid_thw': torch.tensor([[1, 2, 6]]),
        'pixel_values_videos': pixels[3:],
        'video_grid_thw': torch.tensor([[2, 2, 4]]),
    }
    processor = SimpleNamespace(image_processor=SimpleNamespace(merge_size=2))
    config = SimpleNamespace(image_token_id=7, video_token_id=8)

    def pack(tensor):
        if tensor.dtype == torch.bool:
            assert tensor.numel() <= ids.numel()
        return tensor.detach()

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        actual = Template._get_inputs_embeds_hf(text, inputs, Visual(), processor, config)
    # Video comes first in the prompt. Truncation leaves unused rows in both modalities.
    rows = pixels.mean(dim=1)
    expected = torch.stack([rows[3], text[0, 1], rows[0], rows[1], rows[4], text[1, 2]]).view_as(text)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    grad = torch.arange(1., 19.).view_as(text)
    torch.testing.assert_close(
        torch.autograd.grad(actual, (text, pixels), grad),
        torch.autograd.grad(expected, (text, pixels), grad),
        rtol=0,
        atol=0)


def test_vl_train_encode_matches_legacy_bit_exact(vl):
    """input_ids token-strict, pixel_values / image_grid_thw maxdiff 0; labels = legacy shifted."""
    dev, legacy = vl
    le = legacy.encode(_sample(1))
    de = dev.encode(_sample(1))
    assert list(le['input_ids']) == list(de['input_ids']), 'VL input_ids diverged from legacy'
    for k in ('pixel_values', 'image_grid_thw'):
        a, b = torch.as_tensor(le[k]).float(), torch.as_tensor(de[k]).float()
        assert a.shape == b.shape and (a - b).abs().max().item() == 0.0, f'{k} not bit-exact vs legacy'
    assert list(de['labels']) == list(le['labels'][1:]) + [-100]


def test_vl_template_prepares_positions_and_discovers_media(vl):
    dev, _ = vl
    row = dev.encode(_sample(1))
    assert {'pixel_values', 'image_grid_thw'} <= dev.media_keys(row)
    dev.prepare_row(row)
    assert row['position_ids'].dim() == 3 and row['position_ids'].shape[1] == 1


def _collate(dev, samples, padding_free):
    from swift.dev.processor import InputProcessor, processor_kwargs

    ip = InputProcessor(padding_free=padding_free, **processor_kwargs(dev))
    return ip.collate_fn(ip.prepare_inputs([copy.deepcopy(s) for s in samples]))[0]


@pytest.mark.accel(1)  # twinkle to_tensor moves features to the local accelerator
@pytest.mark.parametrize('padding_free', [False, True])
def test_vl_batch_matches_legacy_collator(vl, padding_free):
    """dev processor == legacy _data_collator on media (concat) and mRoPE positions; identical rope
    axes would mean mRoPE silently degraded to 1-D RoPE."""
    dev, legacy = vl
    encoded = [dev.encode(_sample(1)), dev.encode(_sample(2, answer='Two pictures of noise.'))]
    # return_length: legacy's packing_row reads each row's `length`.
    rows = [
        legacy.encode(_sample(1), return_length=True),
        legacy.encode(_sample(2, answer='Two pictures of noise.'), return_length=True),
    ]
    legacy.padding_free = padding_free
    try:
        ref = legacy.data_collator(copy.deepcopy(rows))
    finally:
        legacy.padding_free = False
    out = _collate(dev, encoded, padding_free)

    for k in ('pixel_values', 'image_grid_thw'):
        a, b = torch.as_tensor(ref[k]).float(), out[k].float().cpu()
        assert a.shape == b.shape and (a - b).abs().max().item() == 0.0, f'{k} differs from legacy collate'

    pos = out['position_ids'].cpu()  # [4, B, L]: row 0 text positions, rows 1..3 the mRoPE axes
    assert pos.dim() == 3 and pos.shape[0] == 4, f'expected [4, B, L] mRoPE positions, got {tuple(pos.shape)}'
    ref_rope = ref['position_ids'].cpu()  # legacy hands transformers position_ids[1:] (+ text_position_ids)
    if padding_free:
        assert torch.equal(pos[1:], ref_rope)
        assert torch.equal(pos[0], ref['text_position_ids'].cpu())
    else:
        lengths = [len(r['input_ids']) for r in rows]
        for i, n in enumerate(lengths):
            assert torch.equal(pos[1:, i, :n], ref_rope[:, i, :n]), f'row {i} mRoPE differs from legacy'
            assert torch.equal(pos[0, i, :n], torch.arange(n))
        assert not torch.equal(pos[1], pos[2]), 'rope axes identical: mRoPE degraded to 1-D'


@pytest.mark.slow
@pytest.mark.parametrize('template_type,model_id', sorted(_ENGINE_MODE_CASES.items()))
def test_native_engine_encode_agrees_with_the_full_render(template_type, model_id):
    """The engine prompt (one placeholder per image) must agree with the full inference render it
    was built from; legacy is not a reference for the served ids."""
    from swift.dev.builder import build_template
    from swift.dev.config import TemplateConfig
    from swift.dev.template import ENGINE, INFER
    from swift.model import get_model_processor

    if template_type == 'qwen3_5':
        import inspect
        from qwen_vl_utils.vision_process import fetch_image

        if 'image_patch_size' not in inspect.signature(fetch_image).parameters:
            pytest.skip('installed qwen-vl-utils lacks Qwen3.5 image_patch_size support')
    _, processor = get_model_processor(model_id, load_model=False)
    dev = build_template(TemplateConfig(template=template_type, max_length=8192), processor)
    prompt = {'messages': _sample(2)['messages'][:1], 'images': _sample(2)['images']}
    encoded = dev.encode_prompt(copy.deepcopy(prompt))
    expanded = dev.encode(copy.deepcopy(prompt), intent=INFER)['input_ids']
    engine = dev.encode(copy.deepcopy(prompt), intent=ENGINE)['input_ids']
    assert encoded['input_ids'] == expanded
    assert list(encoded['engine_input_ids']) == list(engine)
    from swift.dev.template import MediaBundle

    # one placeholder per image: the engine expands it itself, so a prompt carrying the expanded form
    # (or a stale count) is a wrong prompt
    dev._check_engine_placeholders(list(engine), MediaBundle(images=MediaBundle.from_sources(encoded).images))


def test_vl_encode_prompt_checks_one_placeholder_per_image(vl):
    from swift.dev.template import MediaBundle

    dev, _ = vl
    prompt = dev.encode_prompt({'messages': _sample(2)['messages'][:1], 'images': _sample(2)['images']})
    assert len(MediaBundle.from_sources(prompt).images) == 2
    with pytest.raises(ValueError, match='image placeholder'):
        dev._check_engine_placeholders(
            list(prompt['engine_input_ids']), MediaBundle(images=MediaBundle.from_sources(prompt).images[:1]))


@pytest.mark.accel(1)  # twinkle to_tensor moves features to the local accelerator
def test_vl_single_row_keeps_the_batch_axis(vl):
    """twinkle hands a lone row to the model uncollated; HF reads a 2-D ``[4, L]`` as 4 rows of text
    positions, so the per-row mRoPE positions must already be ``[4, 1, L]``."""
    dev, _ = vl
    encoded = dev.encode(_sample(1))
    out = _collate(dev, [encoded], padding_free=False)
    assert tuple(out['position_ids'].shape) == (4, 1, len(encoded['input_ids']))


@pytest.mark.slow
def test_vl_rollout_encode_preserves_image_refs(vl, tmp_path):
    """Serving-engine rollouts carry engine-loaded media (engines reject raw paths/URLs) while the
    transformers engine keeps the original refs; the caller's row is never mutated."""
    from PIL import Image

    dev, _ = vl
    path = str(tmp_path / 'a.png')
    source = _rand_image()
    source.save(path)
    images = [path, {'bytes': None, 'path': path}]
    prompt = {'messages': [{'role': 'user', 'content': '<image><image>What is this?'}], 'images': images}
    encoded = dev.encode(prompt, add_generation_prompt=True)  # default serving engine (vllm)
    assert prompt['images'] is images and images == [path, {'bytes': None, 'path': path}]
    # serving view: one loaded PIL image per ref, pixel-identical to the caller's source
    assert len(encoded['images']) == len(images)
    for loaded in encoded['images']:
        assert isinstance(loaded, Image.Image)
        assert np.array_equal(np.asarray(loaded.convert('RGB')), np.asarray(source.convert('RGB')))
    # transformers keeps the original refs (preserve_trajectory; expanded features carry the pixels)
    tf_prompt = {
        'messages': [{
            'role': 'user',
            'content': '<image><image>What is this?'
        }],
        'images': [path, {
            'bytes': None,
            'path': path
        }]
    }
    tf_encoded = dev.encode(tf_prompt, add_generation_prompt=True, engine='transformers')
    assert tf_encoded['images'] == [path, {'bytes': None, 'path': path}]
    # a training encode leaves the row alone
    row = dict(_sample(1), images=[path])
    dev.encode(row)
    assert row['images'] == [path]


@pytest.mark.accel(1)  # twinkle to_tensor moves features to the local accelerator
def test_mixed_image_text_batch_fills_missing_mm_token_type_ids():
    """A mixed image+text batch must collate without KeyError: prepare_inputs fills missing
    mm_token_type_ids on text rows with zeros, matching legacy's batch padding."""
    from swift.dev.processor import InputProcessor

    ip = InputProcessor()
    # image rows carry mm_token_type_ids (non-zero where the image token sits); text rows do not.
    img_a = {'input_ids': [10, 151655, 12], 'labels': [-100, -100, 12], 'mm_token_type_ids': torch.tensor([0, 1, 0])}
    txt = {'input_ids': [10, 11], 'labels': [-100, 11]}
    img_b = {
        'input_ids': [10, 151655, 151655, 12],
        'labels': [-100, -100, -100, 12],
        'mm_token_type_ids': torch.tensor([0, 1, 1, 0]),
    }
    prepared = ip.prepare_inputs([dict(img_a), dict(txt), dict(img_b), dict(txt)])

    # every row now carries mm_token_type_ids, length == its own input_ids (legacy fill semantics)
    for row in prepared:
        assert row.get('mm_token_type_ids') is not None
        assert len(row['mm_token_type_ids']) == len(row['input_ids'])
    # the filled text rows are all-zero (padding value 0 == "not a multimodal token")
    assert int(prepared[1]['mm_token_type_ids'].sum()) == 0
    assert int(prepared[3]['mm_token_type_ids'].sum()) == 0
    # the real image rows are untouched
    assert int(prepared[0]['mm_token_type_ids'].sum()) == 1

    # and the collate stage no longer KeyErrors on the union index
    collated = ip.collate_fn(prepared)
    mm = collated[0]['mm_token_type_ids'] if isinstance(collated, list) else collated['mm_token_type_ids']
    assert torch.as_tensor(mm).shape[0] == 4, 'mm_token_type_ids should pad to the full batch of 4'


@pytest.mark.accel(1)  # twinkle to_tensor moves features to the local accelerator
def test_all_text_batch_leaves_no_mm_token_type_ids():
    """A pure-text batch must NOT gain a phantom mm_token_type_ids: the fill only fires when the
    field is present on some-but-not-all rows."""
    from swift.dev.processor import InputProcessor

    ip = InputProcessor()
    txt = {'input_ids': [10, 11], 'labels': [-100, 11]}
    prepared = ip.prepare_inputs([dict(txt), dict(txt)])
    assert all(row.get('mm_token_type_ids') is None for row in prepared)
