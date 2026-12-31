# Copyright (c) ModelScope Contributors. All rights reserved.
"""L1 multimodal alignment: dev template train expansion vs vLLM's real serving processor.

CPU only, no model weights. Each case compares two renders of the same sample:
  * prompt token ids: template expansion (train / INFER) vs vLLM re-expanding the engine placeholders;
  * image tensors: ``pixel_values`` / ``image_grid_thw``. vLLM normalizes on device by default, so
    ``mm_device_do_normalize=False`` pins the processor's own normalized pixels for comparison;
  * audio tensors: Omni keeps Whisper's padded layout in train while vLLM packs valid frames; compare
    packed features, ``feature_attention_mask`` and ``audio_feature_lengths`` per waveform.
"""
import copy
import numpy as np
import pytest
import torch
from PIL import Image

pytestmark = pytest.mark.slow

VL_MODEL = 'Qwen/Qwen2.5-VL-3B-Instruct'
OMNI2_MODEL = 'Qwen/Qwen2.5-Omni-3B'
OMNI3_MODEL = 'Qwen/Qwen3-Omni-30B-A3B-Instruct'


@pytest.fixture(autouse=True)
def _audio_backend(monkeypatch):
    monkeypatch.setenv('SWIFT_AUDIO_LOAD_BACKEND', 'soundfile_pyav')


@pytest.fixture(scope='module')
def templates():
    cache = {}

    def get(template_type, model_id):
        key = (template_type, model_id)
        if key not in cache:
            from swift.dev.builder import build_template
            from swift.dev.config import TemplateConfig
            from swift.model import get_model_processor

            try:
                _, processor = get_model_processor(model_id, load_model=False)
            except Exception as e:  # noqa: BLE001 -- a missing cached model processor is an artifact skip
                pytest.skip(f'processor unavailable for {model_id}: {type(e).__name__}: {e}')
            # A template-construction error is a product regression, not a missing artifact: let it fail.
            cache[key] = build_template(TemplateConfig(template=template_type, max_length=2048), processor)
        return cache[key]

    return get


@pytest.fixture(scope='module')
def vllm_processors():
    cache = {}

    def get(model_id):
        if model_id not in cache:
            try:
                from vllm.config import ModelConfig
                from vllm.multimodal import MULTIMODAL_REGISTRY
            except ImportError:
                pytest.skip('ENV: vLLM is not installed')
            try:
                config = ModelConfig(
                    model_id, trust_remote_code=True, dtype='auto', seed=0, mm_device_do_normalize=False)
                cache[model_id] = MULTIMODAL_REGISTRY.create_processor(config)
            except Exception as e:  # noqa: BLE001
                pytest.skip(f'vLLM processor unavailable for {model_id}: {type(e).__name__}: {e}')
        return cache[model_id]

    return get


def _encode_both(dev, vllm_processor, sample):
    train = dev.encode(copy.deepcopy(sample))
    prompt = dev.encode_prompt(copy.deepcopy(sample), backend='vllm', add_generation_prompt=True)
    mm_data = {}
    for plural, singular in (('images', 'image'), ('videos', 'video'), ('audios', 'audio')):
        media = prompt.get(plural)
        if media:
            mm_data[singular] = media[0] if len(media) == 1 else media
    mm_items = vllm_processor.info.parse_mm_data(mm_data)
    result = vllm_processor(
        list(prompt['engine_input_ids']),
        mm_items=mm_items,
        hf_processor_mm_kwargs=prompt.get('mm_processor_kwargs') or {})
    expected = list(train['input_ids'])
    assert list(prompt['input_ids']) == expected, 'expanded prompt ids differ from the train render'
    assert list(result['prompt_token_ids']) == expected, 'vLLM processor ids differ from the train render'
    return train, result['mm_kwargs'].get_data()


def _assert_tensor_equal(name, train_value, vllm_value):
    train_t = torch.as_tensor(train_value)
    vllm_t = torch.as_tensor(vllm_value)
    assert train_t.shape == vllm_t.shape, f'{name}: shape {tuple(train_t.shape)} != {tuple(vllm_t.shape)}'
    if train_t.dtype.is_floating_point or vllm_t.dtype.is_floating_point:
        # Train may keep float32 values that are already bf16-exact; compare at bf16 so a genuinely
        # different normalization still fails.
        train_t, vllm_t = train_t.to(torch.bfloat16), vllm_t.to(torch.bfloat16)
    assert torch.equal(train_t, vllm_t), f'{name}: values differ'


def _mask_rows(mask):
    if isinstance(mask, (list, tuple)):
        return [torch.as_tensor(row).reshape(-1) for row in mask]
    mask = torch.as_tensor(mask)
    if mask.ndim == 1:
        return [mask]
    return [mask[i].reshape(-1) for i in range(mask.shape[0])]


def _assert_audio_aligned(train, tensors):
    mask = torch.as_tensor(train['feature_attention_mask'])
    lengths = mask.sum(-1).long()
    if 'audio_feature_lengths' in tensors:
        assert torch.equal(torch.as_tensor(tensors['audio_feature_lengths']).long(), lengths)
    if 'feature_attention_mask' in tensors:
        found_rows = _mask_rows(tensors['feature_attention_mask'])
        train_rows = _mask_rows(mask)
        assert len(found_rows) == len(train_rows) == lengths.numel()
        for i, (found_row, train_row) in enumerate(zip(found_rows, train_rows)):
            n = int(lengths[i])
            assert found_row.numel() >= n, f'audio {i}: mask length {found_row.numel()} < {n}'
            assert torch.equal(found_row[:n].float(), train_row[:n].float()), f'audio {i}: mask prefix differs'
            assert not bool(found_row[n:].any()), f'audio {i}: vLLM mask has frames past its length'
            assert not bool(train_row[n:].any()), f'audio {i}: train mask has frames past its length'
    key = 'input_audio_features' if 'input_audio_features' in tensors else 'input_features'
    if key in tensors:
        features = torch.as_tensor(train['input_features'])
        expected = torch.cat([features[i, :, :int(lengths[i])] for i in range(features.shape[0])], dim=-1)
        found = torch.as_tensor(tensors[key])
        expected = expected.to(found.dtype)
        assert found.shape == expected.shape, f'audio features: {tuple(found.shape)} != {tuple(expected.shape)}'
        assert torch.equal(found, expected), 'audio features differ outside the padded frames'


@pytest.mark.parametrize('template_type,model_id', [
    ('qwen2_5_vl', VL_MODEL),
    ('qwen2_5_omni', OMNI2_MODEL),
    ('qwen3_omni', OMNI3_MODEL),
])
def test_image_aligns_with_vllm_processor(templates, vllm_processors, template_type, model_id):
    dev = templates(template_type, model_id)
    rng = np.random.RandomState(0)
    image = Image.fromarray((rng.rand(56, 56, 3) * 255).astype('uint8'))
    sample = {
        'messages': [{
            'role': 'user',
            'content': '<image>Describe the image.'
        }],
        'images': [image],
    }
    train, tensors = _encode_both(dev, vllm_processors(model_id), sample)
    for key in ('pixel_values', 'image_grid_thw'):
        assert key in tensors, f'vLLM processor produced no {key}'
        _assert_tensor_equal(f'{template_type}.{key}', train[key], tensors[key])


def _write_wav(path, seconds, sr=16000):
    import soundfile as sf

    t = np.arange(int(round(seconds * sr))) / sr
    wav = (0.1 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    sf.write(str(path), wav, sr)
    return str(path)


def _write_video(path, frames=12, sr=16000):
    av = pytest.importorskip('av')
    with av.open(str(path), 'w') as container:
        vstream = container.add_stream('mpeg4', rate=4)
        vstream.width, vstream.height, vstream.pix_fmt = 64, 64, 'yuv420p'
        astream = container.add_stream('aac', rate=sr)
        astream.layout = 'mono'
        for i in range(frames):
            frame = av.VideoFrame.from_ndarray(np.full((64, 64, 3), i * 20, dtype=np.uint8), format='rgb24')
            for packet in vstream.encode(frame):
                container.mux(packet)
            chunk = (0.1 * np.sin(2 * np.pi * 440 * np.arange(sr // 4) / sr)).astype(np.float32)[None, :]
            aframe = av.AudioFrame.from_ndarray(chunk, format='fltp', layout='mono')
            aframe.sample_rate = sr
            for packet in astream.encode(aframe):
                container.mux(packet)
        for packet in vstream.encode():
            container.mux(packet)
        for packet in astream.encode():
            container.mux(packet)
    return str(path)


@pytest.mark.parametrize('template_type,model_id', [
    ('qwen2_5_omni', OMNI2_MODEL),
    ('qwen3_omni', OMNI3_MODEL),
])
@pytest.mark.parametrize(
    'durations', [
        (1.0, ),
        (1.0, 1.203),
    ], ids=['single', 'multi_non_hop'])
def test_omni_audio_aligns_with_vllm_processor(templates, vllm_processors, tmp_path, template_type, model_id,
                                               durations):
    dev = templates(template_type, model_id)
    audios = [_write_wav(tmp_path / f'a{i}.wav', seconds) for i, seconds in enumerate(durations)]
    sample = {
        'messages': [{
            'role': 'user',
            'content': '<audio>' * len(audios) + 'Describe the audio.'
        }],
        'audios': audios,
    }
    train, tensors = _encode_both(dev, vllm_processors(model_id), sample)
    _assert_audio_aligned(train, tensors)


@pytest.mark.parametrize('template_type,model_id,media_kind', [
    ('qwen2_5_vl', VL_MODEL, 'image'),
    ('qwen2_5_omni', OMNI2_MODEL, 'audio'),
])
def test_media_pads_are_never_supervised_and_engine_fold_reverses(templates, tmp_path, template_type, model_id,
                                                                  media_kind):
    """Expanded media pad tokens stay out of the loss and the engine placeholder fold is reversible.

    A training row whose response is short must not supervise any pad token (labels are shifted, so
    ``labels[i - 1]`` predicts ``ids[i]``), and collapsing the expanded run back to one placeholder
    per media item must leave every text/special token untouched.
    """
    dev = templates(template_type, model_id)
    answer = 'The answer is 4.'
    if media_kind == 'image':
        rng = np.random.RandomState(0)
        image = Image.fromarray((rng.rand(56, 56, 3) * 255).astype('uint8'))
        sample = {
            'messages': [
                {
                    'role': 'user',
                    'content': '<image>Describe the image.'
                },
                {
                    'role': 'assistant',
                    'content': answer
                },
            ],
            'images': [image],
        }
    else:
        audio = _write_wav(tmp_path / 'a0.wav', 1.0)
        sample = {
            'messages': [
                {
                    'role': 'user',
                    'content': '<audio>Describe the audio.'
                },
                {
                    'role': 'assistant',
                    'content': answer
                },
            ],
            'audios': [audio],
        }
    train = dev.encode(copy.deepcopy(sample))
    prompt_only = {
        'messages': [{
            'role': 'user',
            'content': sample['messages'][0]['content']
        }],
        media_kind + 's': [image if media_kind == 'image' else audio],
    }
    expanded = dev.encode(copy.deepcopy(prompt_only), add_generation_prompt=True)
    prompt = dev.encode_prompt(copy.deepcopy(prompt_only), backend='vllm', add_generation_prompt=True)
    ids, labels = list(train['input_ids']), list(train['labels'])
    prompt_ids = list(expanded['input_ids'])
    assert list(prompt['input_ids']) == prompt_ids
    pad_id = dev._media_token_ids()[media_kind]
    pads = [i for i, token in enumerate(ids) if token == pad_id]
    assert pads, f'{template_type}: no expanded {media_kind} pad tokens in the train render'
    assert all(labels[i - 1] == -100 for i in pads if i > 0), \
        f'{template_type}: a supervised label predicts a {media_kind} pad token'
    assert all(label != pad_id for label in labels if label != -100), \
        f'{template_type}: a {media_kind} pad token id is itself a label target'
    if train.get('loss_scale') is not None:
        assert all(scale == 0 for label, scale in zip(labels, train['loss_scale']) if label == -100)
    supervised = dev.tokenizer.decode([label for label in labels if label != -100], skip_special_tokens=True)
    assert answer in supervised and pad_id not in [label for label in labels if label != -100]
    # engine fold: one placeholder per media item, every non-pad token identical to the train render
    engine = list(prompt['engine_input_ids'])
    assert engine.count(pad_id) == 1, f'{template_type}: engine prompt has {engine.count(pad_id)} placeholders'
    assert [token for token in engine if token != pad_id] == [token for token in prompt_ids if token != pad_id]


def test_engine_prompt_audio_placeholders_are_checked(templates, tmp_path):
    from swift.dev.template import MediaBundle

    dev = templates('qwen2_5_omni', OMNI2_MODEL)
    audios = [_write_wav(tmp_path / f'a{i}.wav', 1.0) for i in range(2)]
    sample = {
        'messages': [{
            'role': 'user',
            'content': '<audio><audio>Describe the audio.'
        }],
        'audios': audios,
    }
    prompt = dev.encode_prompt(copy.deepcopy(sample), backend='vllm')
    media = MediaBundle.from_sources(prompt)
    token = dev._media_token_ids()['audio']
    assert list(prompt['engine_input_ids']).count(token) == 2
    with pytest.raises(ValueError, match='audio placeholder'):
        dev._check_engine_placeholders(list(prompt['engine_input_ids']), MediaBundle(audios=media.audios[:1]))
    # A video carrying its own soundtrack adds no AUDIO placeholder: the video placeholder owns it.
    dev._check_engine_placeholders([token],
                                   MediaBundle(videos=('v', ), audios=('a', 'v-a')),
                                   mm_processor_kwargs={'use_audio_in_video': True})
    with pytest.raises(ValueError, match='audio placeholder'):
        dev._check_engine_placeholders([token],
                                       MediaBundle(videos=('v', ), audios=('a', 'v-a', 'extra')),
                                       mm_processor_kwargs={'use_audio_in_video': True})


def test_audio_placeholder_expectation_hook_is_template_neutral():
    from swift.dev.template import MediaBundle
    from swift.dev.template.base import Template
    from swift.dev.template.families.qwen import Qwen2_5OmniTemplate

    media = MediaBundle(videos=('v', ), audios=('a', ))
    base = object.__new__(Template)
    assert base._expected_engine_audio_placeholders(media, {'use_audio_in_video': True}) == 1

    omni = object.__new__(Qwen2_5OmniTemplate)
    omni.use_audio_in_video = True
    assert omni._expected_engine_audio_placeholders(media) == 0
    assert omni._expected_engine_audio_placeholders(media, {'use_audio_in_video': False}) == 1
    omni._media_token_ids = lambda: {'audio': 1}
    with pytest.raises(ValueError, match='negative audio placeholder expectation'):
        omni._check_engine_placeholders([1], MediaBundle(videos=('v1', 'v2'), audios=('a', )))


@pytest.mark.parametrize('template_type,model_id', [
    ('qwen2_5_omni', OMNI2_MODEL),
    ('qwen3_omni', OMNI3_MODEL),
])
def test_engine_prompt_video_audio_respects_use_audio_in_video(monkeypatch, tmp_path, template_type, model_id):
    """A video with USE_AUDIO_IN_VIDEO emits a video placeholder only, not a separate audio placeholder;
    all serving backends must accept that sample (mm_processor_kwargs is dropped outside vLLM mode)."""
    from swift.dev.builder import build_template
    from swift.dev.config import TemplateConfig
    from swift.dev.template import MediaBundle
    from swift.model import get_model_processor

    monkeypatch.setenv('USE_AUDIO_IN_VIDEO', '1')
    try:
        _, processor = get_model_processor(model_id, load_model=False)
    except Exception as e:  # noqa: BLE001 -- missing cached processor is an artifact skip
        pytest.skip(f'processor unavailable for {model_id}: {type(e).__name__}: {e}')
    dev = build_template(TemplateConfig(template=template_type, max_length=2048), processor)
    assert dev.use_audio_in_video is True
    video = _write_video(tmp_path / 'video.mp4')
    sample = {
        'messages': [{
            'role': 'user',
            'content': '<video>Describe the video.'
        }],
        'videos': [video],
    }
    token = dev._media_token_ids()['audio']
    for backend in ('vllm', 'sglang', 'lmdeploy'):
        prompt = dev.encode_prompt(copy.deepcopy(sample), backend=backend)
        media = MediaBundle.from_sources(prompt)
        assert media.videos and media.audios
        assert list(prompt['engine_input_ids']).count(token) == 0, (
            f'{template_type}/{backend}: use_audio_in_video still emitted a separate audio placeholder')
