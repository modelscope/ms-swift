# Copyright (c) ModelScope Contributors. All rights reserved.
"""WeMM-Video processor-only parity: the swift template must reproduce the checkpoint's own
`WeMMProcessor` token ids and media tensors for text/image/audio/video/video-audio rows."""
import numpy as np
import pytest
import torch
from PIL import Image

MODEL = 'WeChat-Vision/WeMM-Video-2B'


@pytest.fixture(scope='module')
def we_mm():
    pytest.importorskip('soundfile')
    pytest.importorskip('scipy')
    pytest.importorskip('torchcodec')
    from swift.model import get_model_processor
    from swift.template import get_template
    try:
        _, processor = get_model_processor(MODEL, load_model=False)
    except Exception as e:  # noqa: BLE001 -- a missing cached processor is an artifact hole, not a fail
        pytest.skip(f'WeMM processor not available: {e}')
    return processor, get_template(processor)


@pytest.fixture(scope='module')
def media(tmp_path_factory):
    import soundfile as sf
    av = pytest.importorskip('av')
    root = tmp_path_factory.mktemp('wemm_media')
    image_path = root / 'image.png'
    Image.new('RGB', (64, 64), (255, 0, 0)).save(image_path)

    sr = 16000
    t = np.arange(sr * 2) / sr
    audio_path = root / 'audio.wav'
    sf.write(audio_path, (0.1 * np.sin(2 * np.pi * 440 * t)).astype(np.float32), sr)

    video_path = root / 'video.mp4'
    with av.open(str(video_path), 'w') as container:
        vstream = container.add_stream('mpeg4', rate=4)
        vstream.width, vstream.height, vstream.pix_fmt = 64, 64, 'yuv420p'
        astream = container.add_stream('aac', rate=sr)
        astream.layout = 'mono'
        for i in range(12):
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
    return {'image': str(image_path), 'audio': str(audio_path), 'video': str(video_path)}


def _check(processor, template, messages, extra=None, **kwargs):
    official = processor.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=True,
        return_tensors='pt',
        add_generation_prompt=True,
        enable_thinking=False,
        **kwargs,
    )
    encoded = template.encode({'messages': messages, **(extra or {})})
    assert encoded['input_ids'] == official['input_ids'][0].tolist()
    for key in ('pixel_values', 'image_grid_thw', 'pixel_values_videos', 'video_grid_thw', 'audio_feature'):
        if key in official:
            assert torch.equal(encoded[key], official[key]), key
    return encoded


def test_text_and_image(we_mm, media):
    processor, template = we_mm
    template.set_mode('transformers')
    _check(processor, template, [{'role': 'user', 'content': 'hello'}])
    _check(processor, template,
           [{
               'role': 'user',
               'content': [{
                   'type': 'image',
                   'image': media['image']
               }, {
                   'type': 'text',
                   'text': 'what?'
               }],
           }])


def test_audio(we_mm, media):
    processor, template = we_mm
    template.set_mode('transformers')
    _check(processor, template,
           [{
               'role': 'user',
               'content': [{
                   'type': 'audio',
                   'audio': media['audio']
               }, {
                   'type': 'text',
                   'text': 'transcribe'
               }],
           }])


def test_video_and_video_audio(we_mm, media):
    processor, template = we_mm
    template.set_mode('transformers')
    _check(processor, template,
           [{
               'role': 'user',
               'content': [{
                   'type': 'video',
                   'video': media['video']
               }, {
                   'type': 'text',
                   'text': 'describe'
               }],
           }])
    _check(
        processor,
        template,
        [{
            'role':
            'user',
            'content': [{
                'type': 'video',
                'video': media['video'],
                'use_audio_in_video': True
            }, {
                'type': 'text',
                'text': 'describe the scene and speech'
            }],
        }],
        extra={'chat_template_kwargs': {
            'use_audio_in_video': True
        }},
    )


def test_interleaved_media_order(we_mm, media):
    processor, template = we_mm
    template.set_mode('transformers')
    # Video-audio blocks carry audio tokens of their own; interleaving them with standalone audio
    # must keep every placeholder expansion and the audio segment order aligned.
    _check(
        processor,
        template,
        [{
            'role':
            'user',
            'content': [
                {
                    'type': 'audio',
                    'audio': media['audio']
                },
                {
                    'type': 'video',
                    'video': media['video'],
                    'use_audio_in_video': True
                },
                {
                    'type': 'image',
                    'image': media['image']
                },
                {
                    'type': 'audio',
                    'audio': media['audio']
                },
                {
                    'type': 'text',
                    'text': 'compare'
                },
            ],
        }],
        extra={'chat_template_kwargs': {
            'use_audio_in_video': True
        }},
    )


def test_training_labels_masks_media(we_mm, media):
    processor, template = we_mm
    template.set_mode('train')
    messages = [{
        'role': 'user',
        'content': [{
            'type': 'audio',
            'audio': media['audio']
        }, {
            'type': 'text',
            'text': 'transcribe'
        }],
    }, {
        'role': 'assistant',
        'content': 'a tone',
    }]
    official = processor.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=True,
        return_tensors='pt',
        add_generation_prompt=False,
        enable_thinking=False)
    encoded = template.encode({'messages': messages})
    assert encoded['input_ids'] == official['input_ids'][0].tolist()
    trained = [token for token in encoded['labels'] if token != -100]
    assert processor.tokenizer.decode(trained) == '<think>\n\n</think>\n\na tone<|im_end|>\n'
    media_ids = {
        processor.tokenizer.convert_tokens_to_ids(token)
        for token in ('<|audio_pad|>', '<|audio_start|>', '<|audio_end|>', '<|vision_start|>', '<|vision_end|>')
    }
    assert not media_ids.intersection(trained)
