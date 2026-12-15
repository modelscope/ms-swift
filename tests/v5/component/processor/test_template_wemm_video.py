# Copyright (c) ModelScope Contributors. All rights reserved.
"""WeMM-Video processor-only parity: the dev template must reproduce the checkpoint's own
`WeMMProcessor` token ids and media tensors for text/image/audio/video/video-audio rows."""
import copy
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
    pytest.importorskip('av')
    from swift.dev.builder import build_template
    from swift.dev.builder.template import build_processor_from_ref
    from swift.dev.config import TemplateConfig
    from swift.dev.template.spec import ModelInfo, ModelRef

    try:
        processor = build_processor_from_ref(
            ModelRef(MODEL), ModelInfo('bfloat16', 'causal_lm', None, 'wemm_video', True))
    except Exception as e:  # noqa: BLE001 -- a missing cached processor is an artifact hole, not a fail
        pytest.skip(f'WeMM processor not available: {e}')
    template = build_template(TemplateConfig(template='wemm_video', max_length=4096), processor)
    return processor, template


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


def _check(processor, template, messages, extra=None):
    official = processor.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=True,
        return_tensors='pt',
        add_generation_prompt=True,
        enable_thinking=False,
    )
    encoded = template.encode({'messages': copy.deepcopy(messages), **(extra or {})})
    assert encoded['input_ids'] == official['input_ids'][0].tolist()
    for key in ('pixel_values', 'image_grid_thw', 'pixel_values_videos', 'video_grid_thw', 'audio_feature'):
        if key in official:
            assert torch.equal(torch.as_tensor(encoded[key]), official[key]), key
    return encoded


def test_text_and_image(we_mm, media):
    processor, template = we_mm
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


def test_infer_encode_keeps_engine_snapshot(we_mm, media):
    """Inference encoding renders the serving-format placeholder snapshot while the model row
    keeps the fully expanded audio block and its Whisper features."""
    processor, template = we_mm
    encoded = template.encode(
        {
            'messages': [{
                'role':
                'user',
                'content': [{
                    'type': 'audio',
                    'audio': media['audio']
                }, {
                    'type': 'text',
                    'text': 'transcribe'
                }],
            }],
        },
        add_generation_prompt=True)
    assert encoded['audio_feature'] is not None
    assert len(encoded['engine_input_ids']) < len(encoded['input_ids'])
    assert encoded['engine_input_ids'].count(processor.tokenizer.convert_tokens_to_ids('<|audio_pad|>')) == 1


def test_video_and_video_audio(we_mm, media):
    processor, template = we_mm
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
    encoded = template.encode({'messages': copy.deepcopy(messages)})
    assert encoded['input_ids'] == official['input_ids'][0].tolist()
    trained = [token for token in encoded['labels'] if token != -100]
    assert processor.tokenizer.decode(trained) == 'a tone<|im_end|>\n'
    media_ids = {
        processor.tokenizer.convert_tokens_to_ids(token)
        for token in ('<|audio_pad|>', '<|audio_start|>', '<|audio_end|>', '<|vision_start|>', '<|vision_end|>')
    }
    assert not media_ids.intersection(trained)


def test_position_ids_match_checkpoint_rope_index(we_mm, media):
    """The template computes mRoPE without owning a model; it must match the checkpoint's own
    ``Qwen3_5Model.get_rope_index`` for a mixed image/video/audio row."""
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    from types import SimpleNamespace

    from swift.dev.model.loader.wemm import _compat_use_kernelized_func

    processor, template = we_mm
    encoded = template.encode({
        'messages': [{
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
                    'type': 'text',
                    'text': 'compare'
                },
            ],
        }],
        'chat_template_kwargs': {
            'use_audio_in_video': True
        },
    })
    with _compat_use_kernelized_func():
        model_cls = get_class_from_dynamic_module('modeling_wemm.WeMMVideoForConditionalGeneration',
                                                  processor.model_info.model_dir)
    modeling_module = __import__(model_cls.__module__, fromlist=['Qwen3_5Model'])
    expected, _ = modeling_module.Qwen3_5Model.get_rope_index(
        SimpleNamespace(config=processor.model_info.config),
        input_ids=torch.tensor(encoded['input_ids'])[None],
        image_grid_thw=torch.as_tensor(encoded['image_grid_thw']),
        video_grid_thw=torch.as_tensor(encoded['video_grid_thw']),
        attention_mask=torch.tensor(encoded['attention_mask'])[None],
    )
    position_ids = encoded['position_ids']
    assert position_ids.shape == (4, 1, len(encoded['input_ids']))
    assert torch.equal(position_ids[1:], expected)
    assert torch.equal(position_ids[0], torch.arange(len(encoded['input_ids'])).expand(1, -1))


def test_input_processor_collates_media(we_mm, media):
    """v5 batches media payloads through ``_data_collator_mm_data``: audio segments concat on dim 0
    and positions keep their [4, B, L] mRoPE layout."""
    from swift.dev.processor import InputProcessor, processor_kwargs

    _, template = we_mm
    rows = [
        template.encode({
            'messages': [{
                'role':
                'user',
                'content': [{
                    'type': 'audio',
                    'audio': media['audio']
                }, {
                    'type': 'text',
                    'text': 'transcribe'
                }],
            }, {
                'role': 'assistant',
                'content': 'ok',
            }],
        }),
        template.encode({
            'messages': [{
                'role':
                'user',
                'content': [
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
                        'type': 'text',
                        'text': 'describe'
                    },
                ],
            }, {
                'role': 'assistant',
                'content': 'ok',
            }],
            'chat_template_kwargs': {
                'use_audio_in_video': True
            },
        }),
    ]
    ip = InputProcessor(padding_free=False, **processor_kwargs(template))
    batch = ip.collate_fn(ip.prepare_inputs([copy.deepcopy(r) for r in rows]))[0]
    assert batch['audio_feature'].shape[0] == sum(row['audio_feature'].shape[0] for row in rows)
    assert batch['position_ids'].shape[0] == 4 and batch['position_ids'].shape[1] == 2
    assert batch['pixel_values'].shape[0] == rows[1]['pixel_values'].shape[0]
    assert batch['pixel_values_videos'].shape[0] == rows[1]['pixel_values_videos'].shape[0]


def test_loader_prepares_config_and_meta_model(we_mm):
    """The dev loader prepares the remote config under transformers 5.x and builds the
    architecture on meta without loading weights."""
    from accelerate import init_empty_weights

    from swift.dev.model.loader import get_model_loader

    processor, _ = we_mm
    model_dir = processor.model_info.model_dir
    loader = get_model_loader('wemm_video').from_model_dir(model_dir)
    config, prepared = loader.prepare(model_dir, trust_remote_code=True, torch_dtype=torch.bfloat16)
    assert prepared.tokenizer.convert_tokens_to_ids('<|audio_pad|>') == 248076
    with init_empty_weights(include_buffers=False):
        model = loader.build_model_from_config(config, prepared, attn_implementation='eager')
    assert type(model).__name__ == 'WeMMVideoForConditionalGeneration'
