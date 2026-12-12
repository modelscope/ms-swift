# Copyright (c) ModelScope Contributors. All rights reserved.
"""LFM3-VL video: the ``lfm3_vl`` template must expand each ``<|video|>`` exactly as ``Lfm3VlProcessor``
does for the official chat template -- per temporal patch ``<t seconds><|vision_start|><|video|>*n<|vision_end|>``
-- for a list of frames (timestamped at ``FPS``, not resampled) and for a video file (sampled by the
processor), with identical pixels and grids and the video tokens kept out of the loss."""
import numpy as np
import pytest
import torch
from PIL import Image

MODEL = 'LiquidAI/LFM3-VL-2B'
QUERY = 'What happens in the video?'
RESPONSE = 'Nothing happens.'


@pytest.fixture(scope='module')
def processor():
    from swift.dev.builder.template import build_processor_from_ref
    from swift.dev.template.spec import ModelInfo, ModelRef
    try:
        return build_processor_from_ref(ModelRef(MODEL), ModelInfo('bfloat16', 'causal_lm', None, 'lfm3_vl', True))
    except Exception as e:  # noqa: BLE001 -- a missing cached processor is an artifact hole, not a fail
        pytest.skip(f'LFM3-VL processor not available (model/processor download): {e}')


def _template(processor):
    from swift.dev.builder import build_template
    from swift.dev.config import TemplateConfig

    # Built per test: `FPS` is read when the template is built.
    return build_template(TemplateConfig(template='lfm3_vl', max_length=4096), processor)


def _official(processor, videos, **kwargs):
    messages = [
        {
            'role': 'user',
            'content': [{
                'type': 'video'
            }, {
                'type': 'text',
                'text': QUERY
            }]
        },
        {
            'role': 'assistant',
            'content': RESPONSE
        },
    ]
    text = processor.apply_chat_template(messages, tokenize=False)
    return processor(text=[text], videos=videos, return_tensors='pt', **kwargs)


def _check(processor, encoded, expected):
    assert encoded['input_ids'] == expected['input_ids'][0].tolist()
    torch.testing.assert_close(encoded['pixel_values_videos'], expected['pixel_values_videos'], rtol=0, atol=0)
    torch.testing.assert_close(encoded['video_grid_thw'], expected['video_grid_thw'], rtol=0, atol=0)
    # Only the assistant turn is trained: no video token or timestamp is in the loss.
    trained = processor.tokenizer.decode([t for t in encoded['labels'] if t != -100])
    assert trained.replace('<think></think>', '').strip() == RESPONSE + '<|im_end|>'


def test_frame_list_is_timestamped_at_fps(processor, tmp_path, monkeypatch):
    monkeypatch.setenv('FPS', '4')
    rng = np.random.RandomState(0)
    frames = [(rng.rand(64, 96, 3) * 255).astype('uint8') for _ in range(8)]
    paths = []
    for i, frame in enumerate(frames):
        paths.append(str(tmp_path / f'f{i:02d}.png'))
        Image.fromarray(frame).save(paths[-1])
    encoded = _template(processor).encode({
        'messages': [{
            'role': 'user',
            'content': f'<video>{QUERY}'
        }, {
            'role': 'assistant',
            'content': RESPONSE
        }],
        'videos': [paths],
    })
    expected = _official(
        processor, [torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)],
        video_metadata=[{
            'fps': 4.0,
            'duration': 2.0,
            'total_num_frames': 8,
            'frames_indices': list(range(8))
        }],
        do_sample_frames=False)
    _check(processor, encoded, expected)
    # 8 frames at 4 fps -> 4 temporal patches, each timestamped at the mean of its two frames.
    text = processor.tokenizer.decode(encoded['input_ids'])
    assert [f'<{t} seconds>' in text for t in ('0.1', '0.6', '1.1', '1.6')] == [True] * 4


def test_video_file_is_sampled_by_processor(processor, tmp_path, monkeypatch):
    av = pytest.importorskip('av')
    from transformers.video_utils import load_video

    monkeypatch.delenv('FPS', raising=False)
    path = str(tmp_path / 'clip.mp4')
    with av.open(path, 'w') as container:
        stream = container.add_stream('mpeg4', rate=10)
        stream.width, stream.height, stream.pix_fmt = 96, 64, 'yuv420p'
        for i in range(20):
            frame = av.VideoFrame.from_ndarray(np.full((64, 96, 3), i * 12, dtype=np.uint8), format='rgb24')
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    encoded = _template(processor).encode({
        'messages': [{
            'role': 'user',
            'content': f'<video>{QUERY}'
        }, {
            'role': 'assistant',
            'content': RESPONSE
        }],
        'videos': [path],
    })
    frames, metadata = load_video(path, backend='pyav')
    expected = _official(processor, [torch.from_numpy(frames).permute(0, 3, 1, 2)], video_metadata=[metadata])
    _check(processor, encoded, expected)
