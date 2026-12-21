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


def test_encode_prompt_vllm_preserves_video_tuple_and_fps(processor, tmp_path, monkeypatch):
    av = pytest.importorskip('av')
    monkeypatch.setenv('FPS', '4')
    path = str(tmp_path / 'clip.mp4')
    with av.open(path, 'w') as container:
        stream = container.add_stream('mpeg4', rate=10)
        stream.width, stream.height, stream.pix_fmt = 96, 64, 'yuv420p'
        for i in range(16):
            frame = av.VideoFrame.from_ndarray(np.full((64, 96, 3), i * 12, dtype=np.uint8), format='rgb24')
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    frame_paths = []
    for i in range(4):
        frame_path = str(tmp_path / f'f{i}.png')
        Image.fromarray(np.full((64, 96, 3), i * 30, dtype=np.uint8)).save(frame_path)
        frame_paths.append(frame_path)

    template = _template(processor)
    prompt = template.encode_prompt(
        {
            'messages': [{
                'role': 'user',
                'content': f'<video><video>{QUERY}'
            }],
            'videos': [frame_paths, path],
        },
        backend='vllm',
    )
    assert prompt['engine_input_ids'].count(processor.video_token_id) == 2
    assert len(prompt['videos']) == 2
    frames0, meta0 = prompt['videos'][0]
    frames1, meta1 = prompt['videos'][1]
    assert isinstance(frames0, np.ndarray) and frames0.shape == (4, 64, 96, 3)
    assert meta0['do_sample_frames'] is False and meta0['fps'] == 4.0 and meta0['frames_indices'] == [0, 1, 2, 3]
    assert isinstance(frames1, np.ndarray) and frames1.ndim == 4 and frames1.shape[-1] == 3
    assert type(meta1) is dict and meta1['do_sample_frames'] is True
    assert prompt['mm_processor_kwargs']['fps'] == 4.0


def _make_v5_vllm_template(fps=None, default_fps=2.0):
    from types import SimpleNamespace

    from swift.dev.template.families.liquid import LFM3VLTemplate

    template = object.__new__(LFM3VLTemplate)
    template.fps = fps
    template.processor = SimpleNamespace(video_processor=SimpleNamespace(fps=default_fps))
    return template


def test_v5_vllm_frame_list_contract(tmp_path):
    from swift.dev.template.base import _rendering
    from swift.dev.template.inputs import StdTemplateInputs

    paths = []
    for i in range(4):
        path = str(tmp_path / f'f{i}.png')
        Image.fromarray(np.full((32, 48, 3), i * 40, dtype=np.uint8)).save(path)
        paths.append(path)

    template = _make_v5_vllm_template(fps=4.0)
    inputs = StdTemplateInputs(messages=[], videos=[paths])
    with _rendering('vllm'):
        out = template.replace_tag('video', 0, inputs)
    assert out == ['<|vision_start|><|video|><|vision_end|>']
    frames, meta = inputs.videos[0]
    assert isinstance(frames, np.ndarray) and frames.shape == (4, 32, 48, 3) and frames.dtype == np.uint8
    assert meta == {
        'fps': 4.0,
        'duration': 1.0,
        'total_num_frames': 4,
        'frames_indices': [0, 1, 2, 3],
        'do_sample_frames': False,
    }
    assert 'fps' not in inputs.mm_processor_kwargs


def test_v5_vllm_video_file_normalizes_metadata_and_fps(monkeypatch):
    from transformers.video_utils import VideoMetadata

    from swift.dev.template.base import _rendering
    from swift.dev.template.families import liquid as liquid_mod
    from swift.dev.template.inputs import StdTemplateInputs

    fake_frames = np.zeros((10, 32, 48, 3), dtype=np.uint8)
    fake_meta = VideoMetadata(total_num_frames=10, fps=5.0, duration=2.0, frames_indices=None)
    monkeypatch.setattr(liquid_mod, 'load_video_hf', lambda videos: ([fake_frames], [fake_meta]))

    template = _make_v5_vllm_template(fps=3.0)
    inputs = StdTemplateInputs(messages=[], videos=['clip.mp4'])
    with _rendering('vllm'):
        out = template.replace_tag('video', 0, inputs)
    assert out == ['<|vision_start|><|video|><|vision_end|>']
    frames, meta = inputs.videos[0]
    assert frames is fake_frames
    assert type(meta) is dict
    assert meta['do_sample_frames'] is True
    assert meta['total_num_frames'] == 10 and meta['fps'] == 5.0
    assert meta['frames_indices'] == list(range(10))
    assert inputs.mm_processor_kwargs == {'fps': 3.0}


@pytest.mark.parametrize(
    'caller_kwargs',
    [
        {
            'num_frames': 8
        },
        {
            'fps': 1.5
        },
        {
            'videos_kwargs': {
                'num_frames': 8
            }
        },
        {
            'videos_kwargs': {
                'fps': 1.5
            }
        },
    ],
)
def test_v5_vllm_fps_env_does_not_clobber_caller_mm_kwargs(caller_kwargs, monkeypatch):
    from swift.dev.template.base import _rendering
    from swift.dev.template.families import liquid as liquid_mod
    from swift.dev.template.inputs import StdTemplateInputs

    fake_frames = np.zeros((8, 16, 16, 3), dtype=np.uint8)
    fake_meta = {'total_num_frames': 8, 'fps': 4.0, 'duration': 2.0, 'frames_indices': np.arange(8)}
    monkeypatch.setattr(liquid_mod, 'load_video_hf', lambda videos: ([fake_frames], [fake_meta]))

    template = _make_v5_vllm_template(fps=6.0)
    inputs = StdTemplateInputs(messages=[], videos=['clip.mp4'], mm_processor_kwargs=dict(caller_kwargs))
    with _rendering('vllm'):
        template.replace_tag('video', 0, inputs)
    _, meta = inputs.videos[0]
    assert meta['frames_indices'] == list(range(8))
    assert inputs.mm_processor_kwargs == caller_kwargs


@pytest.mark.parametrize('mode', ['sglang', 'lmdeploy'])
def test_v5_unsupported_serving_backends_raise_for_video(mode):
    from swift.dev.template.base import _rendering
    from swift.dev.template.inputs import StdTemplateInputs

    template = _make_v5_vllm_template()
    inputs = StdTemplateInputs(messages=[], videos=['clip.mp4'])
    with _rendering(mode):
        with pytest.raises(NotImplementedError, match=mode):
            template.replace_tag('video', 0, inputs)


@pytest.mark.parametrize('as_data_uri', [True, False])
def test_v5_load_video_hf_materializes_and_cleans_data_uri_and_bytes(as_data_uri, monkeypatch):
    import base64
    import os
    import transformers.video_utils as video_utils

    from swift.dev.template.media import load_video_hf

    payload = b'fake-mp4-container-bytes'
    video_input = f'data:video/mp4;base64,{base64.b64encode(payload).decode()}' if as_data_uri else payload
    seen = {}

    def fake_load_video(path, backend='pyav'):
        seen['path'] = path
        assert os.path.isfile(path)
        with open(path, 'rb') as f:
            assert f.read() == payload
        return np.zeros((2, 8, 8, 3), dtype=np.uint8), {'total_num_frames': 2, 'fps': 2.0}

    monkeypatch.setattr(video_utils, 'load_video', fake_load_video)
    videos, metadatas = load_video_hf([video_input])
    assert len(videos) == 1 and videos[0].shape == (2, 8, 8, 3)
    assert metadatas[0]['total_num_frames'] == 2
    assert not os.path.exists(seen['path'])
