# Copyright (c) ModelScope Contributors. All rights reserved.
import base64
import numpy as np
import os
import tempfile
import torch
import unittest
from PIL import Image
from types import SimpleNamespace
from unittest import mock

from swift.infer_engine.infer_client import InferClient
from swift.infer_engine.protocol import InferRequest, RequestConfig
from swift.template import get_template
from swift.template.vision_utils import load_video_hf


class _StubTokenizer:
    eos_token = '<|im_end|>'
    eos_token_id = 1
    pad_token = '<|pad|>'
    pad_token_id = 0
    bos_token = '<|startoftext|>'
    bos_token_id = 2
    model_max_length = 4096
    all_special_tokens = [
        '<|pad|>', '<|im_end|>', '<|startoftext|>', '<|vision_start|>', '<|vision_end|>', '<|image|>', '<|video|>'
    ]
    chat_template = None

    def __init__(self):
        self._vocab = {tok: i for i, tok in enumerate(self.all_special_tokens)}

    def encode(self, text, add_special_tokens=False):
        ids = []
        for token in text.split():
            if token not in self._vocab:
                self._vocab[token] = len(self._vocab)
            ids.append(self._vocab[token])
        return ids or [3]

    def __call__(self, text, **kwargs):
        return {'input_ids': self.encode(text)}

    def convert_tokens_to_ids(self, token):
        return self._vocab.get(token, None)

    def decode(self, ids, skip_special_tokens=False):
        return ''


class _StubProcessor:

    def __init__(self, default_fps: float = 2.0):
        self.tokenizer = _StubTokenizer()
        self.video_processor = SimpleNamespace(fps=default_fps)
        self.model_info = SimpleNamespace(
            config=SimpleNamespace(), task_type='causal_lm', max_model_len=4096, is_multimodal=True, model_dir=None)
        self.model_meta = SimpleNamespace(template='lfm3_vl', is_multimodal=True)


class TestLFM3VLTemplateVllm(unittest.TestCase):

    @staticmethod
    def _make_template(mode='vllm', fps=None, default_fps=2.0):
        env_patch = {'FPS': str(fps)} if fps is not None else {}
        with mock.patch.dict(os.environ, env_patch, clear=False):
            if fps is None:
                os.environ.pop('FPS', None)
            template = get_template(_StubProcessor(default_fps=default_fps), template_type='lfm3_vl')
        template.set_mode(mode)
        return template

    def test_v4_public_encode_and_infer_request_mm_processor_kwargs(self):
        fake_frames = np.zeros((10, 32, 48, 3), dtype=np.uint8)
        fake_meta = {'total_num_frames': 10, 'fps': 5.0, 'duration': 2.0, 'frames_indices': np.arange(10)}
        template = self._make_template(mode='vllm', fps=4.0)

        # Public Template.encode(dict) with caller videos_kwargs.num_frames must not be clobbered by FPS.
        caller_kwargs = {'videos_kwargs': {'num_frames': 4}}
        sample = {
            'messages': [{
                'role': 'user',
                'content': '<video>Describe the clip.'
            }],
            'videos': ['clip.mp4'],
            'mm_processor_kwargs': caller_kwargs,
        }
        with mock.patch('swift.template.templates.liquid.load_video_hf', return_value=([fake_frames], [fake_meta])):
            encoded = template.encode(sample)
        self.assertEqual(encoded['mm_processor_kwargs'], caller_kwargs)
        _, meta = encoded['videos'][0]
        self.assertTrue(meta['do_sample_frames'])
        self.assertEqual(meta['frames_indices'], list(range(10)))

        # Public InferRequest(..., mm_processor_kwargs=...) flows through Template.encode and InferClient.
        req = InferRequest(
            messages=[{
                'role': 'user',
                'content': '<video>Describe the clip.'
            }],
            videos=['clip.mp4'],
            mm_processor_kwargs={'num_frames': 6},
        )
        with mock.patch('swift.template.templates.liquid.load_video_hf', return_value=([fake_frames], [fake_meta])):
            encoded_req = template.encode(req)
        self.assertEqual(encoded_req['mm_processor_kwargs'], {'num_frames': 6})

        empty_req = InferRequest(messages=[{'role': 'user', 'content': 'hello'}])
        client_payload = InferClient._prepare_request_data('lfm3', empty_req, RequestConfig())
        self.assertNotIn('mm_processor_kwargs', client_payload)

    def test_vllm_fps_merges_cleanly_with_engine_num_frames(self):
        from transformers.video_utils import VideoMetadata

        fake_frames = np.zeros((12, 32, 48, 3), dtype=np.uint8)
        fake_meta = VideoMetadata(total_num_frames=12, fps=4.0, duration=3.0, frames_indices=None)
        template = self._make_template(mode='vllm', fps=3.0)
        sample = {
            'messages': [{
                'role': 'user',
                'content': '<video>Describe.'
            }],
            'videos': ['clip.mp4'],
        }
        with mock.patch('swift.template.templates.liquid.load_video_hf', return_value=([fake_frames], [fake_meta])):
            encoded = template.encode(sample)

        req_kwargs = encoded['mm_processor_kwargs']
        self.assertEqual(req_kwargs, {'videos_kwargs': {'fps': 3.0, 'num_frames': None}})

        try:
            from vllm.config.multimodal import MultiModalConfig
            from vllm.multimodal.processing.context import _resolve_mm_processor_kwargs
        except ImportError:
            return

        supported = {'videos_kwargs': {'fps', 'num_frames', 'size', 'do_sample_frames'}}
        for engine_kwargs in (
            {
                'videos_kwargs': {
                    'num_frames': 4,
                    'size': {
                        'shortest_edge': 1024,
                        'longest_edge': 262144
                    }
                }
            },
            {
                'num_frames': 4
            },
        ):
            with self.subTest(engine_kwargs=engine_kwargs):
                merged = MultiModalConfig(mm_processor_kwargs=engine_kwargs).merge_mm_processor_kwargs(req_kwargs)
                resolved = _resolve_mm_processor_kwargs(merged, supported_mm_processor_kwargs=supported)
                self.assertEqual(resolved['videos_kwargs']['fps'], 3.0)
                self.assertIsNone(resolved['videos_kwargs']['num_frames'])
                if 'videos_kwargs' in engine_kwargs and 'size' in engine_kwargs['videos_kwargs']:
                    self.assertEqual(resolved['videos_kwargs']['size'], engine_kwargs['videos_kwargs']['size'])

    def test_vllm_decoded_video_array_tensor_and_frame_list(self):
        template = self._make_template(mode='vllm', fps=4.0)
        arr_thwc = np.zeros((4, 32, 48, 3), dtype=np.uint8)
        tensor_tchw = torch.zeros((4, 3, 32, 48), dtype=torch.uint8)

        with tempfile.TemporaryDirectory() as tmpdir:
            frame_paths = []
            for i in range(2):
                path = os.path.join(tmpdir, f'f{i}.png')
                Image.fromarray(np.full((32, 48, 3), i * 50, dtype=np.uint8)).save(path)
                frame_paths.append(path)

            encoded = template.encode({
                'messages': [{
                    'role': 'user',
                    'content': '<video><video><video>Describe.'
                }],
                'videos': [arr_thwc, tensor_tchw, frame_paths],
            })

        self.assertEqual(len(encoded['videos']), 3)
        for idx, expected_len in ((0, 4), (1, 4), (2, 2)):
            frames, meta = encoded['videos'][idx]
            self.assertIsInstance(frames, np.ndarray)
            self.assertEqual(frames.shape, (expected_len, 32, 48, 3))
            self.assertEqual(
                meta,
                {
                    'fps': 4.0,
                    'duration': expected_len / 4.0,
                    'total_num_frames': expected_len,
                    'frames_indices': list(range(expected_len)),
                    'do_sample_frames': False,
                },
            )
        self.assertEqual(encoded.get('mm_processor_kwargs', {}), {})

        # Fallback when load_video_hf itself returns transformers' [None] * T metadata for a decoded input.
        with mock.patch(
                'swift.template.templates.liquid.load_video_hf', return_value=([arr_thwc], [[None] * len(arr_thwc)])):
            encoded_fallback = template.encode({
                'messages': [{
                    'role': 'user',
                    'content': '<video>Describe.'
                }],
                'videos': ['decoded_proxy'],
            })
        frames_fb, meta_fb = encoded_fallback['videos'][0]
        self.assertEqual(frames_fb.shape, (4, 32, 48, 3))
        self.assertFalse(meta_fb['do_sample_frames'])
        self.assertEqual(meta_fb['total_num_frames'], 4)

    def test_load_video_hf_data_uri_bytes_and_youtube(self):
        payload = b'fake-mp4-container-bytes'
        data_uri = f'data:video/mp4;base64,{base64.b64encode(payload).decode()}'
        for video_input in (data_uri, payload):
            with self.subTest(is_str=isinstance(video_input, str)):
                seen = {}

                def fake_load_video(path, backend='pyav'):
                    seen['path'] = path
                    self.assertTrue(os.path.isfile(path))
                    with open(path, 'rb') as f:
                        self.assertEqual(f.read(), payload)
                    return np.zeros((2, 8, 8, 3), dtype=np.uint8), {'total_num_frames': 2, 'fps': 2.0}

                with mock.patch('transformers.video_utils.load_video', side_effect=fake_load_video):
                    videos, metadatas = load_video_hf([video_input])

                self.assertEqual(len(videos), 1)
                self.assertEqual(videos[0].shape, (2, 8, 8, 3))
                self.assertEqual(metadatas[0]['total_num_frames'], 2)
                self.assertFalse(os.path.exists(seen['path']))

        yt_url = 'https://www.youtube.com/watch?v=dQw4w9WgXcQ'
        with mock.patch('swift.template.vision_utils.local_video_path') as mock_local, mock.patch(
                'transformers.video_utils.load_video',
                return_value=(np.zeros((2, 8, 8, 3), dtype=np.uint8), {
                    'total_num_frames': 2,
                    'fps': 2.0
                })) as mock_hf_load:
            videos, _ = load_video_hf([yt_url])
        mock_local.assert_not_called()
        mock_hf_load.assert_called_once()
        self.assertEqual(mock_hf_load.call_args[0][0], yt_url)
        self.assertEqual(videos[0].shape, (2, 8, 8, 3))

    def test_unsupported_serving_backends_raise(self):
        for mode in ('sglang', 'lmdeploy'):
            with self.subTest(mode=mode):
                template = self._make_template(mode=mode)
                with self.assertRaises(NotImplementedError):
                    template.encode({
                        'messages': [{
                            'role': 'user',
                            'content': '<video>Describe.'
                        }],
                        'videos': ['clip.mp4'],
                    })


if __name__ == '__main__':
    unittest.main()
