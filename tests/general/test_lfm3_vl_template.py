# Copyright (c) ModelScope Contributors. All rights reserved.
import base64
import numpy as np
import os
import tempfile
import unittest
from PIL import Image
from types import SimpleNamespace
from unittest import mock

from swift.template.template_inputs import StdTemplateInputs
from swift.template.templates.liquid import LFM3VLTemplate
from swift.template.vision_utils import load_video_hf


class TestLFM3VLTemplateVllm(unittest.TestCase):

    @staticmethod
    def _make_template(mode='vllm', fps=None, default_fps=2.0):
        template = object.__new__(LFM3VLTemplate)
        template.mode = mode
        template.fps = fps
        template.processor = SimpleNamespace(video_processor=SimpleNamespace(fps=default_fps))
        return template

    def test_placeholder_tokens_declared(self):
        self.assertEqual(LFM3VLTemplate.placeholder_tokens, ['<|image|>', '<|video|>'])

    def test_vllm_frame_list(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = []
            for i in range(4):
                path = os.path.join(tmpdir, f'f{i}.png')
                Image.fromarray(np.full((32, 48, 3), i * 40, dtype=np.uint8)).save(path)
                paths.append(path)
            template = self._make_template(mode='vllm', fps=4.0)
            inputs = StdTemplateInputs(messages=[], videos=[paths])
            out = template.replace_tag('video', 0, inputs)

        self.assertEqual(out, ['<|vision_start|><|video|><|vision_end|>'])
        frames, meta = inputs.videos[0]
        self.assertIsInstance(frames, np.ndarray)
        self.assertEqual(frames.shape, (4, 32, 48, 3))
        self.assertEqual(frames.dtype, np.uint8)
        self.assertEqual(
            meta,
            {
                'fps': 4.0,
                'duration': 1.0,
                'total_num_frames': 4,
                'frames_indices': [0, 1, 2, 3],
                'do_sample_frames': False,
            },
        )
        self.assertEqual(inputs.mm_processor_kwargs, {})

    def test_vllm_video_file_and_fps(self):
        from transformers.video_utils import VideoMetadata

        fake_frames = np.zeros((10, 32, 48, 3), dtype=np.uint8)
        fake_meta = VideoMetadata(total_num_frames=10, fps=5.0, duration=2.0, frames_indices=None)
        template = self._make_template(mode='vllm', fps=3.0)
        inputs = StdTemplateInputs(messages=[], videos=['clip.mp4'])
        with mock.patch('swift.template.templates.liquid.load_video_hf', return_value=([fake_frames], [fake_meta])):
            out = template.replace_tag('video', 0, inputs)

        self.assertEqual(out, ['<|vision_start|><|video|><|vision_end|>'])
        frames, meta = inputs.videos[0]
        self.assertIs(frames, fake_frames)
        self.assertIs(type(meta), dict)
        self.assertTrue(meta['do_sample_frames'])
        self.assertEqual(meta['frames_indices'], list(range(10)))
        self.assertEqual(inputs.mm_processor_kwargs, {'fps': 3.0})

    def test_vllm_mixed_frame_list_and_video_file(self):
        fake_frames = np.zeros((6, 16, 16, 3), dtype=np.uint8)
        fake_meta = {'total_num_frames': 6, 'fps': 3.0, 'duration': 2.0, 'frames_indices': np.arange(6)}
        with tempfile.TemporaryDirectory() as tmpdir:
            frame_paths = []
            for i in range(2):
                path = os.path.join(tmpdir, f'f{i}.png')
                Image.fromarray(np.full((16, 16, 3), i * 50, dtype=np.uint8)).save(path)
                frame_paths.append(path)
            template = self._make_template(mode='vllm', fps=4.0)
            inputs = StdTemplateInputs(messages=[], videos=[frame_paths, 'clip.mp4'])
            with mock.patch('swift.template.templates.liquid.load_video_hf', return_value=([fake_frames], [fake_meta])):
                template.replace_tag('video', 0, inputs)
                template.replace_tag('video', 1, inputs)

        _, meta0 = inputs.videos[0]
        _, meta1 = inputs.videos[1]
        self.assertFalse(meta0['do_sample_frames'])
        self.assertEqual(meta0['fps'], 4.0)
        self.assertTrue(meta1['do_sample_frames'])
        self.assertEqual(meta1['frames_indices'], list(range(6)))
        self.assertEqual(inputs.mm_processor_kwargs, {'fps': 4.0})

    def test_vllm_caller_kwargs_precedence(self):
        fake_frames = np.zeros((6, 16, 16, 3), dtype=np.uint8)
        fake_meta = {'total_num_frames': 6, 'fps': 3.0, 'duration': 2.0, 'frames_indices': list(range(6))}
        for caller_kwargs in (
            {
                'num_frames': 4
            },
            {
                'fps': 1.5
            },
            {
                'videos_kwargs': {
                    'num_frames': 4
                }
            },
            {
                'videos_kwargs': {
                    'fps': 1.5
                }
            },
        ):
            with self.subTest(caller_kwargs=caller_kwargs):
                template = self._make_template(mode='vllm', fps=6.0)
                inputs = StdTemplateInputs(messages=[], videos=['clip.mp4'], mm_processor_kwargs=dict(caller_kwargs))
                with mock.patch(
                        'swift.template.templates.liquid.load_video_hf', return_value=([fake_frames], [fake_meta])):
                    template.replace_tag('video', 0, inputs)
                self.assertEqual(inputs.mm_processor_kwargs, caller_kwargs)

    def test_unsupported_serving_backends_raise(self):
        for mode in ('sglang', 'lmdeploy'):
            with self.subTest(mode=mode):
                template = self._make_template(mode=mode)
                inputs = StdTemplateInputs(messages=[], videos=['clip.mp4'])
                with self.assertRaises(NotImplementedError):
                    template.replace_tag('video', 0, inputs)

    def test_load_video_hf_data_uri_and_bytes(self):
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


if __name__ == '__main__':
    unittest.main()
