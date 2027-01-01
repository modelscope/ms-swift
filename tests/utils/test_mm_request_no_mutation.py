# Copyright (c) ModelScope Contributors. All rights reserved.
import base64
import os
import tempfile
import unittest

from PIL import Image

from swift.infer_engine.protocol import CompletionRequest


class TestMultiModalRequestNoMutation(unittest.TestCase):

    def test_caller_list_is_not_mutated(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            image_path = os.path.join(tmp_dir, 'pixel.png')
            Image.new('RGB', (1, 1), color=(255, 0, 0)).save(image_path)
            audio_path = os.path.join(tmp_dir, 'clip.wav')
            with open(audio_path, 'wb') as f:
                f.write(b'RIFFfake')

            images = [image_path]
            audios = [audio_path]
            videos = ['https://example.com/video.mp4']
            req = CompletionRequest(model='model', prompt='prompt', images=images, audios=audios, videos=videos)

            self.assertEqual(images, [image_path])
            self.assertEqual(audios, [audio_path])
            self.assertEqual(videos, ['https://example.com/video.mp4'])

            with open(image_path, 'rb') as f:
                expected_image = base64.b64encode(f.read()).decode('utf-8')
            with open(audio_path, 'rb') as f:
                expected_audio = base64.b64encode(f.read()).decode('utf-8')
            self.assertEqual(req.images, [expected_image])
            self.assertEqual(req.audios, [expected_audio])
            self.assertEqual(req.videos, videos)

    def test_str_and_tuple_inputs(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            image_path = os.path.join(tmp_dir, 'pixel.png')
            Image.new('RGB', (1, 1), color=(0, 0, 255)).save(image_path)
            req = CompletionRequest(model='model', prompt='prompt', images=(image_path,))
            self.assertEqual(len(req.images), 1)
            self.assertTrue(req.images[0])
            req2 = CompletionRequest(model='model', prompt='prompt', images=image_path)
            self.assertEqual(req2.images, req.images)


if __name__ == '__main__':
    unittest.main()
