# Copyright (c) ModelScope Contributors. All rights reserved.
import unittest

from swift.template.template_inputs import StdTemplateInputs


class TestStructuredMediaUrls(unittest.TestCase):

    @staticmethod
    def _inputs(blocks, role='user', **kwargs):
        return StdTemplateInputs.from_dict({'messages': [{'role': role, 'content': blocks}], **kwargs})

    def test_empty_urls_rejected(self):
        for key in ('image_url', 'audio_url', 'video_url'):
            for value in (None, '', ' ', {}, {'url': None}, {'url': ''}, {'url': ' '}):
                with self.subTest(key=key, value=value):
                    with self.assertRaisesRegex(ValueError, f'{key} requires a non-empty'):
                        self._inputs([{'type': key, key: value}])

    def test_missing_url_rejected(self):
        with self.assertRaisesRegex(ValueError, 'image_url requires a non-empty'):
            self._inputs([{'type': 'image_url'}])

    def test_valid_urls_preserve_order(self):
        inputs = self._inputs([
            {
                'type': 'image_url',
                'image_url': {
                    'url': 'first.png'
                }
            },
            {
                'type': 'text',
                'text': 'compare'
            },
            {
                'type': 'image_url',
                'image_url': 'second.png'
            },
            {
                'type': 'video_url',
                'video_url': 'clip.mp4'
            },
            {
                'type': 'audio_url',
                'audio_url': {
                    'url': 'speech.wav'
                }
            },
        ])
        self.assertEqual(inputs.messages[0]['content'], '<image>compare<image><video><audio>')
        self.assertEqual(inputs.images, ['first.png', 'second.png'])
        self.assertEqual(inputs.videos, ['clip.mp4'])
        self.assertEqual(inputs.audios, ['speech.wav'])

    def test_invalid_block_does_not_shift_following_image(self):
        with self.assertRaisesRegex(ValueError, 'image_url requires a non-empty'):
            self._inputs([{'type': 'image_url', 'image_url': ''}, {'type': 'image_url', 'image_url': 'second.png'}])

    def test_plain_text_and_native_media_unchanged(self):
        inputs = self._inputs('Explain the literal <image> tag.')
        self.assertEqual(inputs.messages[0]['content'], 'Explain the literal <image> tag.')
        self.assertEqual(inputs.images, [])
        inputs = self._inputs([{'type': 'image'}], images=['example.png'])
        self.assertEqual(inputs.images, ['example.png'])
        self.assertEqual(inputs.messages[0]['content'], '<image>')

    def test_system_media_validation(self):
        with self.assertRaisesRegex(ValueError, 'image_url requires a non-empty'):
            self._inputs([{'type': 'image_url', 'image_url': ''}], role='system')


if __name__ == '__main__':
    unittest.main()
