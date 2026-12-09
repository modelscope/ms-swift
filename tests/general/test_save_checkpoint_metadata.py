# Copyright (c) ModelScope Contributors. All rights reserved.
import json
import os
import tempfile
import unittest

from swift.model.utils import save_checkpoint


class _DummyProcessor:

    def save_pretrained(self, output_dir: str) -> None:
        with open(os.path.join(output_dir, 'tokenizer_config.json'), 'w') as f:
            json.dump({'tokenizer_class': 'DummyTokenizer'}, f)


class _DummyModel:

    def __init__(self, model_dir: str):
        self.model_dir = model_dir

    def save_pretrained(self, output_dir: str, **kwargs) -> None:
        with open(os.path.join(output_dir, 'generation_config.json'), 'w') as f:
            json.dump({'source': 'model_save_pretrained'}, f)


class TestSaveCheckpointMetadata(unittest.TestCase):

    def test_copies_generation_config_and_metadata_when_model_is_none(self):
        with tempfile.TemporaryDirectory() as src_dir, tempfile.TemporaryDirectory() as out_dir:
            gen_cfg = {'eos_token_id': [151645, 151643], 'do_sample': True, 'temperature': 0.7}
            with open(os.path.join(src_dir, 'generation_config.json'), 'w') as f:
                json.dump(gen_cfg, f)
            with open(os.path.join(src_dir, 'chat_template.jinja'), 'w') as f:
                f.write('{{ messages }}')
            with open(os.path.join(src_dir, 'configuration.json'), 'w') as f:
                json.dump({'framework': 'pytorch'}, f)

            save_checkpoint(None, _DummyProcessor(), out_dir, model_dirs=[src_dir])

            with open(os.path.join(out_dir, 'generation_config.json')) as f:
                self.assertEqual(json.load(f), gen_cfg)
            with open(os.path.join(out_dir, 'chat_template.jinja')) as f:
                self.assertEqual(f.read(), '{{ messages }}')
            with open(os.path.join(out_dir, 'configuration.json')) as f:
                self.assertEqual(json.load(f), {'framework': 'pytorch'})

    def test_does_not_overwrite_existing_generation_config_when_model_is_none(self):
        with tempfile.TemporaryDirectory() as src_dir, tempfile.TemporaryDirectory() as out_dir:
            with open(os.path.join(src_dir, 'generation_config.json'), 'w') as f:
                json.dump({'source': 'base'}, f)
            with open(os.path.join(out_dir, 'generation_config.json'), 'w') as f:
                json.dump({'source': 'custom'}, f)

            save_checkpoint(None, _DummyProcessor(), out_dir, model_dirs=[src_dir])

            with open(os.path.join(out_dir, 'generation_config.json')) as f:
                self.assertEqual(json.load(f), {'source': 'custom'})

    def test_model_save_pretrained_path_unchanged(self):
        with tempfile.TemporaryDirectory() as src_dir, tempfile.TemporaryDirectory() as out_dir:
            with open(os.path.join(src_dir, 'generation_config.json'), 'w') as f:
                json.dump({'source': 'base'}, f)

            save_checkpoint(_DummyModel(src_dir), _DummyProcessor(), out_dir, model_dirs=[src_dir])

            with open(os.path.join(out_dir, 'generation_config.json')) as f:
                self.assertEqual(json.load(f), {'source': 'model_save_pretrained'})

    def test_handles_missing_files_and_none_model_dir_gracefully(self):
        with tempfile.TemporaryDirectory() as src_dir, tempfile.TemporaryDirectory() as out_dir:
            save_checkpoint(None, _DummyProcessor(), out_dir, model_dirs=[None, src_dir])
            self.assertFalse(os.path.exists(os.path.join(out_dir, 'generation_config.json')))
            self.assertTrue(os.path.exists(os.path.join(out_dir, 'tokenizer_config.json')))


if __name__ == '__main__':
    unittest.main()
