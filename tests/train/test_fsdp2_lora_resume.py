# Copyright (c) ModelScope Contributors. All rights reserved.
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from swift.pipelines.train import tuner


class TestFsdp2LoraResume(unittest.TestCase):

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.checkpoint = Path(self.directory.name)
        self.shards = self.checkpoint / 'pytorch_model_fsdp_0'
        self.shards.mkdir()
        (self.shards / '.metadata').touch()
        self.args = SimpleNamespace(
            fsdp=['full_shard', 'auto_wrap'],
            fsdp_config={'fsdp_version': 2},
            tuner_backend='peft',
            tuner_type='lora',
            use_swift_lora=False,
            resume_from_checkpoint=str(self.checkpoint),
            resume_only_model=False,
            adapters=[],
            is_adapter=True,
            use_liger_kernel=False,
            use_galore=False,
            model_type='qwen2_5')

    def test_sharded_resume_builds_adapter_without_loading_peft_weights(self):
        base = Mock()
        prepared = Mock()
        prepared.parameters.return_value = []
        with patch.object(tuner, 'prepare_adapter', return_value=prepared) as prepare, \
                patch.object(tuner.Swift, 'from_pretrained') as load, \
                patch.object(tuner, 'is_deepspeed_zero3_enabled', return_value=False), \
                patch.object(tuner, 'apply_model_prepare_hooks', side_effect=lambda args, model: model):
            actual = tuner.TunerMixin.prepare_model(self.args, base)
        self.assertIs(actual, prepared)
        base.requires_grad_.assert_called_once_with(False)
        prepare.assert_called_once_with(self.args, base, template=None, train_dataset=None, task_type=None)
        load.assert_not_called()
        self.assertEqual(self.args.resume_from_checkpoint, str(self.checkpoint))

    def test_other_modes_keep_existing_dispatch(self):
        cases = [
            dict(fsdp=[]),
            dict(fsdp_config={'fsdp_version': 1}),
            dict(tuner_backend='unsloth'),
            dict(tuner_type='adalora'),
            dict(use_swift_lora=True),
            dict(resume_only_model=True),
            dict(resume_from_checkpoint=None),
            dict(adapters=['adapter'])
        ]
        for overrides in cases:
            with self.subTest(overrides=overrides):
                args = SimpleNamespace(**(vars(self.args) | overrides))
                self.assertFalse(tuner._defer_fsdp2_lora_restore(args))

    def test_directory_without_metadata_is_not_sharded_checkpoint(self):
        (self.shards / '.metadata').unlink()
        self.assertFalse(tuner._defer_fsdp2_lora_restore(self.args))

    def test_unspecified_fsdp_version_uses_swift_default(self):
        self.args.fsdp_config = {}
        self.assertTrue(tuner._defer_fsdp2_lora_restore(self.args))

    def test_full_state_and_ordinary_adapter_are_not_deferred(self):
        (self.shards / '.metadata').unlink()
        (self.checkpoint / 'pytorch_model_fsdp.bin').touch()
        self.assertFalse(tuner._defer_fsdp2_lora_restore(self.args))
        (self.checkpoint / 'adapter_config.json').write_text('{"peft_type": "LORA"}')
        (self.checkpoint / 'adapter_model.safetensors').touch()
        self.assertFalse(tuner._defer_fsdp2_lora_restore(self.args))


if __name__ == '__main__':
    unittest.main()
