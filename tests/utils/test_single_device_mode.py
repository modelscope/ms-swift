# Copyright (c) ModelScope Contributors. All rights reserved.
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from swift.cli.utils import try_use_single_device_mode


class TestSingleDeviceMode(unittest.TestCase):

    @staticmethod
    def bind(env, installed=()):

        def find_spec(name):
            return object() if name in installed else None

        with patch.dict(os.environ, env, clear=True), patch('importlib.util.find_spec', side_effect=find_spec):
            try_use_single_device_mode()
            first = dict(os.environ)
            try_use_single_device_mode()  # The training entry points can repeat the import-time binding.
            return first, dict(os.environ)

    def assert_binding(self, env, installed, env_key, device):
        first, second = self.bind(env, installed=installed)
        self.assertEqual(first, dict(env, **{env_key: device}, LOCAL_RANK='0'))
        self.assertEqual(second, first)

    def test_ascend_uses_local_rank_in_its_visibility_list(self):
        env = {
            'SWIFT_SINGLE_DEVICE_MODE': '1',
            'CUDA_VISIBLE_DEVICES': '0,1',
            'MUSA_VISIBLE_DEVICES': '2,3',
            'ASCEND_RT_VISIBLE_DEVICES': '4,6',
            'RANK': '9',
        }
        for rank, device in (('0', '4'), ('1', '6')):
            with self.subTest(rank=rank):
                self.assert_binding(dict(env, LOCAL_RANK=rank), ('torch_npu', ), 'ASCEND_RT_VISIBLE_DEVICES', device)

    def test_ascend_missing_mode_rank_or_visibility_is_a_noop(self):
        env = {'SWIFT_SINGLE_DEVICE_MODE': '1', 'LOCAL_RANK': '1', 'ASCEND_RT_VISIBLE_DEVICES': '4,6'}
        for key in env:
            with self.subTest(missing=key):
                config = dict(env)
                del config[key]
                self.assertEqual(self.bind(config, installed=('torch_npu', )), (config, config))

    def test_cuda_when_torch_npu_is_installed_without_ascend_visibility(self):
        env = {'SWIFT_SINGLE_DEVICE_MODE': '1', 'LOCAL_RANK': '1', 'CUDA_VISIBLE_DEVICES': '0,1'}
        self.assert_binding(env, ('torch_npu', ), 'CUDA_VISIBLE_DEVICES', '1')

    def test_other_backends_ignore_ascend_visibility(self):
        env = {'SWIFT_SINGLE_DEVICE_MODE': '1', 'LOCAL_RANK': '1', 'ASCEND_RT_VISIBLE_DEVICES': '4,6'}
        self.assert_binding(dict(env, CUDA_VISIBLE_DEVICES='0,1'), (), 'CUDA_VISIBLE_DEVICES', '1')
        musa_env = dict(env, CUDA_VISIBLE_DEVICES='0,1', MUSA_VISIBLE_DEVICES='2,3')
        for installed in (('torch_musa', 'torchada'), ('torch_musa', 'torchada', 'torch_npu')):
            with self.subTest(installed=installed):
                self.assert_binding(musa_env, installed, 'MUSA_VISIBLE_DEVICES', '3')

    def test_ascend_binding_precedes_trl_import(self):
        root = Path(__file__).resolve().parents[2]
        code = ('import sys; sys.modules["torch_musa"] = None; import swift; '
                'from trl.import_utils import visibility; print(visibility)')
        with tempfile.TemporaryDirectory() as tmp:
            packages = Path(tmp)
            (packages / 'torch_npu.py').touch()
            (packages / 'trl').mkdir()
            (packages / 'trl' / '__init__.py').touch()
            (packages / 'trl' / 'import_utils.py').write_text(
                'import os, sys\n'
                'visibility = (os.environ["ASCEND_RT_VISIBLE_DEVICES"], os.environ["LOCAL_RANK"], '
                'os.environ["RANK"], "torch_npu" in sys.modules)\n')
            env = dict(
                os.environ,
                PYTHONPATH=os.pathsep.join([tmp, str(root)]),
                SWIFT_SINGLE_DEVICE_MODE='1',
                ASCEND_RT_VISIBLE_DEVICES='4,6',
                LOCAL_RANK='1',
                RANK='9')
            result = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "('6', '0', '9', False)")


if __name__ == '__main__':
    unittest.main()
