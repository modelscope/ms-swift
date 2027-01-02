import importlib.util
import os
import shutil
import sys
import tempfile
import threading
import types
import unittest
from unittest.mock import MagicMock, patch

from swift.utils import (LAST_CHECKPOINT_SYMLINK, JsonlWriter, append_to_jsonl, get_logger, read_from_jsonl,
                         update_last_checkpoint_symlink, write_to_jsonl)

logger = get_logger()


class TestIOUtils(unittest.TestCase):

    def setUp(self):
        self._tmp_dir = tempfile.TemporaryDirectory()
        self.tmp_dir = self._tmp_dir.name
        # self.tmp_dir = 'test'
        logger.info(f'self.tmp_dir: {self.tmp_dir}')

    def tearDown(self):
        shutil.rmtree(self.tmp_dir)

    def test_jsonl(self):
        fpath = os.path.join(self.tmp_dir, '1.jsonl')
        obj_list = [{'aaa': 'bbb'}, 111, [1.1]]
        write_to_jsonl(fpath, obj_list)
        new_obj = {'bbb': 'aaa'}
        obj_list.append(new_obj)
        append_to_jsonl(fpath, new_obj)
        new_obj_list = read_from_jsonl(fpath)
        self.assertTrue(new_obj_list == obj_list)

    def test_empty_jsonl(self):
        fpath = os.path.join(self.tmp_dir, 'empty.jsonl')
        write_to_jsonl(fpath, [])
        self.assertEqual(read_from_jsonl(fpath), [])

    def test_jsonl2(self):
        fpath = os.path.join(self.tmp_dir, '1.jsonl')
        obj_list = [{'aaa': 'bbb'}, 111, [1.1]]
        for obj in obj_list:
            append_to_jsonl(fpath, obj)
        new_obj_list = read_from_jsonl(fpath)
        self.assertTrue(new_obj_list == obj_list)

    def _make_checkpoint(self, step: int) -> str:
        checkpoint_dir = os.path.join(self.tmp_dir, f'checkpoint-{step}')
        os.makedirs(checkpoint_dir)
        return checkpoint_dir

    def test_last_checkpoint_symlink(self):
        link_path = os.path.join(self.tmp_dir, LAST_CHECKPOINT_SYMLINK)
        self.assertEqual(update_last_checkpoint_symlink(self._make_checkpoint(2)), link_path)
        # The target is relative so that the output directory stays movable.
        self.assertEqual(os.readlink(link_path), 'checkpoint-2')
        self.assertTrue(os.path.isdir(link_path))

        update_last_checkpoint_symlink(self._make_checkpoint(4))
        self.assertEqual(os.readlink(link_path), 'checkpoint-4')
        self.assertFalse(os.path.lexists(f'{link_path}.tmp'))

    def test_last_checkpoint_symlink_skips_unusable_targets(self):
        # A checkpoint whose directory is not there yet must not be linked.
        self.assertIsNone(update_last_checkpoint_symlink(os.path.join(self.tmp_dir, 'checkpoint-2')))
        self.assertFalse(os.path.lexists(os.path.join(self.tmp_dir, LAST_CHECKPOINT_SYMLINK)))

    def test_last_checkpoint_symlink_keeps_real_directory(self):
        link_path = os.path.join(self.tmp_dir, LAST_CHECKPOINT_SYMLINK)
        os.makedirs(link_path)
        self.assertIsNone(update_last_checkpoint_symlink(self._make_checkpoint(2)))
        self.assertFalse(os.path.islink(link_path))

    def test_async_jsonl_close(self):
        fpath = os.path.join(self.tmp_dir, 'async.jsonl')
        obj_list = [{'value': i} for i in range(100)]
        writer = JsonlWriter(fpath, enable_async=True)
        for obj in obj_list:
            writer.append(obj)
        writer.close()

        self.assertEqual(read_from_jsonl(fpath), obj_list)
        with self.assertRaises(RuntimeError):
            writer.append({'value': 100})

    def test_async_jsonl_flush_and_continue(self):
        fpath = os.path.join(self.tmp_dir, 'flush.jsonl')
        first_batch = [{'value': i} for i in range(10)]
        second_batch = [{'value': i} for i in range(10, 20)]
        writer = JsonlWriter(fpath, enable_async=True)
        for obj in first_batch:
            writer.append(obj)
        writer.flush()
        self.assertEqual(read_from_jsonl(fpath), first_batch)

        for obj in second_batch:
            writer.append(obj)
        writer.close()
        self.assertEqual(read_from_jsonl(fpath), first_batch + second_batch)

    def test_async_jsonl_close_unused_and_repeated(self):
        fpath = os.path.join(self.tmp_dir, 'unused.jsonl')
        writer = JsonlWriter(fpath, enable_async=True)
        writer.close()
        writer.close()

        self.assertFalse(os.path.exists(fpath))
        with self.assertRaises(RuntimeError):
            writer.append({'value': 1})

    def test_async_jsonl_worker_exception_propagation(self):
        fpath = os.path.join(self.tmp_dir, 'error.jsonl')
        writer = JsonlWriter(fpath, enable_async=True)
        entered = threading.Event()
        release = threading.Event()
        errors = [OSError('first write error'), ValueError('second write error')]

        def failing_write(_text):
            if not entered.is_set():
                entered.set()
                release.wait(timeout=5)
            raise errors.pop(0) if errors else RuntimeError('unexpected write')

        with patch.object(writer, '_write_buffer', side_effect=failing_write):
            writer.append({'value': 1})
            self.assertTrue(entered.wait(timeout=5))
            writer.append({'value': 2})
            release.set()

            with self.assertRaisesRegex(OSError, 'first write error'):
                writer.flush()

            with self.assertRaisesRegex(OSError, 'first write error'):
                writer.append({'value': 3})

            with self.assertRaisesRegex(OSError, 'first write error'):
                writer.close()

        self.assertFalse(writer._thread.is_alive())
        writer.close()

    @staticmethod
    def _load_print_callback_cls():
        try:
            from swift.megatron.callbacks.print import PrintCallback
            return PrintCallback
        except Exception:
            pkg = types.ModuleType('swift.megatron.callbacks')
            pkg.__path__ = []
            utils_mod = types.ModuleType('swift.megatron.utils')
            utils_mod.reduce_max_stat_across_model_parallel_group = lambda x: x
            base_mod = types.ModuleType('swift.megatron.callbacks.base')

            class _MegatronCallback:

                def __init__(self, trainer):
                    self.trainer = trainer
                    self.args = trainer.args
                    self.state = trainer.state

            base_mod.MegatronCallback = _MegatronCallback
            print_path = os.path.abspath(
                os.path.join(os.path.dirname(__file__), '..', '..', 'swift', 'megatron', 'callbacks', 'print.py'))
            spec = importlib.util.spec_from_file_location('swift.megatron.callbacks.print', print_path)
            mod = importlib.util.module_from_spec(spec)
            with patch.dict(
                    sys.modules, {
                        'swift.megatron': types.ModuleType('swift.megatron'),
                        'swift.megatron.utils': utils_mod,
                        'swift.megatron.callbacks': pkg,
                        'swift.megatron.callbacks.base': base_mod,
                    }):
                spec.loader.exec_module(mod)
            return mod.PrintCallback

    def test_print_callback_on_train_end(self):
        PrintCallback = self._load_print_callback_cls()
        cb = PrintCallback.__new__(PrintCallback)
        cb.jsonl_writer = None
        cb.training_bar = None
        cb.on_train_end()

        fpath = os.path.join(self.tmp_dir, 'logging.jsonl')
        writer = JsonlWriter(fpath, enable_async=True)
        writer.append({'loss': 0.5})
        bar = MagicMock()
        cb.jsonl_writer = writer
        cb.training_bar = bar
        cb.on_train_end()

        self.assertEqual(read_from_jsonl(fpath), [{'loss': 0.5}])
        bar.close.assert_called_once_with()
        self.assertIsNone(cb.jsonl_writer)
        self.assertIsNone(cb.training_bar)

        failing_writer = MagicMock()
        failing_writer.close.side_effect = OSError('flush failed')
        bar2 = MagicMock()
        cb.jsonl_writer = failing_writer
        cb.training_bar = bar2
        with self.assertRaisesRegex(OSError, 'flush failed'):
            cb.on_train_end()
        bar2.close.assert_called_once_with()
        self.assertIsNone(cb.jsonl_writer)
        self.assertIsNone(cb.training_bar)


if __name__ == '__main__':
    unittest.main()
