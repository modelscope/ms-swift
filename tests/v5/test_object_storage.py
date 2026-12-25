# Copyright (c) ModelScope Contributors. All rights reserved.
"""ms-swift v5 object-storage options (S3): configuration, validation and remote model downloads."""

import os
import shutil
import tempfile
import unittest
from unittest import mock

try:
    import s3fs
    from moto.server import ThreadedMotoServer
except ImportError:  # pragma: no cover
    s3fs = None

BUCKET = 'swift-storage-test'


class TestConfigAndPlumbing(unittest.TestCase):

    def test_checkpoint_config_defaults(self):
        from swift.dev.config import CheckpointConfig

        cfg = CheckpointConfig()
        self.assertIsNone(cfg.storage_region)
        self.assertEqual(cfg.upload_mode, 'sync')

    def test_configure_storage_sets_region(self):
        from twinkle.utils.storage import get_config

        from swift.dev.config import CheckpointConfig
        from swift.dev.utils.storage import configure_storage

        with mock.patch.dict(os.environ, {}):
            configure_storage(CheckpointConfig(storage_region='eu-west-1'))
            self.assertEqual(get_config().fs_options('s3://')['client_kwargs']['region_name'], 'eu-west-1')

    def test_upload_mode_becomes_the_storage_config(self):
        from twinkle.utils.storage import get_config

        from swift.dev.config import CheckpointConfig
        from swift.dev.utils.storage import configure_storage

        cases = [('sync', ('sync', 'disk')), ('background', ('background', 'disk')),
                 ('memory', ('background', 'memory'))]
        for upload_mode, expected in cases:
            with mock.patch.dict(os.environ, {}):
                configure_storage(CheckpointConfig(upload_mode=upload_mode))
                got = get_config()
                self.assertEqual((got.upload_mode, got.staging), expected, upload_mode)

    def test_background_upload_rejects_per_save_hub_push(self):
        from swift.dev.config import CheckpointConfig, DistributedConfig
        from swift.dev.config.validate import _check_checkpoint_runtime

        def check(**kwargs):
            cfg = CheckpointConfig(push_to_hub=True, hub_model_id='x/y', **kwargs)
            _check_checkpoint_runtime(cfg, DistributedConfig(), None, None, False, training=True)

        with self.assertRaisesRegex(ValueError, "upload_mode='memory' is incompatible .*hub_strategy=end"):
            check(output_dir='s3://b/out', upload_mode='memory')
        with self.assertRaisesRegex(ValueError, 'async_save is incompatible .*hub_strategy=end'):
            check(output_dir='out', async_save=True)
        check(output_dir='s3://b/out', upload_mode='memory', hub_strategy='end')
        check(output_dir='s3://b/out', upload_mode='sync')
        check(output_dir='out', upload_mode='background')  # a local output_dir uploads nothing in the background

    def test_storage_options_from_the_command_line(self):
        from twinkle.utils.storage import get_config

        from swift.dev.cli.parser import parse_configs
        from swift.dev.config import CheckpointConfig
        from swift.dev.utils.storage import configure_storage

        (cfg, ), _ = parse_configs([CheckpointConfig], [
            '--storage_options', '{"client_kwargs": {"endpoint_url": "http://minio:9000"}, "max_concurrency": 8}',
            '--storage_region', 'ap-northeast-1'
        ])
        self.assertEqual(cfg.storage_options['max_concurrency'], 8)
        with mock.patch.dict(os.environ, {}):
            configure_storage(cfg)
            opts = get_config().fs_options('s3://')
        self.assertEqual(opts['client_kwargs'], {'endpoint_url': 'http://minio:9000', 'region_name': 'ap-northeast-1'})
        self.assertEqual(opts['max_concurrency'], 8)

    def test_final_checkpoint_seals_the_saves_in_flight_first(self):
        from swift.dev.recipe.utils import save_final_checkpoint

        calls = []
        model = mock.MagicMock()
        model.wait_async_saves.side_effect = lambda: calls.append('wait')
        save = mock.MagicMock(side_effect=lambda *a, **k: calls.append('save') or 'ckpt')
        self.assertIsNone(save_final_checkpoint(model, save, enabled=False))
        self.assertEqual(calls, ['wait'])  # no final checkpoint: the last background upload is still sealed
        calls.clear()
        self.assertEqual(save_final_checkpoint(model, save, enabled=True), 'ckpt')
        save.assert_called_once_with('checkpoint-final', is_final=True)
        self.assertEqual(calls, ['wait', 'save'])  # the final save seals itself (save_training_step)

    def test_process_configs_applies_the_storage_options(self):
        """The Python recipes (examples/v5) never reach bootstrap_run: process_configs is the shared entry."""
        from twinkle.utils.storage import get_config

        from swift.dev.config import (CheckpointConfig, DatasetConfig, DistributedConfig, ModelConfig, TemplateConfig,
                                      TrainConfig, process_configs)

        with mock.patch.dict(os.environ, {}):
            os.environ.pop('TWINKLE_STORAGE_CONFIG', None)
            process_configs(ModelConfig(), TemplateConfig(), DatasetConfig(), TrainConfig(), DistributedConfig(),
                            CheckpointConfig(storage_region='eu-west-1', upload_mode='memory'))
            got = get_config()
        self.assertEqual((got.region, got.upload_mode, got.staging), ('eu-west-1', 'background', 'memory'))

    def test_the_args_json_probe_reads_with_the_storage_options(self):
        """The CLI reads args.json before process_configs: the options are in force for that read too."""
        from twinkle.utils.storage import get_config

        from swift.dev.cli import parser
        from swift.dev.config import CheckpointConfig, ModelConfig

        seen = []
        with mock.patch.dict(os.environ, {}), \
                mock.patch.object(parser, '_resolve_checkpoint_args_source',
                                  side_effect=lambda configs: seen.append(get_config().region)):
            os.environ.pop('TWINKLE_STORAGE_CONFIG', None)
            parser._restore_checkpoint_args(
                [ModelConfig(model='x/y'), CheckpointConfig(storage_region='eu-west-1')], default_load_args=True)
        self.assertEqual(seen, ['eu-west-1'])


@unittest.skipIf(s3fs is None, 'requires s3fs and moto[server]')
class TestS3(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.server = ThreadedMotoServer(ip_address='127.0.0.1', port=0)
        cls.server.start()
        host, port = cls.server.get_host_and_port()
        cls.env = mock.patch.dict(
            os.environ,
            {
                'AWS_ACCESS_KEY_ID': 'test',
                'AWS_SECRET_ACCESS_KEY': 'test',
                'AWS_DEFAULT_REGION': 'us-east-1',
                'AWS_ENDPOINT_URL': f"http://{host}:{port}",
            },
        )
        cls.env.start()
        s3fs.S3FileSystem.clear_instance_cache()
        cls.fs = s3fs.S3FileSystem()
        cls.fs.mkdir(BUCKET)

    @classmethod
    def tearDownClass(cls):
        cls.env.stop()
        cls.server.stop()

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.cache_env = mock.patch.dict(os.environ, {'TWINKLE_REMOTE_CACHE_DIR': f"{self.tmp}/cache"})
        self.cache_env.start()
        self.prefix = f"{BUCKET}/{self._testMethodName}"
        s3fs.S3FileSystem.clear_instance_cache()

    def tearDown(self):
        self.cache_env.stop()
        if self.fs.exists(self.prefix):
            self.fs.rm(self.prefix, recursive=True)
        shutil.rmtree(self.tmp)

    def _put_checkpoint(self, name):
        self.fs.pipe({
            f"{self.prefix}/{name}/config.json": b'{}',
            f"{self.prefix}/{name}/model.safetensors": b'w',
            f"{self.prefix}/{name}/scoring_head/head.pt": b'h',  # part of the model (decision heads)
            f"{self.prefix}/{name}/sparse_weights.pt": b's',
            f"{self.prefix}/{name}/optimizer.pt": b'o',
            f"{self.prefix}/{name}/scheduler.pt": b'c',
            f"{self.prefix}/{name}/rng_state_rank_0.pt": b'r',
            f"{self.prefix}/{name}/latest": b'global_step5',
            f"{self.prefix}/{name}/global_step5/bf16_zero_pp_rank_0_mp_rank_00_optim_states.pt": b'z',
            f"{self.prefix}/{name}/iter_0000005/__0_0.distcp": b'd',
        })
        return f"s3://{self.prefix}/{name}"

    def test_a_remote_model_keeps_its_own_files_and_skips_training_state(self):
        from swift.dev.utils.hub import safe_snapshot_download

        local = safe_snapshot_download(self._put_checkpoint('m'))
        for kept in ('config.json', 'model.safetensors', 'scoring_head/head.pt', 'sparse_weights.pt'):
            self.assertTrue(os.path.exists(f"{local}/{kept}"), kept)  # the hub's *.pt exclude does not apply
        for state in ('optimizer.pt', 'scheduler.pt', 'rng_state_rank_0.pt', 'latest', 'global_step5', 'iter_0000005'):
            self.assertFalse(os.path.exists(f"{local}/{state}"), state)

    def test_a_config_only_resolve_of_a_remote_model_skips_the_weights(self):
        from swift.dev.utils.hub import safe_snapshot_download

        local = safe_snapshot_download(self._put_checkpoint('m'), download_model=False)
        self.assertTrue(os.path.exists(f"{local}/config.json"))
        self.assertFalse(os.path.exists(f"{local}/model.safetensors"))

    def test_the_callers_own_excludes_apply_to_a_remote_model(self):
        from swift.dev.utils.hub import safe_snapshot_download

        local = safe_snapshot_download(self._put_checkpoint('m'), ignore_patterns=['sparse_weights.pt'])
        self.assertFalse(os.path.exists(f"{local}/sparse_weights.pt"))
        self.assertTrue(os.path.exists(f"{local}/scoring_head/head.pt"))

    def _pusher(self, **kwargs):
        from swift.dev.config import CheckpointConfig
        from swift.dev.recipe.utils import build_hub_pusher

        return build_hub_pusher(CheckpointConfig(push_to_hub=True, hub_model_id='x/y', **kwargs), None)

    def _held(self, url):
        from twinkle.utils.storage import Storage

        storage = Storage.from_url(url)
        return storage.cache.entry(storage._cache_key(url)) in storage.cache._holds

    def test_a_remote_checkpoint_is_pushed_from_its_cache_and_released(self):
        from swift.dev.recipe import utils

        url = self._put_checkpoint('ckpt')
        for always_push in (True, False):  # a blocking push and the background one
            pushed = []

            def push_to_hub(**kwargs):
                folder = kwargs['folder_path']
                pushed.append((folder, os.path.exists(f"{folder}/model.safetensors"), self._held(url)))

            with mock.patch('twinkle.hub.HubOperation.push_to_hub', side_effect=push_to_hub), \
                    mock.patch('twinkle.hub.HubOperation.async_push_to_hub') as local_async:
                self._pusher(hub_always_push=always_push)(url)
                if not always_push:
                    utils._remote_hub_pushes().submit(lambda: None).result()  # the push thread drained
            local_async.assert_not_called()
            (folder, readable, held), = pushed
            self.assertFalse(folder.startswith('s3://'))
            self.assertTrue(readable)
            self.assertTrue(held)  # pinned while the upload reads it
            self.assertFalse(self._held(url), always_push)  # released afterwards: the cache cap can evict it

    def test_a_failed_push_still_releases_the_cached_copy(self):
        url = self._put_checkpoint('ckpt')
        with mock.patch('twinkle.hub.HubOperation.push_to_hub', side_effect=OSError('hub down')):
            with self.assertRaisesRegex(OSError, 'hub down'):
                self._pusher(hub_always_push=True)(url)
        self.assertFalse(self._held(url))

    def test_a_local_checkpoint_is_pushed_as_before(self):
        local = os.path.join(self.tmp, 'ckpt')
        os.makedirs(local)
        with mock.patch('twinkle.hub.HubOperation.async_push_to_hub') as push:
            self._pusher()(local)
        self.assertEqual(push.call_args.kwargs['folder_path'], local)


if __name__ == '__main__':
    unittest.main()
