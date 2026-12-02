# Copyright (c) ModelScope Contributors. All rights reserved.
"""ms-swift v5 object-storage options (S3): configuration, validation and remote model downloads."""

import io
import os
import shutil
import tempfile
import unittest
from unittest import mock

import json

try:
    import s3fs
    from moto.server import ThreadedMotoServer
except ImportError:  # pragma: no cover
    s3fs = None

BUCKET = "swift-storage-test"
ROWS = [
    {"messages": [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"a{i}"}]} for i in range(30)
]


class TestConfigAndPlumbing(unittest.TestCase):
    def test_checkpoint_config_defaults(self):
        from swift.dev.config import CheckpointConfig

        cfg = CheckpointConfig()
        self.assertIsNone(cfg.storage_region)
        self.assertIsNone(cfg.remote_save_total_limit)
        self.assertEqual(cfg.upload_mode, "sync")

    def test_configure_storage_sets_region(self):
        from swift.dev.config import CheckpointConfig
        from swift.dev.utils.storage import configure_storage, storage_options

        with mock.patch.dict(os.environ, {}):
            os.environ.pop("TWINKLE_STORAGE_REGION", None)
            configure_storage(CheckpointConfig(storage_region="eu-west-1"))
            self.assertEqual(storage_options("s3://")["client_kwargs"]["region_name"], "eu-west-1")
            os.environ.pop("TWINKLE_STORAGE_REGION", None)

    def test_upload_mode_becomes_the_storage_policy(self):
        from twinkle.utils.storage import policy

        from swift.dev.config import CheckpointConfig
        from swift.dev.utils.storage import configure_storage

        cases = [("sync", ("sync", "disk")), ("background", ("background", "disk")),
                 ("memory", ("background", "memory"))]
        for upload_mode, expected in cases:
            with mock.patch.dict(os.environ, {}):
                os.environ.pop("TWINKLE_STORAGE_POLICY", None)
                configure_storage(CheckpointConfig(upload_mode=upload_mode, remote_save_total_limit=-1))
                got = policy()
                self.assertEqual((got["upload_mode"], got["staging"]), expected, upload_mode)
                self.assertEqual(got["remote_save_total_limit"], -1)

    def test_remote_save_total_limit_is_validated(self):
        from swift.dev.config import CheckpointConfig, DistributedConfig
        from swift.dev.config.validate import _check_checkpoint_runtime

        with self.assertRaisesRegex(ValueError, "remote_save_total_limit"):
            _check_checkpoint_runtime(CheckpointConfig(output_dir="s3://b/out", remote_save_total_limit=0),
                                      DistributedConfig(), None, None, False, training=True)
        _check_checkpoint_runtime(CheckpointConfig(output_dir="s3://b/out", remote_save_total_limit=-1),
                                  DistributedConfig(), None, None, False, training=True)

    def test_background_upload_rejects_per_save_hub_push(self):
        from swift.dev.config import CheckpointConfig, DistributedConfig
        from swift.dev.config.validate import _check_checkpoint_runtime

        cfg = CheckpointConfig(output_dir="s3://b/out", upload_mode="memory", push_to_hub=True, hub_model_id="x/y")
        with self.assertRaisesRegex(ValueError, "hub_strategy=end"):
            _check_checkpoint_runtime(cfg, DistributedConfig(), None, None, False, training=True)

    def test_storage_options_from_the_command_line(self):
        from swift.dev.cli.parser import parse_configs
        from swift.dev.config import CheckpointConfig
        from swift.dev.utils.storage import configure_storage, storage_options

        (cfg,), _ = parse_configs(
            [CheckpointConfig],
            ["--storage_options", '{"client_kwargs": {"endpoint_url": "http://minio:9000"}, "max_concurrency": 8}',
             "--storage_region", "ap-northeast-1"])
        self.assertEqual(cfg.storage_options["max_concurrency"], 8)
        with mock.patch.dict(os.environ, {}):
            os.environ.pop("TWINKLE_STORAGE_OPTIONS", None)
            os.environ.pop("TWINKLE_STORAGE_REGION", None)
            configure_storage(cfg)
            opts = storage_options("s3://")
            os.environ.pop("TWINKLE_STORAGE_OPTIONS", None)
            os.environ.pop("TWINKLE_STORAGE_REGION", None)
        self.assertEqual(opts["client_kwargs"], {"endpoint_url": "http://minio:9000", "region_name": "ap-northeast-1"})
        self.assertEqual(opts["max_concurrency"], 8)

    def test_final_checkpoint_joins_before_and_after(self):
        from swift.dev.recipe.utils import save_final_checkpoint

        model, save = mock.MagicMock(), mock.MagicMock(return_value="ckpt")
        self.assertIsNone(save_final_checkpoint(model, save, enabled=False))
        self.assertEqual(model.wait_async_saves.call_count, 1)  # the last background upload is sealed
        save.assert_not_called()
        model.reset_mock()
        self.assertEqual(save_final_checkpoint(model, save, enabled=True), "ckpt")
        save.assert_called_once_with("checkpoint-final", is_final=True)
        self.assertEqual(model.wait_async_saves.call_count, 2)  # before (args.json order) and after (seal it)


@unittest.skipIf(s3fs is None, "requires s3fs and moto[server]")
class TestS3(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadedMotoServer(ip_address="127.0.0.1", port=0)
        cls.server.start()
        host, port = cls.server.get_host_and_port()
        cls.env = mock.patch.dict(
            os.environ,
            {
                "AWS_ACCESS_KEY_ID": "test",
                "AWS_SECRET_ACCESS_KEY": "test",
                "AWS_DEFAULT_REGION": "us-east-1",
                "AWS_ENDPOINT_URL": f"http://{host}:{port}",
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
        self.cache_env = mock.patch.dict(os.environ, {"TWINKLE_REMOTE_CACHE_DIR": f"{self.tmp}/cache"})
        self.cache_env.start()
        self.prefix = f"{BUCKET}/{self._testMethodName}"
        s3fs.S3FileSystem.clear_instance_cache()

    def tearDown(self):
        self.cache_env.stop()
        if self.fs.exists(self.prefix):
            self.fs.rm(self.prefix, recursive=True)
        shutil.rmtree(self.tmp)

    def _put_jsonl(self, name, rows):
        self.fs.pipe(f"{self.prefix}/{name}", "".join(json.dumps(r) + "\n" for r in rows).encode())

    def _put_parquet(self, name, rows):
        import pyarrow as pa
        import pyarrow.parquet as pq

        buf = io.BytesIO()
        pq.write_table(pa.Table.from_pylist([{"messages": json.dumps(r["messages"])} for r in rows]), buf)
        self.fs.pipe(f"{self.prefix}/{name}", buf.getvalue())

    def test_hub_filters_apply_to_remote_models(self):
        from swift.dev.utils.hub import safe_snapshot_download

        self.fs.pipe(
            {
                f"{self.prefix}/m/config.json": b"{}",
                f"{self.prefix}/m/model.safetensors": b"w",
                f"{self.prefix}/m/optimizer.pt": b"o",
                f"{self.prefix}/m/latest": b"global_step5",
                f"{self.prefix}/m/global_step5/bf16_zero_pp_rank_0_mp_rank_00_optim_states.pt": b"z",
                f"{self.prefix}/m/iter_0000005/__0_0.distcp": b"d",
            }
        )
        local = safe_snapshot_download(f"s3://{self.prefix}/m", download_model=False)
        self.assertTrue(os.path.exists(f"{local}/config.json"))
        self.assertFalse(os.path.exists(f"{local}/model.safetensors"))
        self.assertFalse(os.path.exists(f"{local}/optimizer.pt"))
        local = safe_snapshot_download(f"s3://{self.prefix}/m")
        self.assertTrue(os.path.exists(f"{local}/model.safetensors"))
        self.assertFalse(os.path.exists(f"{local}/optimizer.pt"))  # default hub excludes (*.pt) apply too
        # training state a model build never reads
        for state in ("latest", "global_step5", "iter_0000005"):
            self.assertFalse(os.path.exists(f"{local}/{state}"), state)


if __name__ == "__main__":
    unittest.main()
