# Copyright (c) ModelScope Contributors. All rights reserved.
"""ms-swift v5 object storage (S3) options and behaviour, against a local mock S3 (moto)."""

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

    def test_memory_upload_mode_stages_in_ram(self):
        from swift.dev.recipe.utils import SaveKnobs, save_training_step

        knobs = SaveKnobs(output_dir="s3://b/out", no_save_optim=False, no_save_rng=False, safe_serialization=True,
                          max_shard_size="5GB", save_total_limit=2, async_save=False, remote_save_total_limit=-1,
                          upload_mode="memory", initial_adapter_dir=None, hub_pusher=None, hub_strategy="every_save")
        model = mock.MagicMock()
        save_training_step(model, mock.MagicMock(), "checkpoint-5", knobs)
        self.assertEqual((model.save.call_args.kwargs["upload_mode"], model.save.call_args.kwargs["staging"]),
                         ("background", "memory"))
        save_training_step(model, mock.MagicMock(), "checkpoint-final", knobs, is_final=True)
        self.assertEqual((model.save.call_args.kwargs["upload_mode"], model.save.call_args.kwargs["staging"]),
                         ("sync", "memory"))  # the final save uploads synchronously, still from RAM

    def test_remote_direct_io_plumbing(self):
        from swift.dev.config import CheckpointConfig, DistributedConfig
        from swift.dev.config.validate import _check_checkpoint_runtime
        from swift.dev.recipe.utils import SaveKnobs, save_training_step

        knobs = SaveKnobs(output_dir="s3://b/out", no_save_optim=False, no_save_rng=False, safe_serialization=True,
                          max_shard_size="5GB", save_total_limit=2, async_save=False, remote_save_total_limit=None,
                          upload_mode="sync", initial_adapter_dir=None, hub_pusher=None, hub_strategy="every_save",
                          mcore_direct_io=True)
        model = mock.MagicMock()
        save_training_step(model, mock.MagicMock(), "checkpoint-5", knobs)
        self.assertTrue(model.save.call_args.kwargs["mcore_direct_io"])
        knobs = knobs._replace(mcore_direct_io=False)  # SaveKnobs is a NamedTuple
        save_training_step(model, mock.MagicMock(), "checkpoint-6", knobs)
        self.assertNotIn("mcore_direct_io", model.save.call_args.kwargs)  # HF models never see it

        cfg = CheckpointConfig(output_dir="s3://b/out", remote_direct_io=True)
        _check_checkpoint_runtime(cfg, DistributedConfig(), None, None, True, training=True)
        with self.assertRaisesRegex(ValueError, "backend megatron"):
            _check_checkpoint_runtime(cfg, DistributedConfig(), None, None, False, training=True)
        with self.assertRaisesRegex(ValueError, "s3:// only"):
            _check_checkpoint_runtime(CheckpointConfig(output_dir="oss://b/out", remote_direct_io=True),
                                      DistributedConfig(), None, None, True, training=True)

    def test_fsdp_dcp_optimizer_format_plumbing(self):
        from swift.dev.config import CheckpointConfig, DistributedConfig
        from swift.dev.config.validate import _check_checkpoint_runtime
        from swift.dev.recipe.utils import SaveKnobs, save_training_step

        knobs = SaveKnobs(output_dir="s3://b/out", no_save_optim=False, no_save_rng=False, safe_serialization=True,
                          max_shard_size="5GB", save_total_limit=None, async_save=False, remote_save_total_limit=None,
                          upload_mode="memory", initial_adapter_dir=None, hub_pusher=None, hub_strategy="every_save",
                          optimizer_format="dcp")
        model = mock.MagicMock()
        save_training_step(model, mock.MagicMock(), "checkpoint-5", knobs)
        self.assertEqual(model.save.call_args.kwargs["optimizer_format"], "dcp")
        save_training_step(model, mock.MagicMock(), "checkpoint-6", knobs._replace(optimizer_format="full"))
        self.assertNotIn("optimizer_format", model.save.call_args.kwargs)

        cfg = CheckpointConfig(output_dir="s3://b/out", optimizer_format="dcp")
        _check_checkpoint_runtime(cfg, DistributedConfig(fsdp="fsdp2"), None, None, False, training=True)
        with self.assertRaisesRegex(ValueError, "FSDP2 only"):
            # DDP / DeepSpeed
            _check_checkpoint_runtime(cfg, DistributedConfig(), None, None, False, training=True)
        with self.assertRaisesRegex(ValueError, "FSDP2 only"):
            _check_checkpoint_runtime(cfg, DistributedConfig(fsdp="fsdp2"), None, None, True, training=True)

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

    def test_final_checkpoint_always_joins_background_writes(self):
        from swift.dev.recipe.utils import save_final_checkpoint

        model, save = mock.MagicMock(), mock.MagicMock(return_value="ckpt")
        self.assertIsNone(save_final_checkpoint(model, save, enabled=False))
        model.wait_async_saves.assert_called_once()
        save.assert_not_called()
        self.assertEqual(save_final_checkpoint(model, save, enabled=True), "ckpt")
        save.assert_called_once_with("checkpoint-final", is_final=True)

    def test_save_kwargs_reach_the_model(self):
        from swift.dev.recipe.utils import save_training_checkpoint

        model = mock.MagicMock()
        save_training_checkpoint(
            model, "checkpoint-5", output_dir="s3://b/out", remote_save_total_limit=-1, upload_mode="background"
        )
        kwargs = model.save.call_args.kwargs
        self.assertEqual(kwargs["remote_save_total_limit"], -1)
        self.assertEqual(kwargs["upload_mode"], "background")

    def test_schema_file_is_unique_per_run(self):
        from swift.dev.dataset.storage import formats

        with mock.patch.dict(os.environ, {"TORCHELASTIC_RUN_ID": "none"}), mock.patch("os.getppid", return_value=101):
            first = formats._features_file("json", "s3://b/d/*.jsonl")
        with mock.patch.dict(os.environ, {"TORCHELASTIC_RUN_ID": "none"}), mock.patch("os.getppid", return_value=202):
            second = formats._features_file("json", "s3://b/d/*.jsonl")
        self.assertNotEqual(first, second)  # a new launch never reads the previous run's schema

    def test_preprocess_lock_key_names_the_content(self):
        import datasets

        from swift.dev.dataset.preprocessor.base import Preprocessor

        a = datasets.Dataset.from_list([{"x": 1}, {"x": 2}])
        b = datasets.Dataset.from_list([{"x": 1}, {"x": 3}])
        self.assertEqual(Preprocessor._rank_invariant_key(a), Preprocessor._rank_invariant_key(a.flatten_indices()))
        self.assertNotEqual(Preprocessor._rank_invariant_key(a), Preprocessor._rank_invariant_key(b))

    def test_preprocess_lock_key_ignores_file_mtime(self):
        import datasets

        from swift.dev.dataset.preprocessor import base

        keys = []
        tmp = tempfile.mkdtemp()
        try:
            for n in range(2):  # two nodes: same rows, different file mtime -> different fingerprint
                path = f"{tmp}/n{n}.jsonl"
                with open(path, "w") as f:
                    f.writelines(json.dumps(r) + "\n" for r in ROWS[:4])
                os.utime(path, (1000 + n, 1000 + n))
                ds = datasets.load_dataset("json", data_files=path, split="train", cache_dir=f"{tmp}/c{n}")
                base._PREPROCESS_CALLS.clear()  # each node starts the run from scratch
                with mock.patch("twinkle.utils.processing_lock") as lock:
                    base.MessagesRepairPreprocessor()(ds)
                keys.append((ds._fingerprint, lock.call_args.args[0]))
        finally:
            shutil.rmtree(tmp)
        self.assertNotEqual(keys[0][0], keys[1][0])
        self.assertEqual(keys[0][1], keys[1][1])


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

    def test_remote_stream_files(self):
        from swift.dev.dataset.loader.base import DatasetLoader

        self._put_jsonl("d/a.jsonl", ROWS[:2])
        self._put_jsonl("d/b.jsonl", ROWS[2:4])
        self.assertEqual(DatasetLoader.remote_stream_files(f"s3://{self.prefix}/d/"), f"s3://{self.prefix}/d/*.jsonl")
        self.assertEqual(
            DatasetLoader.remote_stream_files(f"s3://{self.prefix}/d/a.jsonl"), f"s3://{self.prefix}/d/a.jsonl"
        )
        with self.assertRaisesRegex(ValueError, "supports"):
            DatasetLoader.remote_stream_files(f"s3://{self.prefix}/d/a.csv")
        self._put_parquet("d/c.parquet", ROWS[:1])
        with self.assertRaisesRegex(ValueError, "exactly one"):
            DatasetLoader.remote_stream_files(f"s3://{self.prefix}/d")

    def test_stream_jsonl_and_parquet(self):
        from swift.dev.dataset.storage.formats import read_object_store_stream

        self._put_jsonl("j/a.jsonl", ROWS[:10])
        self._put_jsonl("j/b.jsonl", ROWS[10:20])
        ds = read_object_store_stream("json", f"s3://{self.prefix}/j/*.jsonl", streaming=True)
        self.assertEqual(sorted(r["messages"][0]["content"] for r in ds), sorted(f"q{i}" for i in range(20)))
        self.assertEqual(ds.n_shards, 2)  # one shard per file: dataloader workers can read files in parallel
        self._put_parquet("p/a.parquet", ROWS[:5])
        ds = read_object_store_stream("parquet", f"s3://{self.prefix}/p/a.parquet", streaming=True)
        self.assertEqual(len(list(ds)), 5)
        with self.assertRaises(ValueError):
            read_object_store_stream("json", f"s3://{self.prefix}/j/*.jsonl", streaming=False)

    def test_non_leader_reuses_the_leader_schema(self):
        from swift.dev.dataset.storage import formats

        self._put_jsonl("s/a.jsonl", ROWS[:10])
        url = f"s3://{self.prefix}/s/*.jsonl"
        run_env = {"LOCAL_WORLD_SIZE": "2", "TORCHELASTIC_RUN_ID": f"run-{self._testMethodName}"}
        with mock.patch.dict(os.environ, {**run_env, "LOCAL_RANK": "0"}):
            formats.read_object_store_stream("json", url, streaming=True)
            self.assertTrue(os.path.exists(formats._features_file("json", url)))
        import datasets

        real = datasets.load_dataset
        with mock.patch.dict(os.environ, {**run_env, "LOCAL_RANK": "1"}), mock.patch(
            "datasets.load_dataset", side_effect=real
        ) as load:
            ds = formats.read_object_store_stream("json", url, streaming=True)
            self.assertIsNotNone(load.call_args.kwargs.get("features"))  # no schema inference on rank 1
            self.assertIsNotNone(ds.features)
        self.assertEqual(len(list(ds)), 10)

    def test_mapped_stream_schema_resolved_once_per_node(self):
        from swift.dev.dataset.storage import formats
        self._put_jsonl('m/a.jsonl', ROWS[:10])
        url = f's3://{self.prefix}/m/*.jsonl'
        run_env = {'LOCAL_WORLD_SIZE': '2', 'TORCHELASTIC_RUN_ID': f'run-{self._testMethodName}'}

        def mapped():
            ds = formats.read_object_store_stream('json', url, streaming=True)
            return ds.map(lambda row: {**row, 'extra': 1})  # a map drops the known features

        with mock.patch.dict(os.environ, {**run_env, 'LOCAL_RANK': '0'}):
            formats._OBJECT_STORE_STREAMS['calls'] = 0
            leader = formats.resolve_features_shared(mapped())
        self.assertIn('extra', leader.features)
        with mock.patch.dict(os.environ, {**run_env, 'LOCAL_RANK': '1'}):
            formats._OBJECT_STORE_STREAMS['calls'] = 0
            ds = mapped()
            self.assertIsNone(ds.features)
            with mock.patch('datasets.iterable_dataset._infer_features_from_batch') as infer:
                follower = formats.resolve_features_shared(ds)
                infer.assert_not_called()  # no data read to infer the schema
        self.assertEqual(follower.features, leader.features)
        self.assertEqual(len(list(follower)), 10)

    def test_region_reaches_hf_datasets(self):
        from swift.dev.dataset.storage import formats

        self._put_jsonl("r/a.jsonl", ROWS[:3])
        with mock.patch.dict(os.environ, {"TWINKLE_STORAGE_REGION": "us-east-1"}), mock.patch(
            "datasets.load_dataset", wraps=__import__("datasets").load_dataset
        ) as load:
            list(formats.read_object_store_stream("json", f"s3://{self.prefix}/r/a.jsonl", streaming=True))
        self.assertEqual(load.call_args.kwargs["storage_options"]["client_kwargs"]["region_name"], "us-east-1")

    def test_jsonl_stream_downloads_the_file_about_once(self):
        from swift.dev.dataset.storage import formats

        row = json.dumps({"messages": [{"role": "user", "content": "x" * 1000}, {"role": "assistant", "content": "y"}]})
        body = ((row + "\n") * (60 * 2**20 // (len(row) + 1))).encode()  # 60 MiB: larger than one default fetch
        self.fs.pipe(f"{self.prefix}/big/a.jsonl", body)
        fetched = []
        real = s3fs.core.S3File._fetch_range

        def spy(f, start, end):
            fetched.append(end - start)
            return real(f, start, end)

        with mock.patch.object(s3fs.core.S3File, "_fetch_range", spy):
            ds = formats.read_object_store_stream("json", f"s3://{self.prefix}/big/a.jsonl", streaming=True)
            self.assertEqual(sum(1 for _ in ds), len(body) // (len(row) + 1))
        # Once, plus the schema probe re-reading its first chunk (10 MiB + one block); the default 50 MiB
        # readahead fetched ~4.5x the file.
        self.assertLess(sum(fetched), len(body) + 20 * 2**20)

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
                f"{self.prefix}/m/optimizer_dcp/__0_0.distcp": b"o",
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
        for state in ("latest", "global_step5", "iter_0000005", "optimizer_dcp"):
            self.assertFalse(os.path.exists(f"{local}/{state}"), state)


if __name__ == "__main__":
    unittest.main()
