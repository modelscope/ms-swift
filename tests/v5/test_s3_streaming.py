# Copyright (c) ModelScope Contributors. All rights reserved.
"""S3 streaming datasets (--streaming with s3:// paths) against a local mock S3 (moto)."""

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

BUCKET = "swift-streaming-test"
ROWS = [
    {"messages": [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"a{i}"}]} for i in range(30)
]


class TestStreamingSwitches(unittest.TestCase):
    def test_schema_file_is_unique_per_run(self):
        from swift.dev.dataset.storage import formats

        with mock.patch.dict(os.environ, {"TORCHELASTIC_RUN_ID": "none"}), mock.patch("os.getppid", return_value=101):
            first = formats._features_file("json", "s3://b/d/*.jsonl")
        with mock.patch.dict(os.environ, {"TORCHELASTIC_RUN_ID": "none"}), mock.patch("os.getppid", return_value=202):
            second = formats._features_file("json", "s3://b/d/*.jsonl")
        self.assertNotEqual(first, second)  # a new launch never reads the previous run's schema

    def test_node_reader_only_for_unpacked_remote_streams(self):
        from swift.dev.builder.dataset import _is_remote_stream
        from swift.dev.config import DatasetConfig

        self.assertTrue(_is_remote_stream(DatasetConfig(dataset=["s3://b/d/"], streaming=True)))
        self.assertFalse(_is_remote_stream(DatasetConfig(dataset=["s3://b/d/"], streaming=False)))
        self.assertFalse(_is_remote_stream(DatasetConfig(dataset=["/data/d.jsonl"], streaming=True)))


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


if __name__ == "__main__":
    unittest.main()
