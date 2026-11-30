# Copyright (c) ModelScope Contributors. All rights reserved.
"""F24 (S18-1 c): the sampling budget inside the streaming driver, and sync_config under remote.

(a) A webui StreamingDriver node carrying ``rl_config={'max_completion_length': 3072}`` must
    hand ``build_rollout`` a ``sampling_params`` with ``max_tokens == 3072``; ``num_generations``
    must take effect (it sizes the driver's batch). The measurement point is the REAL
    ``build_rollout`` call: a recorder wraps it, captures the kwargs, and delegates unchanged.
    The engine is a REAL local transformers sampler over a real (offline-built) model -- no mock.
    Reverse: restore the no-budget call (``rollout_sampling_params(None, ...)``) -> ``max_tokens``
    drops out (RED for that reason), then restore (GREEN).

(b) ``WeightSyncStage`` under ``mode=remote`` (a real ``RemoteModel``) given a NON-EMPTY
    ``sync_config`` must ERROR, not silently ignore it.
"""

from __future__ import annotations
import os
import time
from pathlib import Path

import pytest

import swift.dev.builder.streaming as streaming
from swift.dev.builder.sampler import build_sampler
from swift.dev.config import ModelConfig
from swift.dev.webui.component import ComponentError
from swift.dev.webui.components.data import DataloaderComponent, StreamingDriverComponent
from swift.dev.webui.components.resources import DatasetComponent, build_template_from
from swift.dev.webui.components.training import WeightSyncStage
from tests.v5.tiny import TinyData, TinyModel


@pytest.fixture(autouse=True)
def _cpu_only():
    # CPU-only: the transformers engine loads with device_map='cpu'. Scoped to this module's tests
    # and restored after -- a module-level assignment leaked into every later test of the run.
    previous = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    yield
    if previous is None:
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = previous


def _tokenizer_dir():
    cache = os.environ.get("MODELSCOPE_CACHE", os.path.expanduser("~/.cache/modelscope/hub"))
    for cand in (
        Path(cache) / "models" / "Qwen--Qwen2.5-0.5B-Instruct" / "snapshots" / "master",
        Path(cache) / "Qwen" / "Qwen2.5-0.5B-Instruct",
    ):
        if (cand / "tokenizer_config.json").exists():
            return str(cand)
    return None


@pytest.fixture(scope="module")
def real_engine(tmp_path_factory):
    """A REAL local transformers sampler + a REAL started prompt dataloader, offline."""
    dest = tmp_path_factory.mktemp("f24")
    model_dir = TinyModel.build(str(dest / "tiny"), tokenizer_id=_tokenizer_dir())
    mc = ModelConfig(model=model_dir, model_type="qwen2")
    template = build_template_from(model_dir, {}, "smp", model_kv={"model_type": "qwen2"})
    sampler = build_sampler(mc, backend="transformers", template=template)
    prompts = TinyData.prompt_only(str(dest / "prompts.jsonl"), n=8)
    ds_obj = DatasetComponent("ds", {"dataset": [prompts]}).build({})
    loader = DataloaderComponent("loader", {"batch_size": 8})
    loader.start({"data": ds_obj})
    return {"model_dir": model_dir, "sampler": sampler, "loader": loader}


def _make_driver(model_dir):
    return StreamingDriverComponent(
        "sd",
        {
            "tokenizer": model_dir,
            "model_config": {"model_type": "qwen2"},
            "num_generations": 4,
            "rl_config": {"max_completion_length": 3072, "num_generations": 4},
            "train_batch_size": 8,
        },
    )


class _Recorder:
    """Wrap the REAL builders, record their kwargs, delegate unchanged. try/finally restore."""

    def __init__(self):
        self.recorded = {}
        self._real_br = streaming.build_rollout
        self._real_bsd = streaming.build_streaming_driver

    def __enter__(self):
        rec = self.recorded

        def br(*a, **kw):
            rec["sampling_params"] = kw.get("sampling_params")
            return self._real_br(*a, **kw)

        def bsd(*a, **kw):
            rec["num_generations"] = kw.get("num_generations")
            rec["batch_size"] = kw.get("batch_size")
            return self._real_bsd(*a, **kw)

        streaming.build_rollout = br
        streaming.build_streaming_driver = bsd
        return self

    def __exit__(self, *exc):
        streaming.build_rollout = self._real_br
        streaming.build_streaming_driver = self._real_bsd
        return False


def test_f24a_sampling_budget_reaches_build_rollout(real_engine):
    """max_tokens == 3072 at the real build_rollout; num_generations sizes the batch (lcm)."""
    driver = _make_driver(real_engine["model_dir"])
    with _Recorder() as rec:
        driver._build_driver({"engine": [("smp", real_engine["sampler"])], "prompts": real_engine["loader"]})
    sp = rec.recorded.get("sampling_params") or {}
    assert sp.get("max_tokens") == 3072, sp
    assert rec.recorded.get("num_generations") == 4, rec.recorded
    # batch_size = lcm(train_batch_size=8, num_generations=4) = 8: num_generations took effect.
    assert rec.recorded.get("batch_size") == 8, rec.recorded


def test_f24a_reverse_no_budget_drops_max_tokens(real_engine):
    """Reverse: the pre-fix no-budget call (rollout_sampling_params(None, ...)) leaves max_tokens
    out. A runtime-only marker is emitted from INSIDE the patched function; restored in finally."""
    real_rsp = streaming.rollout_sampling_params
    token = f"F24REV-{os.getpid()}-{time.time_ns()}"
    fired = {}

    def no_budget_rsp(max_tokens, generation_config=None, **overrides):
        if not fired:
            fired["yes"] = True
            print(f"REVERSE_MARKER {token} forcing no-budget (max_tokens=None)", flush=True)
        return real_rsp(None, generation_config, **overrides)

    driver = _make_driver(real_engine["model_dir"])
    try:
        streaming.rollout_sampling_params = no_budget_rsp
        with _Recorder() as rec:
            driver._build_driver({"engine": [("smp", real_engine["sampler"])], "prompts": real_engine["loader"]})
        sp = rec.recorded.get("sampling_params") or {}
        # RED for the right reason: without the budget the key is absent (defaults).
        assert "max_tokens" not in sp, sp
        assert fired, "marker never emitted from inside the patched function"
    finally:
        streaming.rollout_sampling_params = real_rsp
    # GREEN restored: the budget reaches build_rollout again.
    driver2 = _make_driver(real_engine["model_dir"])
    with _Recorder() as rec2:
        driver2._build_driver({"engine": [("smp", real_engine["sampler"])], "prompts": real_engine["loader"]})
    assert (rec2.recorded.get("sampling_params") or {}).get("max_tokens") == 3072


def test_f24b_weight_sync_remote_rejects_sync_config():
    """mode=remote (a real RemoteModel over a real twinkle_client handle) + non-empty sync_config
    must ERROR rather than silently ignore it. Both objects construct offline (no network I/O)."""
    from twinkle_client.model import MultiLoraTransformersModel

    from swift.dev.builder.remote import RemoteModel

    handle = MultiLoraTransformersModel("Qwen/Qwen2.5-0.5B-Instruct")  # real client handle, no I/O
    model = RemoteModel(handle)  # real remote-mode model wrapper
    # The target is incidental: the remote guard raises on sync_config BEFORE touching it.
    target = MultiLoraTransformersModel("Qwen/Qwen2.5-0.5B-Instruct")
    stage = WeightSyncStage("sync", {"sync_config": {"sync_backend": "nccl"}})
    with pytest.raises(ComponentError, match="sync_config does not apply to a remote model"):
        stage._manager_for(model, target)
    # an EMPTY sync_config under remote is accepted (the guard is about a non-empty config).
    stage_ok = WeightSyncStage("sync", {"sync_config": {}})
    manager = stage_ok._manager_for(model, target)
    from swift.dev.builder.remote import RemoteWeightSync

    assert isinstance(manager, RemoteWeightSync)
