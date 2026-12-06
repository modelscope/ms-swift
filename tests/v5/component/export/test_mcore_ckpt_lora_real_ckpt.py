# Copyright (c) ModelScope Contributors. All rights reserved.
"""Real-checkpoint tests for ``_remap_base_read_keys`` (A-07 / MAIN-REG E2).

The synthetic key-set tests in ``test_mcore_ckpt_lora_keys.py`` pin the remap MAPPING, but they
hand the helper a ready-made key set and never execute the Megatron metadata call inside
``_remap_base_read_keys`` -- so they stayed green while the helper asked
``dist_checkpointing.load_sharded_metadata``, an attribute the package ``__init__`` does not
export (``AttributeError`` at export time, A/logs/a07exp_export_fwd.log). These tests write a
REAL small ``torch_dist`` checkpoint (single rank, gloo, CPU only) and drive the helper against
it, so the actual Megatron API is invoked:

* the checkpoint is written with megatron's own save pipeline -- ``save_preprocess`` /
  ``save_common`` / ``_replace_state_dict_keys_with_sharded_keys`` / ``mcore_to_pyt_state_dict``
  / ``MCoreSavePlanner`` / ``save_config`` -- with torch DCP's synchronous ``FileSystemWriter``
  as the storage step. ``dist_checkpointing.save`` itself cannot run zero-card on this mcore
  (its sync-save staging, ``filesystem_async.preload_tensors``, unconditionally calls
  ``torch.cuda.synchronize()``); the planner, key translation and on-disk format are identical.
* the read side is 100% real: ``serialization.load_sharded_metadata`` (tensors AND
  ShardedObjects) and ``dist_checkpointing.load`` with ``TorchDistLoadShardedStrategy``.
* the metadata-API contract is pinned too: ``load_tensors_metadata`` omits ShardedObjects, so a
  tensors-only key set would leave the wrapped TE ``_extra_state`` read keys bare and the load
  would still fail (``Missing key in checkpoint state_dict: ..._extra_state/shard_0_1``).
"""

import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from megatron.core import dist_checkpointing as dc
from megatron.core.dist_checkpointing import serialization
from megatron.core.dist_checkpointing.core import CheckpointingConfig, save_config
from megatron.core.dist_checkpointing.mapping import ShardedObject, ShardedTensor
from megatron.core.dist_checkpointing.serialization import save_preprocess
from megatron.core.dist_checkpointing.strategies.common import save_common
from megatron.core.dist_checkpointing.strategies.torch import (
    MCoreSavePlanner,
    TorchDistLoadShardedStrategy,
    _replace_state_dict_keys_with_sharded_keys,
    mcore_to_pyt_state_dict,
)
from torch.distributed.checkpoint.filesystem import FileSystemWriter

from swift.dev.recipe.export.mcore_ckpt import _remap_base_read_keys

PREFIX = "language_model.decoder.layers.0.self_attention"
EXTRA_STATE = b"real-te-extra-state"


@pytest.fixture(scope="module")
def pg():
    """Single-rank gloo group on a free loopback port -- CPU only, no GPU, no ray."""
    if dist.is_initialized():
        yield
        return
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)
    yield
    dist.destroy_process_group()


def _ten(key, data):
    return ShardedTensor.from_rank_offsets(key, data.clone())


def _lora_wrapped_sd():
    """The sharded state dict a LoRA-wrapped model saves: base tensors + TE extra state under
    ``base_layer.``, LoRA deltas under ``lora_A/B.default.``, non-target tensors unwrapped."""
    p = f"{PREFIX}.in_proj"
    return {
        f"{p}.base_layer.weight": _ten(f"{p}.base_layer.weight", torch.arange(16.0).reshape(4, 4)),
        f"{p}.base_layer.layer_norm_weight": _ten(f"{p}.base_layer.layer_norm_weight", torch.arange(4.0)),
        f"{p}.base_layer._extra_state": ShardedObject(f"{p}.base_layer._extra_state", EXTRA_STATE, (1,), (0,)),
        f"{p}.lora_A.default.weight": _ten(f"{p}.lora_A.default.weight", torch.arange(8.0).reshape(2, 4)),
        f"{p}.lora_B.default.weight": _ten(f"{p}.lora_B.default.weight", torch.arange(8.0).reshape(4, 2)),
        f"{PREFIX}.dt_bias": _ten(f"{PREFIX}.dt_bias", torch.arange(4.0)),
    }


def _bare_model_sd():
    """The load template a BARE model produces: no wrapper segments, no LoRA entries."""
    return {
        f"{PREFIX}.in_proj.weight": _ten(f"{PREFIX}.in_proj.weight", torch.zeros(4, 4)),
        f"{PREFIX}.in_proj.layer_norm_weight": _ten(f"{PREFIX}.in_proj.layer_norm_weight", torch.zeros(4)),
        f"{PREFIX}.in_proj._extra_state": ShardedObject(f"{PREFIX}.in_proj._extra_state", None, (1,), (0,)),
        f"{PREFIX}.dt_bias": _ten(f"{PREFIX}.dt_bias", torch.zeros(4)),
    }


def _write_torch_dist_checkpoint(tmp_path, state_dict):
    """Write a real torch_dist checkpoint with megatron's save pipeline (sync storage step)."""
    ck = str(tmp_path / "iter_0000001")
    os.makedirs(ck)
    sharded_sd, common = save_preprocess(state_dict, True, None)
    save_common(common, ck)
    pyt_sd, _flat, _rename = _replace_state_dict_keys_with_sharded_keys(sharded_sd, True)
    pyt_sd = mcore_to_pyt_state_dict(pyt_sd, False)
    dcp.save(
        pyt_sd,
        storage_writer=FileSystemWriter(ck),
        planner=MCoreSavePlanner(
            dedup_replicated_tensors=False, flatten_state_dict=False, flatten_sharded_tensors=False
        ),
        no_dist=False,
    )
    save_config(CheckpointingConfig("torch_dist", 1), ck)
    return ck


def _read_key(value):
    return value.unique_key if isinstance(value, ShardedObject) else value.key


def test_remap_base_read_keys_on_real_lora_checkpoint(pg, tmp_path):
    """THE regression the synthetic tests missed: ``_remap_base_read_keys`` must survive the REAL
    Megatron metadata call, and the remapped template must actually load the checkpoint."""
    ck = _write_torch_dist_checkpoint(tmp_path, {"model": _lora_wrapped_sd()})
    state = {"model": _bare_model_sd()}
    # Executes the real metadata API -- an unavailable attribute raises AttributeError here.
    _remap_base_read_keys(state, ck, 1, peft_format=False)
    sd = state["model"]
    assert sd[f"{PREFIX}.in_proj.weight"].key == f"{PREFIX}.in_proj.base_layer.weight"
    assert sd[f"{PREFIX}.in_proj.layer_norm_weight"].key == f"{PREFIX}.in_proj.base_layer.layer_norm_weight"
    assert sd[f"{PREFIX}.in_proj._extra_state"].unique_key == f"{PREFIX}.in_proj.base_layer._extra_state/shard_0_1"
    assert sd[f"{PREFIX}.dt_bias"].key == f"{PREFIX}.dt_bias"  # non-target stays put
    assert f"{PREFIX}.in_proj.weight" in sd  # local keys untouched
    # The remapped template really loads, and the base values round-trip.
    out = dc.load(state, ck, TorchDistLoadShardedStrategy())["model"]
    assert torch.equal(out[f"{PREFIX}.in_proj.weight"], torch.arange(16.0).reshape(4, 4))
    assert torch.equal(out[f"{PREFIX}.in_proj.layer_norm_weight"], torch.arange(4.0))
    assert out[f"{PREFIX}.in_proj._extra_state"] == EXTRA_STATE
    assert torch.equal(out[f"{PREFIX}.dt_bias"], torch.arange(4.0))


def test_unremapped_bare_template_reproduces_the_keyerror(pg, tmp_path):
    """Root defect at unit level: without the remap the real torch_dist planner raises the A-07
    ``KeyError: ... from model not in state dict`` (megatron torch.py ``_validate_global_shapes``)."""
    ck = _write_torch_dist_checkpoint(tmp_path, {"model": _lora_wrapped_sd()})
    state = {"model": _bare_model_sd()}
    # torch DCP wraps planner failures in CheckpointException, which derives from BaseException.
    with pytest.raises(BaseException) as excinfo:
        dc.load(state, ck, TorchDistLoadShardedStrategy())
    failures = getattr(excinfo.value, "failures", {})
    assert failures, f"expected per-rank failures, got {excinfo.value!r}"
    inner = [str(v[0]) if isinstance(v, tuple) else str(v) for v in failures.values()]
    assert any("from model not in state dict" in msg for msg in inner), inner


def test_metadata_api_contract_objects_need_sharded_metadata(pg, tmp_path):
    """``load_tensors_metadata`` omits ShardedObjects; ``serialization.load_sharded_metadata``
    (what the helper must call) is the superset that carries the wrapped ``_extra_state`` keys.
    A tensors-only key set cannot remap the TE extra state and the load still fails."""
    ck = _write_torch_dist_checkpoint(tmp_path, {"model": _lora_wrapped_sd()})
    tensor_keys = set(dc.load_tensors_metadata(ck))
    sharded_keys = set(serialization.load_sharded_metadata(ck))
    object_keys = {k for k in sharded_keys if "_extra_state" in k}
    assert object_keys, "the checkpoint stores TE extra state as ShardedObjects"
    assert not (object_keys & tensor_keys), "load_tensors_metadata must not carry object keys"
    assert tensor_keys <= sharded_keys
    # Remapping with the tensors-only set leaves the object read key bare -> real load fails.
    state = {"model": _bare_model_sd()}
    for value in state["model"].values():
        if isinstance(value, ShardedTensor) and value.key not in tensor_keys:
            module_key, param_key = value.key.rsplit(".", 1)
            value.key = f"{module_key}.base_layer.{param_key}"
    with pytest.raises(BaseException) as excinfo:
        dc.load(state, ck, TorchDistLoadShardedStrategy())
    failures = getattr(excinfo.value, "failures", {})
    inner = [str(v[0]) if isinstance(v, tuple) else str(v) for v in failures.values()]
    assert any("_extra_state" in msg and "Missing key" in msg for msg in inner), inner


def test_peft_format_true_never_reads_metadata(pg, tmp_path):
    """The adapter-only load (``peft_format=True``) must not touch the metadata API at all --
    a nonexistent checkpoint dir proves the early return runs before any read."""
    state = {"model": _bare_model_sd()}
    before = {k: _read_key(v) for k, v in state["model"].items()}
    _remap_base_read_keys(state, str(tmp_path / "does_not_exist"), 1, peft_format=True)
    assert {k: _read_key(v) for k, v in state["model"].items()} == before


def test_full_checkpoint_is_noop_and_loads(pg, tmp_path):
    """A full (unwrapped) checkpoint already matches the bare template: the remap is a no-op and
    the real load succeeds -- the fallback never rewrites keys that already exist."""
    bare = _bare_model_sd()
    full = {
        f"{PREFIX}.in_proj.weight": _ten(f"{PREFIX}.in_proj.weight", torch.arange(16.0).reshape(4, 4)),
        f"{PREFIX}.in_proj.layer_norm_weight": _ten(f"{PREFIX}.in_proj.layer_norm_weight", torch.arange(4.0)),
        f"{PREFIX}.in_proj._extra_state": ShardedObject(f"{PREFIX}.in_proj._extra_state", EXTRA_STATE, (1,), (0,)),
        f"{PREFIX}.dt_bias": _ten(f"{PREFIX}.dt_bias", torch.arange(4.0)),
    }
    ck = _write_torch_dist_checkpoint(tmp_path, {"model": full})
    state = {"model": bare}
    before = {k: _read_key(v) for k, v in state["model"].items()}
    _remap_base_read_keys(state, ck, 1, peft_format=False)
    assert {k: _read_key(v) for k, v in state["model"].items()} == before
    out = dc.load(state, ck, TorchDistLoadShardedStrategy())["model"]
    assert torch.equal(out[f"{PREFIX}.in_proj.weight"], torch.arange(16.0).reshape(4, 4))
    assert out[f"{PREFIX}.in_proj._extra_state"] == EXTRA_STATE
