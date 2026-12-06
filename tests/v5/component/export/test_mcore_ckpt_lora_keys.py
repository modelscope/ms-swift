# Copyright (c) ModelScope Contributors. All rights reserved.
"""Zero-card key-mapping tests for reading a LoRA-wrapped Megatron checkpoint as the export base.

A-07 / MAIN-REG E2 regression: a LoRA-training ``torch_dist`` checkpoint stores every targeted
linear's frozen base tensors under ``base_layer.`` -- on a hybrid linear-attention model (Qwen3.5)
that includes the fused TE layernorm, ``...self_attention.in_proj.base_layer.layer_norm_weight``.
``swift export --to_hf --mcore_model <lora ckpt> --mcore_adapter <lora ckpt>`` loads the base into
a BARE model, whose read keys carry no wrapper segment, so the torch_dist planner died with
``KeyError: ... in_proj.layer_norm_weight from model not in state dict``.
``_remap_wrapped_read_keys`` translates absent read keys onto the wrapped names the checkpoint
actually holds; these tests pin that mapping with real mcore ShardedTensor/ShardedObject/
ShardedTensorFactory objects (CPU only, no model, no GPU).
"""

import torch
from megatron.core.dist_checkpointing.mapping import ShardedObject, ShardedTensor
from megatron.core.transformer.mlp import apply_swiglu_sharded_factory

from swift.dev.recipe.export.mcore_ckpt import _filter_adapter_state_dict, _remap_wrapped_read_keys

PREFIX = "language_model.decoder.layers.0.self_attention"


def _ten(key, shape=(4, 4)):
    return ShardedTensor.from_rank_offsets(key, torch.zeros(shape))


def _obj(key, offset=0, shape=1):
    return ShardedObject(key, None, (shape,), (offset,))


def _lora_ckpt_keys():
    """The read-key set of a LoRA-wrapped hybrid-attention checkpoint (as saved by v5 training):
    targeted linears keep base tensors + TE extra state under ``base_layer.``, LoRA deltas under
    ``lora_A/B.default.``, and the non-linear GDN tensors stay unwrapped."""
    keys = set()
    for module in (
        f"{PREFIX}.in_proj",
        f"{PREFIX}.out_proj",
        "language_model.decoder.layers.0.mlp.linear_fc1",
        "language_model.decoder.layers.0.mlp.linear_fc2",
    ):
        keys.add(f"{module}.base_layer.weight")
        keys.add(f"{module}.base_layer._extra_state/shard_0_1")
        keys.add(f"{module}.lora_A.default.weight")
        keys.add(f"{module}.lora_B.default.weight")
    # the fused TE layernorm inside in_proj / linear_fc1 -- a base (non-LoRA) parameter
    keys.add(f"{PREFIX}.in_proj.base_layer.layer_norm_weight")
    keys.add("language_model.decoder.layers.0.mlp.linear_fc1.base_layer.layer_norm_weight")
    # GDN tensors that are not LoRA targets: saved unwrapped
    for plain in (f"{PREFIX}.dt_bias", f"{PREFIX}.A_log", f"{PREFIX}.conv1d.weight", f"{PREFIX}.out_norm.weight"):
        keys.add(plain)
    return keys


def _bare_model_sd():
    """The load template a BARE hybrid-attention model produces for the same layer."""
    return {
        f"{PREFIX}.in_proj.layer_norm_weight": _ten(f"{PREFIX}.in_proj.layer_norm_weight", (4,)),
        f"{PREFIX}.in_proj.weight": _ten(f"{PREFIX}.in_proj.weight"),
        f"{PREFIX}.in_proj._extra_state": _obj(f"{PREFIX}.in_proj._extra_state"),
        f"{PREFIX}.out_proj.weight": _ten(f"{PREFIX}.out_proj.weight"),
        f"{PREFIX}.dt_bias": _ten(f"{PREFIX}.dt_bias", (4,)),
        f"{PREFIX}.A_log": _ten(f"{PREFIX}.A_log", (4,)),
        f"{PREFIX}.conv1d.weight": _ten(f"{PREFIX}.conv1d.weight"),
        f"{PREFIX}.out_norm.weight": _ten(f"{PREFIX}.out_norm.weight", (4,)),
    }


def _read_key(v):
    return v.unique_key if isinstance(v, ShardedObject) else v.key


def test_bare_model_reads_wrapped_lora_checkpoint():
    """The A-07 failure shape: every absent base read key lands on the checkpoint's wrapped name;
    the local dict keys (what the bare model loads under) are untouched."""
    sd = _bare_model_sd()
    ckpt_keys = _lora_ckpt_keys()
    n = _remap_wrapped_read_keys(sd, ckpt_keys)
    assert n == 4  # in_proj.layer_norm_weight / in_proj.weight / in_proj._extra_state / out_proj.weight
    assert sd[f"{PREFIX}.in_proj.layer_norm_weight"].key == f"{PREFIX}.in_proj.base_layer.layer_norm_weight"
    assert sd[f"{PREFIX}.in_proj.weight"].key == f"{PREFIX}.in_proj.base_layer.weight"
    assert sd[f"{PREFIX}.in_proj._extra_state"].unique_key == f"{PREFIX}.in_proj.base_layer._extra_state/shard_0_1"
    assert sd[f"{PREFIX}.out_proj.weight"].key == f"{PREFIX}.out_proj.base_layer.weight"
    # non-target GDN tensors already match and must not move
    for plain in ("dt_bias", "A_log", "conv1d.weight", "out_norm.weight"):
        assert sd[f"{PREFIX}.{plain}"].key == f"{PREFIX}.{plain}"
    # local keys unchanged; every read key now exists in the checkpoint
    assert all(_read_key(v) in ckpt_keys for v in sd.values())
    assert f"{PREFIX}.in_proj.layer_norm_weight" in sd


def test_full_checkpoint_is_untouched():
    """A full (unwrapped) checkpoint already matches the bare model: the fallback is a no-op."""
    sd = _bare_model_sd()
    ckpt_keys = {v.key if not isinstance(v, ShardedObject) else v.unique_key for v in sd.values()}
    assert _remap_wrapped_read_keys(sd, ckpt_keys) == 0


def test_genuinely_missing_key_still_fails_loudly():
    """A key absent under BOTH names is not silently rewritten -- the planner must still raise."""
    sd = {"x.missing.weight": _ten("x.missing.weight")}
    assert _remap_wrapped_read_keys(sd, {"x.other.weight"}) == 0
    assert sd["x.missing.weight"].key == "x.missing.weight"


def test_swiglu_factory_children_follow_the_remapped_key():
    """linear_fc1's weight is a swiglu ShardedTensorFactory; its children derive their read keys
    from the factory key, so remapping the factory must make every built child key exist."""
    key = "language_model.decoder.layers.0.mlp.linear_fc1.weight"
    factory = apply_swiglu_sharded_factory(_ten(key, (8, 4)), (), singleton_local_shards=False)
    sd = {key: factory}
    ckpt_keys = _lora_ckpt_keys()
    assert _remap_wrapped_read_keys(sd, ckpt_keys) == 1
    children = factory.build()
    assert all(child.key in ckpt_keys for child in children)
    assert all(child.key == "language_model.decoder.layers.0.mlp.linear_fc1.base_layer.weight" for child in children)


def test_swiglu_factory_singleton_shards():
    """Under singleton_local_shards the children carry '_w'/'_v' suffixes; the wrapped candidate
    is accepted when those exist in the checkpoint."""
    key = "language_model.decoder.layers.0.mlp.linear_fc1.weight"
    factory = apply_swiglu_sharded_factory(_ten(key, (8, 4)), (), singleton_local_shards=True)
    sd = {key: factory}
    wrapped = key.replace(".weight", ".base_layer.weight")
    ckpt_keys = {f"{wrapped}_w", f"{wrapped}_v"}
    assert _remap_wrapped_read_keys(sd, ckpt_keys) == 1
    assert all(child.key in ckpt_keys for child in factory.build())


def test_modules_to_save_wrapped_name():
    """A checkpoint may store a fully-trained member under modules_to_save.default."""
    sd = {"output_layer.weight": _ten("output_layer.weight")}
    ckpt_keys = {"output_layer.modules_to_save.default.weight"}
    assert _remap_wrapped_read_keys(sd, ckpt_keys) == 1
    assert sd["output_layer.weight"].key == "output_layer.modules_to_save.default.weight"


def test_nested_structures_are_visited():
    """sharded_state_dict can nest dicts/lists (vpp, expert lists); the walk reaches them all."""
    inner = _ten(f"{PREFIX}.in_proj.layer_norm_weight", (4,))
    sd = {"decoder": {"layers": [{f"{PREFIX}.in_proj.layer_norm_weight": inner}]}}
    assert _remap_wrapped_read_keys(sd, _lora_ckpt_keys()) == 1
    assert inner.key == f"{PREFIX}.in_proj.base_layer.layer_norm_weight"


def test_filter_then_remap_roundtrip_for_wrapped_and_bare_models():
    """End-to-end key contract of the base load (peft_format=False), both model shapes:

    - BARE model + LoRA checkpoint (the export path): lora keys dropped, base read keys remapped.
    - WRAPPED model + LoRA checkpoint (legacy resume shape): the filter strips 'base_layer.',
      the remap puts the READ key back while the local key stays unwrapped for load_state_dict.
    In both cases every surviving read key exists in the checkpoint.
    """
    ckpt_keys = _lora_ckpt_keys()
    # bare model template
    state = {"model": _bare_model_sd()}
    _filter_adapter_state_dict(state, peft_format=False)
    _remap_wrapped_read_keys(state["model"], ckpt_keys)
    assert all(_read_key(v) in ckpt_keys for v in state["model"].values())
    # wrapped model template: same tensors under base_layer names + lora entries
    wrapped = {}
    for k, v in _bare_model_sd().items():
        if isinstance(v, ShardedObject):
            wrapped[k.replace("._extra_state", ".base_layer._extra_state")] = _obj(
                k.replace("._extra_state", ".base_layer._extra_state")
            )
        elif k.endswith(("in_proj.weight", "in_proj.layer_norm_weight", "out_proj.weight")):
            nk = k.rsplit(".", 1)[0] + ".base_layer." + k.rsplit(".", 1)[1]
            wrapped[nk] = _ten(nk, tuple(v.local_shape))
        else:
            wrapped[k] = v
    wrapped[f"{PREFIX}.in_proj.lora_A.default.weight"] = _ten(f"{PREFIX}.in_proj.lora_A.default.weight", (8, 4))
    wrapped[f"{PREFIX}.in_proj.lora_B.default.weight"] = _ten(f"{PREFIX}.in_proj.lora_B.default.weight", (4, 8))
    state = {"model": wrapped}
    _filter_adapter_state_dict(state, peft_format=False)
    assert not any(".lora_A." in k or ".lora_B." in k for k in state["model"])
    assert not any("base_layer." in k for k in state["model"])  # local keys stripped for the bare load
    _remap_wrapped_read_keys(state["model"], ckpt_keys)
    assert all(_read_key(v) in ckpt_keys for v in state["model"].values())
    assert state["model"][f"{PREFIX}.in_proj.layer_norm_weight"].key == f"{PREFIX}.in_proj.base_layer.layer_norm_weight"
