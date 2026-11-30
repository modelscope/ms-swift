# Copyright (c) ModelScope Contributors. All rights reserved.
"""A7 (gap_20261129 L1 wiring extension): Rollout/Train/Reward/Generation Config field->reader.

CPU PR-tier durable guards for the verified wiring paths (the exhaustive sum-checked classification
lives in scripts/wire_through_guard.py + results/H/a_wiring/VERDICT.md). Each test exercises the REAL
product function with a perturbed value and asserts the value arrives -- a dispatch that does not
resolve fails here. No mocks, no source writes.

Covered:
  * RolloutConfig vllm_*/sglang_* engine knobs -> build_engine_args (asdict prefix dispatch).
  * GenerationConfig sampling knobs -> sampling_params_dict (getattr-loop dispatch).
  * RewardConfig orm_*/prm_* companions -> resolve_channel (f-string getattr dispatch).
  * GATE_ONLY findings: TrainConfig galore_optim_per_parameter / galore_with_embedding rejected.
  * GenerationConfig unsupported knobs rejected (num_beams>1, structured_outputs_regex, lone top_logprobs).
  * DEAD finding regression guard: TrainConfig.use_cache has no reader in the training-wiring core.
"""

from pathlib import Path

import pytest

from swift.dev.builder.sampler import build_engine_args, sampling_params_dict
from swift.dev.config import GenerationConfig, RewardConfig, RolloutConfig, TrainConfig

DEV = Path(__file__).resolve().parents[4] / "swift" / "dev"


_INT_SUFFIXES = ("_size", "_steps", "_topk", "_tokens", "_length", "_num_seqs", "_model_len", "_timeout")


def _perturb_knob(field, default):
    """A value off the default, type-matched; None sentinel means 'skip this field'."""
    if isinstance(default, bool):
        return not default
    if isinstance(default, int):
        return default + 7
    if isinstance(default, float):
        return default + 0.25
    if isinstance(default, str):
        return default + "_a7"
    if default is None:
        return 7 if field.endswith(_INT_SUFFIXES) else 0.25
    if isinstance(default, dict):
        return {"a7": 2}
    return None


@pytest.mark.parametrize("backend,prefix", [("vllm", "vllm_"), ("sglang", "sglang_")])
def test_rollout_engine_knob_dispatch(backend, prefix):
    """Every engine-prefix knob perturbed off its default must arrive in build_engine_args."""
    rc = RolloutConfig()
    rename = {"tp_size": "tensor_parallel_size", "dp_size": "data_parallel_size"}
    for field in rc.__dataclass_fields__:
        if not field.startswith(prefix):
            continue
        probe = RolloutConfig()
        if field.endswith("engine_kwargs"):
            setattr(probe, field, {"__a7__": 1})
            assert build_engine_args(backend, None, probe).get("__a7__") == 1
            continue
        val = _perturb_knob(field, getattr(probe, field))
        if val is None:
            continue
        setattr(probe, field, val)
        key = field[len(prefix) :]
        if backend == "sglang":
            key = rename.get(key, key)
        assert build_engine_args(backend, None, probe).get(key) == val, field


def test_generation_sampling_dispatch():
    gc = GenerationConfig(
        max_new_tokens=33,
        temperature=0.31,
        top_k=9,
        top_p=0.71,
        repetition_penalty=1.31,
        stop_words=["A7STOP"],
        logprobs=True,
        top_logprobs=4,
    )
    params = sampling_params_dict(gc)
    assert params["max_tokens"] == 33
    assert params["temperature"] == 0.31
    assert params["top_k"] == 9
    assert params["top_p"] == 0.71
    assert params["repetition_penalty"] == 1.31
    assert params["stop"] == ["A7STOP"]
    assert params["logprobs"] == 4


def test_generation_top_k_zero_maps_to_minus_one():
    assert sampling_params_dict(GenerationConfig(top_k=0))["top_k"] == -1


@pytest.mark.parametrize("channel", ["orm", "prm"])
def test_reward_companion_dispatch(channel):
    """The recipe/utils.py f-string getattr companions must reach the resolved RewardSpec."""
    from swift.dev.reward.scorer import ChannelCompanions, resolve_channel

    rc = RewardConfig()
    setattr(rc, channel, ["http://127.0.0.1:9/v1"])  # API-judge branch: no hub access
    setattr(rc, f"{channel}_adapters", ["a7ad"])
    setattr(rc, f"{channel}_model_type", ["a7mt"])
    setattr(rc, f"{channel}_task_type", ["seq_cls"])
    setattr(rc, f"{channel}_model_revision", ["a7rev"])
    setattr(rc, f"{channel}_template", ["a7tpl"])
    setattr(rc, f"{channel}_parallel_spec", "tp2")
    plan = resolve_channel(
        list(getattr(rc, channel)),
        ChannelCompanions(
            adapters=getattr(rc, f"{channel}_adapters"),
            model_types=getattr(rc, f"{channel}_model_type"),
            task_types=getattr(rc, f"{channel}_task_type", None),
            model_revisions=getattr(rc, f"{channel}_model_revision"),
            template_names=getattr(rc, f"{channel}_template"),
            parallel_spec=getattr(rc, f"{channel}_parallel_spec"),
        ),
        channel=channel,
        sampler_model="a7-policy",
        backend="vllm",
    )
    spec = plan.specs[0]
    assert spec.adapter == "a7ad"
    assert spec.model_type == "a7mt"
    assert spec.revision == "a7rev"
    assert spec.template_name == "a7tpl"
    assert spec.parallel_spec == "tp2"


@pytest.mark.parametrize("field", ["galore_optim_per_parameter", "galore_with_embedding"])
def test_galore_unsupported_gate(field):
    """GATE_ONLY finding: the two legacy GaLore knobs are rejected, never wired (twinkle has no impl)."""
    from swift.dev.config.validate import _check_galore

    tc = TrainConfig(use_galore=True, **{field: True})
    with pytest.raises(NotImplementedError):
        _check_galore(tc, None)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_beams": 2},
        {"structured_outputs_regex": "[a-z]+"},
        {"top_logprobs": 3},  # without logprobs=True
    ],
)
def test_generation_unsupported_gate(kwargs):
    with pytest.raises(ValueError):
        sampling_params_dict(GenerationConfig(**kwargs))


def test_use_cache_dead_knob_finding():
    """A7 DEAD finding (registered in VERDICT.md): TrainConfig.use_cache has no behavioral reader.

    Narrow durable guard: the training-wiring core (model/optimizer builders + the supervised/offline
    loops) must not reference use_cache. Today the only `use_cache` reads in swift/dev are on HF model
    configs / forward kwargs, never on TrainConfig -- so the declared knob is inert. If a future fix
    wires it into these modules, this guard alerts and the VERDICT finding should be revisited.
    """
    assert "use_cache" in TrainConfig.__dataclass_fields__
    core = [
        "builder/model.py",
        "builder/optimizer.py",
        "recipe/supervised.py",
        "recipe/offline.py",
        "recipe/sft/run_sft.py",
    ]
    for rel in core:
        text = (DEV / rel).read_text(encoding="utf-8")
        assert "use_cache" not in text, f"{rel} now references use_cache -- revisit A7 DEAD finding"
