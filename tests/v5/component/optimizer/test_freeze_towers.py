# Copyright (c) ModelScope Contributors. All rights reserved.

"""freeze_llm / freeze_vit / freeze_aligner must be consumed by the FULL-parameter path too.

Ruling IDE_RULINGS_1206 §6: under ``--tuner full`` the freeze_* knobs were silently inert --
only the LoRA ``_patch_adapter`` path consumed them. The fix threads them through
``apply_full_param_freeze`` -> twinkle ``TrainableModel.freeze_parameters(freeze_towers=...)``,
where each backend resolves the tower prefixes in its OWN parameter-name space (HF prefixes on
transformers, mcore prefixes on megatron). These CPU-only guards cover:

  - twinkle's ``_tower_freeze_names`` -- the legacy ``_init_multimodal_full`` split semantics
    (freeze flag -> freeze prefixes; an UNFROZEN aligner -> trainable prefixes; generator always
    frozen; empty partition -> inert),
  - the merged ordering: user ``trainable_parameters`` still wins over a tower freeze,
  - dev's ``apply_full_param_freeze`` forwarding (with and without a TunerConfig; the legacy
    five-knob call shape is unchanged),
  - the CLI parse: a full TunerConfig with EXPLICIT freeze_* knobs survives ``select_tuner`` /
    ``_select_megatron_tuner``; a default full config still folds to None,
  - the backend ``_tower_prefixes`` hooks (transformers model_arch dict; megatron visual_cls
    class attributes), without loading weights or touching a GPU.
"""

from types import SimpleNamespace

import pytest
import torch

# --- twinkle pure core: _tower_freeze_names ---------------------------------------------------------


def _prefixes():
    return {
        "language_model": ["model.language_model", "lm_head"],
        "vision_tower": ["model.visual"],
        "aligner": ["model.visual.merger"],
        "generator": ["talker.generator"],
    }


def test_default_full_freezes_vit_and_aligner_not_llm():
    from twinkle.model.base import _tower_freeze_names

    freeze, trainable = _tower_freeze_names(
        _prefixes(), {"language_model": False, "vision_tower": True, "aligner": True}
    )
    assert freeze == ["model.visual", "model.visual.merger", "talker.generator"]
    assert trainable == []


def test_unfrozen_aligner_becomes_explicitly_trainable():
    # legacy _init_multimodal_full: freeze_aligner=False adds the aligner to trainable_parameters
    # so it survives a broad freeze_parameters / freeze_parameters_ratio.
    from twinkle.model.base import _tower_freeze_names

    freeze, trainable = _tower_freeze_names(
        _prefixes(), {"language_model": False, "vision_tower": True, "aligner": False}
    )
    assert freeze == ["model.visual", "talker.generator"]
    assert trainable == ["model.visual.merger"]


def test_freeze_llm_freezes_the_language_side():
    from twinkle.model.base import _tower_freeze_names

    freeze, trainable = _tower_freeze_names(
        _prefixes(), {"language_model": True, "vision_tower": False, "aligner": False}
    )
    assert freeze == ["model.language_model", "lm_head", "talker.generator"]
    assert trainable == ["model.visual.merger"]


def test_generator_always_frozen_and_empty_partition_inert():
    from twinkle.model.base import _tower_freeze_names

    # A plain LLM has an empty partition: every knob is inert (no name matches anything).
    empty = {role: [] for role in ("language_model", "vision_tower", "aligner", "generator")}
    freeze, trainable = _tower_freeze_names(empty, {"language_model": True, "vision_tower": True, "aligner": False})
    assert freeze == [] and trainable == []
    # Missing roles read as empty, not KeyError.
    freeze, trainable = _tower_freeze_names({}, {"vision_tower": True})
    assert freeze == [] and trainable == []


def test_user_trainable_wins_over_tower_freeze():
    from twinkle.model.base import _freeze_then_activate, _tower_freeze_names

    tower_freeze, tower_trainable = _tower_freeze_names(
        _prefixes(), {"language_model": False, "vision_tower": True, "aligner": True}
    )
    named = [
        (n, torch.nn.Parameter(torch.zeros(2)))
        for n in (
            "model.visual.blocks.0.attn.weight",
            "model.visual.merger.linear_fc1.weight",
            "model.language_model.layers.0.mlp.weight",
        )
    ]
    # The merge apply_full_param_freeze performs: user lists + tower lists, one freeze call.
    _freeze_then_activate(
        named,
        freeze_names=["model.language_model.layers.0"] + tower_freeze,
        trainable_names=["model.visual.blocks.0"] + tower_trainable,
    )
    assert [p.requires_grad for _, p in named] == [True, False, False]


# --- dev forwarding: apply_full_param_freeze with a TunerConfig -------------------------------------


class _RecordingModel:
    def __init__(self):
        self.calls = []

    def freeze_parameters(self, **kwargs):
        self.calls.append(kwargs)


def test_full_tuner_config_forwards_freeze_towers():
    from swift.dev.builder import apply_full_param_freeze
    from swift.dev.config import TrainConfig, TunerConfig

    model = _RecordingModel()
    apply_full_param_freeze(model, TrainConfig(), TunerConfig(tuner="full"))
    assert model.calls == [
        {
            "freeze_ratio": 0.0,
            "freeze_names": [],
            "freeze_regex": None,
            "trainable_names": [],
            "trainable_regex": None,
            "freeze_towers": {"language_model": False, "vision_tower": True, "aligner": True},
        }
    ]


def test_full_tuner_config_merges_with_train_knobs():
    from swift.dev.builder import apply_full_param_freeze
    from swift.dev.config import TrainConfig, TunerConfig

    model = _RecordingModel()
    apply_full_param_freeze(
        model,
        TrainConfig(freeze_parameters=["a"], trainable_parameters=["b"], freeze_parameters_ratio=0.25),
        TunerConfig(tuner="full", freeze_llm=True, freeze_vit=False, freeze_aligner=False),
    )
    assert model.calls == [
        {
            "freeze_ratio": 0.25,
            "freeze_names": ["a"],
            "freeze_regex": None,
            "trainable_names": ["b"],
            "trainable_regex": None,
            "freeze_towers": {"language_model": True, "vision_tower": False, "aligner": False},
        }
    ]


def test_none_train_config_with_tuner_still_freezes_towers():
    from swift.dev.builder import apply_full_param_freeze
    from swift.dev.config import TunerConfig

    model = _RecordingModel()
    apply_full_param_freeze(model, None, TunerConfig(tuner="full"))
    assert len(model.calls) == 1
    assert model.calls[0]["freeze_towers"] == {"language_model": False, "vision_tower": True, "aligner": True}


def test_legacy_two_arg_call_shape_unchanged():
    # The five-knob forwarding without a TunerConfig must not grow a freeze_towers key (the
    # existing test_freeze_parameters.py contract), and stays a no-op when nothing is set.
    from swift.dev.builder import apply_full_param_freeze
    from swift.dev.config import TrainConfig

    model = _RecordingModel()
    apply_full_param_freeze(model, TrainConfig())
    assert model.calls == []
    apply_full_param_freeze(model, TrainConfig(freeze_parameters=["x"]))
    assert model.calls == [
        {
            "freeze_ratio": 0.0,
            "freeze_names": ["x"],
            "freeze_regex": None,
            "trainable_names": [],
            "trainable_regex": None,
        }
    ]


# --- CLI parse: explicit freeze knobs survive the full->None fold -----------------------------------


def _sft_argv(*extra):
    return ["--model", "m", "--load_args", "false", "--dataset", "d", *extra]


def test_default_full_still_folds_to_none():
    from swift.dev.cli.sft import parse_sft_configs

    configs = parse_sft_configs(_sft_argv("--tuner", "full"))
    assert configs["tuner_config"] is None


def test_explicit_freeze_knobs_survive_full_fold():
    from swift.dev.cli.sft import parse_sft_configs
    from swift.dev.config.adapter_config import has_adapter

    configs = parse_sft_configs(_sft_argv("--tuner", "full", "--freeze_vit", "false"))
    tuner = configs["tuner_config"]
    assert tuner is not None and tuner.tuner == "full" and tuner.freeze_vit is False
    assert not has_adapter(tuner)  # still the full-parameter path
    # 7a4c6f027 switched select_tuner to VALUE comparison (keeps_full_freeze: "the value is
    # compared, not the explicit-field set") so a restored knob survives too. An explicit value
    # EQUAL to the class default therefore folds to None -- harmless: the folded spelling gets
    # the same defaults in apply_full_param_freeze. (The pre-fix explicit-field contract kept it.)
    configs = parse_sft_configs(_sft_argv("--tuner", "full", "--freeze_vit", "true"))
    assert configs["tuner_config"] is None


def test_megatron_full_keeps_explicit_freeze_knobs():
    from swift.dev.cli._megatron_compat import _select_megatron_tuner
    from swift.dev.config import TunerConfig

    default_full = TunerConfig(tuner="full")
    assert _select_megatron_tuner(default_full) is None
    explicit = TunerConfig(tuner="full", freeze_aligner=False)
    assert "freeze_aligner" in explicit._explicit_fields  # Config.__new__ records named fields
    kept = _select_megatron_tuner(explicit)
    assert kept is explicit


# --- backend hooks: each backend resolves prefixes in its own name space ----------------------------


def test_transformers_tower_prefixes_from_model_arch():
    from twinkle.model.transformers.transformers import TransformersModel

    model = object.__new__(TransformersModel)
    model.model_arch = {
        "language_model": ["model.language_model", "lm_head"],
        "vision_tower": ["model.visual"],
        "aligner": ["model.visual.merger"],
        "generator": ["talker.generator"],
    }
    prefixes = model._tower_prefixes()
    assert prefixes["vision_tower"] == ["model.visual"]
    assert prefixes["aligner"] == ["model.visual.merger"]
    assert prefixes["language_model"] == ["model.language_model", "lm_head"]
    assert prefixes["generator"] == ["talker.generator"]
    # A plain LLM (no partition) resolves to empty roles, never KeyError.
    model.model_arch = {}
    prefixes = model._tower_prefixes()
    assert all(prefixes[role] == [] for role in ("language_model", "vision_tower", "aligner", "generator"))


def test_megatron_tower_prefixes_from_visual_cls():
    from twinkle.model.megatron.megatron import MegatronModel

    class _VisualCls:
        _vision_tower = ["blocks", "patch_embed"]
        _aligner = ["merger"]

    chunk = SimpleNamespace(model_meta=SimpleNamespace(visual_cls=_VisualCls))
    model = object.__new__(MegatronModel)
    model.model = [chunk]
    prefixes = model._tower_prefixes()
    # mcore name space: visual.* -- NOT the HF model.visual.* prefixes.
    assert prefixes["vision_tower"] == ["visual.blocks", "visual.patch_embed"]
    assert prefixes["aligner"] == ["visual.merger"]
    assert prefixes["language_model"] == ["language_model"]
    # A plain GPTModel chunk has no visual_cls: every role stays empty.
    model.model = [SimpleNamespace(model_meta=SimpleNamespace())]
    prefixes = model._tower_prefixes()
    assert all(v == [] for v in prefixes.values())


def test_base_hook_default_is_empty():
    from twinkle.model.base import TrainableModel

    # TrainableModel is abstract; the base hook ignores self and returns an empty partition,
    # so freeze_towers is inert on any backend that does not override it.
    assert TrainableModel._tower_prefixes(None) == {}
