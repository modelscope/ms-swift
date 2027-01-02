# Copyright (c) ModelScope Contributors. All rights reserved.
"""MTP config, training-gate and rollout contract.

Megatron's forward_only schedule leaves training mode and autograd enabled, so the gate must be
told explicitly; RL batches carry mtp_labels separately because labels are popped for log-prob
computation.
"""
from __future__ import annotations

import pytest
import tempfile
from types import SimpleNamespace

# === The config contract (pure function of the Configs, no I/O) ===


def _configs(**model_overrides):
    from swift.dev.config import DatasetConfig, DistributedConfig, ModelConfig, TemplateConfig, TrainConfig
    return {
        'model_config': ModelConfig(model='dummy', **model_overrides),
        'template_config': TemplateConfig(template='qwen2_5'),
        'dataset_config': DatasetConfig(dataset=['dummy']),
        'train_config': TrainConfig(),
        'distributed_config': DistributedConfig(backend='megatron', parallel_spec='dp1'),
    }


def _validate(**model_overrides):
    from swift.dev.config import validate_configs
    validate_configs(**_configs(**model_overrides))


def test_mtp_off_by_default_is_accepted():
    _validate()


def test_loading_mtp_without_training_it_is_a_valid_combination():
    """The "carry the heads to the exported checkpoint" case, which serving then uses as a drafter."""
    _validate(mtp_num_layers=1)
    # The default loss factor (0.1) is dropped by process_configs when the head is frozen and the
    # factor was not named by hand; validate sees the normalized None and accepts the frozen head.
    _validate(mtp_num_layers=1, mtp_freeze=True, mtp_loss_scaling_factor=None)


def test_joint_training_is_the_default_when_a_depth_is_set():
    """``mtp_num_layers`` alone trains the heads; megatron derives MTP targets from input_ids
    when no labels reach the model, so no second enable flag is needed."""
    _validate(mtp_num_layers=1, mtp_loss_scaling_factor=0.2)
    _validate(mtp_num_layers=2, mtp_decoder_input_detach=True)


@pytest.mark.parametrize('attr, value', [
    ('mtp_loss_scaling_factor', 0.2),
    ('mtp_freeze', True),
    ('mtp_decoder_input_detach', True),
])
def test_every_dependent_knob_requires_mtp_num_layers(attr, value):
    """Without ``mtp_num_layers`` no MTP block exists, so these would configure nothing at all."""
    with pytest.raises(ValueError, match='mtp_num_layers'):
        _validate(mtp_num_layers=None, **{attr: value})


def test_mtp_is_rejected_on_the_transformers_backend():
    """MTP lives in mcore-bridge; the HF path has no equivalent, so it cannot be quietly dropped."""
    from swift.dev.config import DistributedConfig, validate_configs
    kwargs = _configs(mtp_num_layers=1)
    kwargs['distributed_config'] = DistributedConfig(backend='hf')
    with pytest.raises(ValueError, match='megatron backend'):
        validate_configs(**kwargs)


def test_loss_scaling_cannot_be_combined_with_a_frozen_head():
    """Both knobs describe the MTP loss; freezing mutes every target, so the factor scales zero."""
    with pytest.raises(ValueError, match='mtp_freeze'):
        _validate(mtp_num_layers=1, mtp_freeze=True, mtp_loss_scaling_factor=0.2)


def test_zero_layers_is_rejected_rather_than_read_as_off():
    """``0`` looks like "off" but reaches mcore as a configured-but-empty MTP block; None means off."""
    with pytest.raises(ValueError, match='must be >= 1'):
        _validate(mtp_num_layers=0, )


def test_lora_plus_joint_training_warns_instead_of_failing():
    """LoRA freezes base params and MTP layers are base params, but an adapter may cover them
    ('all-linear'); undecidable here, so warn and let twinkle re-check against the built model."""
    from swift.dev.config import ModelConfig, TunerConfig
    from swift.dev.config.validate import _check_mtp
    messages = _warnings_from(lambda: _check_mtp(
        ModelConfig(model='dummy', mtp_num_layers=1),
        is_megatron=True,
        tuner_config=TunerConfig(tuner='lora'),
    ))
    assert any('mtp_num_layers' in message for message in messages)


# === The builder mapping (ModelConfig -> mcore-bridge ModelConfig kwargs) ===


def _mtp_kwargs(**model_overrides):
    from swift.dev.builder.model import _apply_mtp_kwargs
    from swift.dev.config import ModelConfig
    kwargs: dict = {}
    strict: set = set()
    _apply_mtp_kwargs(kwargs, ModelConfig(model='dummy', **model_overrides), strict)
    return kwargs


def test_no_mtp_kwarg_leaks_when_mtp_is_off():
    """An MTP-free run forwards no MTP kwargs."""
    assert _mtp_kwargs() == {}


def test_unset_scaling_factor_is_not_forwarded_as_none():
    """mcore's own default is 0.1; forwarding None would overwrite it with None. The boolean knobs
    carry their own (False) defaults through -- only None means "leave mcore's default alone".
    mtp_shared_weights defaults to None (auto): unset, it is NOT forwarded, so the bridge detects
    sharing from the checkpoint even under an explicit --mtp_num_layers."""
    assert _mtp_kwargs(mtp_num_layers=1) == {
        'mtp_num_layers': 1,
        'mtp_loss_scaling_factor': 0.1,
        'mtp_freeze': False,
        'mtp_decoder_input_detach': False,
        'mtp_allow_random_init': False,
    }


def test_explicit_depth_keeps_shared_weights_auto_unless_named():
    """An explicit --mtp_num_layers must not forward a False mtp_shared_weights default: that would
    tell the bridge to skip sharing detection and build one weight set per logical depth on a
    repeated-field family. Unset stays auto (absent); an explicit False still overrides."""
    assert 'mtp_shared_weights' not in _mtp_kwargs(mtp_num_layers=3)
    assert _mtp_kwargs(mtp_num_layers=3, mtp_shared_weights=False)['mtp_shared_weights'] is False


def test_each_knob_reaches_the_bridge_under_its_own_name():
    assert _mtp_kwargs(
        mtp_num_layers=2,
        mtp_loss_scaling_factor=0.2,
        mtp_decoder_input_detach=True,
        mtp_shared_weights=True,
    ) == {
        'mtp_num_layers': 2,
        'mtp_loss_scaling_factor': 0.2,
        'mtp_decoder_input_detach': True,
        'mtp_freeze': False,
        'mtp_shared_weights': True,
        'mtp_allow_random_init': False,
    }


def test_the_bridge_config_declares_every_knob_the_builder_forwards():
    """Every forwarded kwarg must be a real field of the bridge ModelConfig or megatron
    TransformerConfig (its parent). Read statically: importing mcore_bridge needs a CUDA/TE stack."""
    bridge_fields = _dataclass_fields_from_source(_bridge_config_source(), 'ModelConfig')
    megatron_fields = _dataclass_fields_from_source(_megatron_transformer_config_source(), 'TransformerConfig')
    if bridge_fields is None or megatron_fields is None:
        pytest.skip('mcore-bridge / megatron-core sources not available for a static field check')

    forwarded = set(_mtp_kwargs(
        mtp_num_layers=2,
        mtp_loss_scaling_factor=0.2,
        mtp_decoder_input_detach=True,
    ))
    accepted = bridge_fields | megatron_fields
    # mtp_freeze is a bridge ModelConfig field: twinkle reads it non-destructively (get, not pop)
    # and forwards it, so the bridge owns the build-time freeze.
    bridge_consumed = forwarded
    assert 'mtp_freeze' in accepted, (
        'mtp_freeze must be a bridge ModelConfig field; twinkle forwards it so the bridge owns the '
        'build-time freeze (gpt_model._freeze_mtp)')
    assert bridge_consumed <= accepted, f'not accepted by mcore-bridge ModelConfig: {bridge_consumed - accepted}'
    # The knobs mcore-bridge owns must be its own, not silently satisfied by an upstream namesake.
    assert {'mtp_decoder_input_detach', 'mtp_shared_weights', 'mtp_allow_random_init'} <= bridge_fields


def _bridge_config_source():
    import importlib.util
    from pathlib import Path

    # find_spec locates the installed package without executing __init__ (which would pull in
    # megatron.core / CUDA); fall back to the in-repo layout.
    spec = importlib.util.find_spec('mcore_bridge')
    if spec and spec.submodule_search_locations:
        for root in spec.submodule_search_locations:
            candidate = Path(root) / 'config' / 'model_config.py'
            if candidate.exists():
                return candidate
    return (Path(__file__).resolve().parents[4] / 'mcore-bridge' / 'src' / 'mcore_bridge' / 'config'
            / 'model_config.py')


def _megatron_transformer_config_source():
    """megatron is a namespace package, so ``__file__`` is None and ``__path__`` is the way in."""
    import megatron
    from pathlib import Path
    for root in getattr(megatron, '__path__', []):
        candidate = Path(root) / 'core' / 'transformer' / 'transformer_config.py'
        if candidate.exists():
            return candidate
    return None


def _dataclass_fields_from_source(source, class_name: str):
    """Annotated field names in one class body, parsed from source. None when unavailable."""
    import ast
    if source is None or not source.exists():
        return None
    for node in ast.walk(ast.parse(source.read_text())):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            return {
                item.target.id
                for item in node.body if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name)
            }
    return None


# === The training gate (which passes feed the MTP heads) ===


def _gate(*, depth=1, **call):
    """Call _mtp_training_enabled unbound on a stub (construction needs a live process group);
    it reads only strategy.config.mtp_num_layers and its own arguments."""
    pytest.importorskip('twinkle', reason='needs twinkle for MegatronModel')
    from twinkle.model.megatron.megatron import MegatronModel
    from twinkle.model.megatron.mtp.mtp import MtpTrainingState

    stub = SimpleNamespace(
        strategy=SimpleNamespace(
            # ``mtp_num_layers`` is megatron/mcore-bridge's own field: the depth IS the switch.
            config=SimpleNamespace(mtp_num_layers=depth),
            # the first gated-in pass inspects the built model's MTP blocks; [] = none present,
            # which keeps the one-shot trainability check quiet without a real model.
            unwrap_model=lambda model: []),
        model=SimpleNamespace(),  # only read as the unwrap_model argument
        _mtp=MtpTrainingState(),
    )
    kwargs = {'forward_only': False, 'task': 'causal_lm', 'disable_lora': False}
    kwargs.update(call)
    return MegatronModel._mtp_training_enabled(stub, **kwargs)


def test_gate_open_on_a_plain_training_pass():
    assert _gate() is True


def test_gate_closed_when_no_depth_is_configured():
    """The default, and the reason an MTP-free run pays nothing for this feature existing."""
    assert _gate(depth=None) is False


def test_gate_closed_on_forward_only():
    """old/reference log-prob passes have no backward; megatron leaves training mode and autograd
    enabled on them, so no in-model check could catch this."""
    assert _gate(forward_only=True) is False


@pytest.mark.parametrize('task', ['embedding', 'seq_cls', 'reranker', 'generative_reranker'])
def test_gate_closed_for_pooling_tasks(task):
    """A pooling head has no next-token target to give the MTP heads."""
    assert _gate(task=task) is False


def test_gate_closed_on_the_base_policy_pass_of_a_lora_run():
    """``disable_lora`` marks a reference pass, whose gradients are discarded by construction."""
    assert _gate(disable_lora=True) is False


def test_a_frozen_head_never_enters_the_forward_graph():
    """``mtp_freeze`` skips the MTP block outright: not feeding a mask/labels keeps the frozen
    head out of the pass -- no loss, no gradient into the trunk, no wasted projection."""
    pytest.importorskip('twinkle', reason='needs twinkle for MegatronModel')
    from twinkle.model.megatron.megatron import MegatronModel
    from twinkle.model.megatron.mtp.mtp import MtpTrainingState

    state = MtpTrainingState()
    state.frozen = True
    stub = SimpleNamespace(
        strategy=SimpleNamespace(config=SimpleNamespace(mtp_num_layers=1), unwrap_model=lambda model: []),
        model=SimpleNamespace(),
        _mtp=state,
    )
    assert MegatronModel._mtp_training_enabled(stub, forward_only=False, task='causal_lm', disable_lora=False) is False


def test_the_loss_mask_is_unrolled_into_input_order():
    """The mask must arrive unrolled: completion_mask shares the labels' index and megatron rolls
    it again to align with the derived targets."""
    import torch
    from twinkle.model.megatron.mtp.mtp import MtpTrainingState

    state = MtpTrainingState()
    completion_mask = torch.tensor([[0, 0, 1, 1]])
    # rolled right by one: position i now carries label[i-1]'s validity
    assert state.loss_mask(completion_mask, None).tolist() == [[1.0, 0.0, 0.0, 1.0]]
    # labels are the fallback when a caller carries no completion_mask
    labels = torch.tensor([[-100, -100, 5, 6]])
    assert state.loss_mask(None, labels).tolist() == [[1.0, 0.0, 0.0, 1.0]]
    assert state.loss_mask(None, None) is None


def test_freeze_drops_the_heads_out_of_the_optimizer_but_keeps_them():
    """``mtp_freeze`` means "carry them to the export, keep them out of Adam", not "delete them"."""
    from twinkle.model.megatron.mtp.mtp import MtpTrainingState

    class _Param:

        def __init__(self):
            self.requires_grad = True

        def requires_grad_(self, flag):
            self.requires_grad = flag

    class _Heads:

        def __init__(self, count):
            self.params = [_Param() for _ in range(count)]

        def parameters(self):
            return iter(self.params)

    heads = _Heads(3)
    frozen = MtpTrainingState().freeze([SimpleNamespace(mtp=heads)])
    assert frozen == 3
    assert not any(parameter.requires_grad for parameter in heads.params)
    # The parameters are still there: the export reads them for the rollout weight sync.
    assert len(heads.params) == 3


# === The step recorder's metric drain ===


class _FakeModel:
    """A model whose metric call drains MTP on the actor, with a call counter for the recipe."""

    def __init__(self, mtp=None):
        self._mtp = mtp
        self.pop_calls = 0
        if mtp is None:
            # Absent attribute, matching the transformers backend / an MTP-free megatron run.
            del self.__dict__['_mtp']
            self._mtp = None
        else:
            self.pop_mtp_metrics = self._pop

    def _pop(self):
        self.pop_calls += 1
        # Drained: a second read returns nothing, which is what keeps the logged loss from growing.
        result, self._mtp = self._mtp, {}
        return result

    def calculate_metric(self, is_training):
        metrics = {'loss': 1.5, 'grad_norm': 0.25}
        if self._mtp is not None:
            metrics.update(self._pop())
        return metrics


def _recorder_with(model):
    from swift.dev.config import TrainConfig
    from swift.dev.recipe.utils import StepState

    # Go through the real __init__ so every construction-time invariant holds (_start_time,
    # max_steps, the counters, _output_dir, ...); record()'s console line reads them.
    recorder = StepState(
        model,
        TrainConfig(),
        gradient_accumulation_steps=1,
        max_steps=10,
        max_grad_norm=1.0,
        logging_config=None,
        output_dir=tempfile.mkdtemp(prefix='test_mtp_'))
    # This test drives only the metric drain: an identity tracker keeps the record verbatim, and a
    # bare namespace stands in for the real CallbackHandler (record() publishes loop position onto
    # handler.state and reads the one-shot should_log flag).
    recorder.tracker = SimpleNamespace(should_log=lambda step: False, log=lambda record, step: record)
    recorder.handler = SimpleNamespace(
        state=SimpleNamespace(), control=SimpleNamespace(should_log=False), on_log=lambda **kwargs: None)
    return recorder


def test_mtp_metrics_land_in_the_step_record():
    model = _FakeModel({'mtp_1_loss': 2.0, 'mtp_loss': 2.0, 'mtp_1_accept': 0.4})
    recorder = _recorder_with(model)
    recorder.record()
    record = recorder.history[-1]
    assert record['mtp_1_loss'] == 2.0
    assert record['mtp_loss'] == 2.0
    assert record['mtp_1_accept'] == 0.4
    assert record['loss'] == 1.5


def test_the_record_is_unchanged_when_the_model_has_no_mtp():
    recorder = _recorder_with(_FakeModel())
    recorder.record()
    assert set(recorder.history[-1]) == {'step', 'loss', 'grad_norm'}


def test_an_empty_drain_adds_no_keys():
    """MTP configured but nothing accumulated (e.g. a non-last pipeline stage) must not add noise."""
    recorder = _recorder_with(_FakeModel({}))
    recorder.record()
    assert set(recorder.history[-1]) == {'step', 'loss', 'grad_norm'}


def test_each_step_drains_exactly_once():
    """The actor drains once per step; an additional recipe-side pop would double the RPC count."""
    model = _FakeModel({'mtp_loss': 1.0})
    recorder = _recorder_with(model)
    recorder.record()
    recorder.record()
    assert model.pop_calls == 2
    assert recorder.history[0]['mtp_loss'] == 1.0
    assert 'mtp_loss' not in recorder.history[1]


# --- The legacy Megatron CLI bridge -----------------------------------------------------------
# legacy's mtp_loss_scaling_factor is non-Optional, so its default reads as an explicit choice
# and must be reconciled; --mtp_num_layers means "build and train" on both surfaces.


class _LegacyArgs:
    """Just the MTP surface of MegatronSftArguments, with legacy's own defaults."""

    def __init__(self, mtp_num_layers=None, mtp_loss_scaling_factor=0.1, mtp_decoder_input_detach=False):
        self.mtp_num_layers = mtp_num_layers
        self.mtp_loss_scaling_factor = mtp_loss_scaling_factor
        self.mtp_decoder_input_detach = mtp_decoder_input_detach


def _bridged(**kwargs):
    """A ModelConfig filled by the legacy same-name copy, then reconciled by _fix_mtp."""
    from swift.dev.cli._megatron_compat import _fix_mtp
    from swift.dev.config import ModelConfig
    args = _LegacyArgs(**kwargs)
    model_config = ModelConfig(model='dummy')
    for field in ('mtp_num_layers', 'mtp_loss_scaling_factor', 'mtp_decoder_input_detach'):
        setattr(model_config, field, getattr(args, field))
    _fix_mtp(model_config)
    return model_config


def _validate_bridged(model_config):
    """Run full cross-config validation over the already-built ModelConfig the bridge produced."""
    from swift.dev.config import validate_configs
    configs = _configs()
    configs['model_config'] = model_config
    validate_configs(**configs)


def test_a_legacy_run_without_mtp_stays_without_mtp():
    """Legacy's non-Optional mtp_loss_scaling_factor=0.1 is copied on every run; without
    reconciliation an ordinary non-MTP run would be rejected for configuring a factor."""
    model_config = _bridged()
    assert model_config.mtp_num_layers is None
    assert model_config.mtp_loss_scaling_factor is None
    _validate_bridged(model_config)  # must not raise


def test_legacy_mtp_num_layers_alone_still_trains_the_mtp_heads():
    """--mtp_num_layers means 'train them' on both surfaces; the depth is the switch, nothing
    to derive."""
    model_config = _bridged(mtp_num_layers=1)
    assert model_config.mtp_loss_scaling_factor == 0.1
    assert not model_config.mtp_freeze
    _validate_bridged(model_config)


def test_legacy_mtp_knobs_survive_the_bridge():
    model_config = _bridged(mtp_num_layers=2, mtp_loss_scaling_factor=0.2, mtp_decoder_input_detach=True)
    assert model_config.mtp_num_layers == 2
    assert model_config.mtp_loss_scaling_factor == 0.2
    assert model_config.mtp_decoder_input_detach is True
    _validate_bridged(model_config)


# === The rollout contract: a spec rollout is three pieces, not one knob ===


def _validate_rollout(**rollout_overrides):
    from swift.dev.config import RolloutConfig, validate_configs
    configs = _configs(**rollout_overrides.pop('model', {}))
    configs['rollout_config'] = RolloutConfig(**rollout_overrides)
    validate_configs(**configs)


_MTP_SPEC = {'method': 'mtp', 'num_speculative_tokens': 1}


def test_spec_off_is_accepted():
    _validate_rollout()


def test_a_draft_with_a_synced_head_is_accepted():
    """The supported shape: heads built, trained, and carried by the full weight sync."""
    _validate_rollout(
        model={'mtp_num_layers': 1},
        vllm_speculative_config=_MTP_SPEC,
    )


def test_mtp_spec_without_a_built_head_is_rejected():
    """No head means no mtp.* tensors in the export, so the draft never follows the policy."""
    from swift.dev.config import RolloutConfig, validate_configs
    configs = _configs()
    configs['rollout_config'] = RolloutConfig(vllm_speculative_config=_MTP_SPEC)
    with pytest.raises(ValueError, match='no head of a known depth'):
        validate_configs(**configs)


def test_an_eagle_drafter_needs_no_mtp_head():
    """EAGLE brings its own checkpoint; only method='mtp' drafts from the model's own heads."""
    _validate_rollout(vllm_speculative_config={'method': 'eagle', 'model': 'draft-id', 'num_speculative_tokens': 2})


def test_the_family_spelled_methods_are_recognised_as_model_native():
    """vLLM names the same idea per family ('qwen3_next_mtp', 'deepseek_mtp'), not only 'mtp'."""
    from swift.dev.config import RolloutConfig, validate_configs
    configs = _configs()
    configs['rollout_config'] = RolloutConfig(vllm_speculative_config={
        'method': 'qwen3_next_mtp',
        'num_speculative_tokens': 1
    })
    with pytest.raises(ValueError, match='no head of a known depth'):
        validate_configs(**configs)


def _warnings_from(call):
    """swift.dev sets propagate=False, so caplog never sees its records; a temporary handler on
    that exact logger does."""
    import logging

    messages = []
    handler = logging.Handler()
    handler.emit = lambda record: messages.append(record.getMessage())
    logger = logging.getLogger('swift.dev')
    logger.addHandler(handler)
    try:
        call()
    finally:
        logger.removeHandler(handler)
    return messages


def test_a_vllm_spec_config_on_the_sglang_sampler_is_rejected():
    with pytest.raises(ValueError, match='is a vLLM engine argument'):
        _validate_rollout(model={'mtp_num_layers': 1}, rollout_sampler='sglang', vllm_speculative_config=_MTP_SPEC)


def test_a_delta_weight_sync_cannot_carry_the_draft():
    with pytest.raises(ValueError, match='delta_sharded'):
        _validate_rollout(
            model={'mtp_num_layers': 1},
            weight_sync_backend='delta_sharded',
            vllm_speculative_config=_MTP_SPEC,
        )


def test_colocate_sleep_may_offload_but_not_discard():
    """Level 2 throws the drafter away and vLLM rebuilds it from the checkpoint, not the sync."""
    _validate_rollout(
        model={'mtp_num_layers': 1},
        sampler_mode='colocate',
        sleep_level=1,
        vllm_speculative_config=_MTP_SPEC,
    )
    with pytest.raises(ValueError, match='sleep_level <= 1'):
        _validate_rollout(
            model={'mtp_num_layers': 1},
            sampler_mode='colocate',
            sleep_level=2,
            vllm_speculative_config=_MTP_SPEC,
        )


def test_a_frozen_head_with_a_full_finetune_warns_about_drift():
    """A LoRA run never moves the base weights, so its frozen head stays valid; a full one drifts."""
    messages = _warnings_from(lambda: _validate_rollout(
        model={
            'mtp_num_layers': 1,
            'mtp_freeze': True,
            'mtp_loss_scaling_factor': None
        },
        vllm_speculative_config=_MTP_SPEC))
    assert any('acceptance rate decays' in message for message in messages)


def test_a_trained_head_does_not_warn_about_drift():
    """The default: the head rides the same weight sync as the policy, so nothing goes stale."""
    messages = _warnings_from(lambda: _validate_rollout(model={'mtp_num_layers': 1}, vllm_speculative_config=_MTP_SPEC))
    assert not any('acceptance rate decays' in message for message in messages)


def test_deeper_drafting_than_the_heads_is_warned():
    messages = _warnings_from(lambda: _validate_rollout(
        model={'mtp_num_layers': 1},
        vllm_speculative_config={
            'method': 'mtp',
            'num_speculative_tokens': 3
        },
    ))
    assert any('exceeds mtp_num_layers' in message for message in messages)


def test_a_vllm_without_the_spec_features_is_rejected(monkeypatch):
    """The acceptance metrics and the drafter loader are engine features, not config knobs."""
    import importlib.metadata as metadata

    monkeypatch.setattr(metadata, 'version', lambda name: '0.20.0')
    with pytest.raises(ValueError, match='vLLM >='):
        _validate_rollout(model={'mtp_num_layers': 1}, vllm_speculative_config=_MTP_SPEC)


def test_the_verified_vllm_is_accepted(monkeypatch):
    import importlib.metadata as metadata

    monkeypatch.setattr(metadata, 'version', lambda name: '0.25.1')
    _validate_rollout(model={'mtp_num_layers': 1}, vllm_speculative_config=_MTP_SPEC)


def test_sglang_spec_is_flagged_as_unverified():
    """SGLang syncs the draft through its own selector, so the requirement is a build, not a knob."""
    messages = _warnings_from(
        lambda: _validate_rollout(model={'mtp_num_layers': 1}, sglang_speculative_algorithm='EAGLE'))
    assert any('SGLang' in message for message in messages)
