# Copyright (c) ModelScope Contributors. All rights reserved.

"""Multi-Token Prediction: joint training, and the three places it used to silently do nothing.

Why this exists. Before this feature, setting ``mtp_num_layers`` on an RL/twinkle run produced MTP
layers that were built, loaded, exported AND weight-synced -- and never received a single gradient,
with no error and no mtp_loss to show it. Three independent breaks caused that, and each has a test
here because every one of them fails *quietly*:

1. **The training gate.** mcore-bridge ran the MTP block only ``if labels is not None``, but twinkle
   (like every RL trainer) pops ``labels`` off the batch and computes log-probs from logits, so the
   model never saw them. Fixed by a separate ``mtp_labels`` channel; tested via
   ``MegatronModel._mtp_training_enabled``, which decides when to use it.

2. **The forward_only waste.** Megatron's ``forward_only`` schedule skips the backward but neither
   switches the module to eval nor disables autograd, so ``self.training`` and
   ``torch.is_grad_enabled()`` are both True on an old/reference log-prob pass. Nothing inside the
   model can tell it apart from a training pass, which is why the gate must be told.

3. **The vLLM drafter.** The target model's ``load_weights`` deliberately drops MTP keys and vLLM
   exposes no way to update the drafter, so rollout kept the draft head it started with.

The config rules are errors rather than warnings on purpose: a knob that reads as "MTP is on" while
doing nothing is worse than a failed launch.
"""
from __future__ import annotations
import tempfile
from types import SimpleNamespace

import pytest

# === The config contract (pure function of the Configs, no I/O) ===


def _configs(**model_overrides):
    from swift.dev.config import DatasetConfig, DistributedConfig, ModelConfig, TemplateConfig, TrainConfig
    return {
        'model_config': ModelConfig(model='dummy', **model_overrides),
        'template_config': TemplateConfig(template='qwen2_5'),
        'dataset_config': DatasetConfig(dataset=['dummy']),
        'train_config': TrainConfig(),
        'distributed_config': DistributedConfig(backend='megatron', nproc_per_node=1),
    }


def _validate(**model_overrides):
    from swift.dev.config import validate_configs
    validate_configs(**_configs(**model_overrides))


def test_mtp_off_by_default_is_accepted():
    _validate()


def test_loading_mtp_without_training_it_is_a_valid_combination():
    """The "carry the heads to the exported checkpoint" case, which serving then uses as a drafter."""
    _validate(mtp_num_layers=1)
    _validate(mtp_num_layers=1, mtp_freeze=True)


def test_joint_training_is_the_default_when_a_depth_is_set():
    """``mtp_num_layers`` alone trains the heads -- the same contract SFT has always had.

    No second enable flag: SFT never needed one (megatron derives the MTP targets from input_ids
    when no labels reach the model), and RL should not either.
    """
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
        _validate(**{attr: value})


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
    """LoRA freezes base params, and the MTP layers are base params -- but an adapter *may* cover them.

    Undecidable from ``target_modules`` alone (it may be 'all-linear'), so this warns here and twinkle
    re-checks against the built model.

    Calls ``_check_mtp`` rather than ``validate_configs`` to keep this test focused on the MTP rule
    and independent of unrelated cross-config validation.
    """
    from swift.dev.config import ModelConfig, TunerConfig
    from swift.dev.config.validate import _check_mtp
    messages = _warnings_from(
        lambda: _check_mtp(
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
    """An MTP-free run must reach the bridge with exactly the kwargs it had before MTP existed."""
    assert _mtp_kwargs() == {}


def test_unset_scaling_factor_is_not_forwarded_as_none():
    """mcore's own default is 0.1; forwarding None would overwrite it with None. The boolean knobs
    carry their own (False) defaults through -- only None means "leave mcore's default alone"."""
    assert _mtp_kwargs(mtp_num_layers=1) == {
        'mtp_num_layers': 1,
        'mtp_freeze': False,
        'mtp_decoder_input_detach': False,
        'mtp_shared_weights': False,
        'mtp_allow_random_init': False,
    }


def test_each_knob_reaches_the_bridge_under_its_own_name():
    assert _mtp_kwargs(
        mtp_num_layers=2,
        mtp_loss_scaling_factor=0.2,
        mtp_decoder_input_detach=True,
    ) == {
        'mtp_num_layers': 2,
        'mtp_loss_scaling_factor': 0.2,
        'mtp_decoder_input_detach': True,
        'mtp_freeze': False,
        'mtp_shared_weights': False,
        'mtp_allow_random_init': False,
    }


def test_the_bridge_config_declares_every_knob_the_builder_forwards():
    """Guard against a rename turning a forwarded kwarg into a TypeError at model-build time.

    ``get_model_config`` passes **kwargs straight into the bridge's ModelConfig, so a field that no
    longer exists is only discovered when a real Megatron model is built -- late, and on a GPU.

    The accepted names are the union of two class bodies, because ``ModelConfig`` subclasses megatron's
    ``TransformerConfig``: ``mtp_num_layers`` and ``mtp_loss_scaling_factor`` are megatron's, while
    ``mtp_freeze`` / ``mtp_decoder_input_detach`` are mcore-bridge's own.

    Read statically rather than by importing: ``import mcore_bridge`` pulls in megatron.core, which
    needs a working CUDA/TE stack, so an import-based check would skip on exactly the machines where
    the rest of this file runs.
    """
    bridge_fields = _dataclass_fields_from_source(_bridge_config_source(), 'ModelConfig')
    megatron_fields = _dataclass_fields_from_source(_megatron_transformer_config_source(), 'TransformerConfig')
    if bridge_fields is None or megatron_fields is None:
        pytest.skip('mcore-bridge / megatron-core sources not available for a static field check')

    forwarded = set(
        _mtp_kwargs(
            mtp_num_layers=2,
            mtp_loss_scaling_factor=0.2,
            mtp_decoder_input_detach=True,
        ))
    accepted = bridge_fields | megatron_fields
    # ``mtp_freeze`` IS a bridge ModelConfig field: twinkle reads the intent non-destructively (get,
    # not pop) and forwards it, so the bridge freezes the heads at build time (single freeze owner).
    # Every forwarded knob must be a real config field, or the build dies with a TypeError on a GPU.
    bridge_consumed = forwarded
    assert 'mtp_freeze' in accepted, (
        'mtp_freeze must be a bridge ModelConfig field; twinkle forwards it so the bridge owns the '
        'build-time freeze (gpt_model._freeze_mtp)')
    assert bridge_consumed <= accepted, f'not accepted by mcore-bridge ModelConfig: {bridge_consumed - accepted}'
    # The knobs mcore-bridge owns must be its own, not silently satisfied by an upstream namesake.
    assert {'mtp_decoder_input_detach', 'mtp_shared_weights', 'mtp_allow_random_init'} <= bridge_fields


def _bridge_config_source():
    # Locate the installed mcore_bridge package via find_spec rather than a fixed relative checkout
    # layout (the sibling-directory assumption broke when the test ran from a different tree).
    # find_spec does not execute the package __init__, so this stays a static check (no CUDA import).
    import importlib.util
    from pathlib import Path
    # Resolve the installed package's source tree first (an editable install points at the real
    # checkout), so the static check runs whether mcore-bridge is a sibling checkout or a CI
    # subdirectory. find_spec locates the package WITHOUT executing __init__ (which would pull in
    # megatron.core / CUDA), keeping this a pure source read. Fall back to the in-repo layout.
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
    from pathlib import Path

    import megatron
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
    """Call MegatronModel._mtp_training_enabled unbound, against a stub holding only what it reads.

    Unbound because constructing a MegatronModel needs a live Megatron process group; the gate itself
    reads nothing but ``strategy.config.mtp_num_layers`` and its own arguments.
    """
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
    """old/reference log-probs: no backward follows, so the MTP forward would be pure waste.

    This is the case no in-model check could catch, since megatron leaves training mode and autograd
    both enabled on such a pass.
    """
    assert _gate(forward_only=True) is False


@pytest.mark.parametrize('task', ['embedding', 'seq_cls', 'reranker', 'generative_reranker'])
def test_gate_closed_for_pooling_tasks(task):
    """A pooling head has no next-token target to give the MTP heads."""
    assert _gate(task=task) is False


def test_gate_closed_on_the_base_policy_pass_of_a_lora_run():
    """``disable_lora`` marks a reference pass, whose gradients are discarded by construction."""
    assert _gate(disable_lora=True) is False


def test_a_frozen_head_never_enters_the_forward_graph():
    """``mtp_freeze`` skips the MTP block outright rather than computing a zero loss.

    megatron runs its MTP block only when a mask (or the labels) arrives, so *not* feeding one is
    what keeps a frozen head out of the pass: no loss, no gradient into the trunk, and no wasted
    vocabulary projection every microbatch.
    """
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
    """megatron rolls the mask one step with the derived labels, so it must arrive unrolled.

    twinkle's ``completion_mask`` shares the labels' index (``mask[i]`` belongs to
    ``label[i] = input[i + 1]``); megatron rolls it again to align with the derived targets, so
    handing it over untouched would shift the response boundary by one token.
    """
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
    """A model exposing only what record_step touches, with a drainable MTP tracker."""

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
        return {'loss': 1.5, 'grad_norm': 0.25}


def _recorder_with(model):
    from swift.dev.recipe.utils import StepState
    recorder = StepState.__new__(StepState)
    recorder.model = model
    recorder.global_step = 0
    recorder.micro_step = 0
    recorder.epoch = 0
    recorder.best_metric = None
    recorder.history = []
    recorder.manual_gc = False
    recorder.manual_gc_steps = 0
    recorder.empty_cache_steps = None
    recorder._logging_config = None
    recorder._extra_metrics_fn = None
    recorder._extra_metrics_granularity = 'step'
    recorder._log_formatter = None
    # record() writes metrics.jsonl into _output_dir on its fallback logging cadence (the helper
    # bypasses __init__, which is what normally sets it).
    recorder._output_dir = tempfile.mkdtemp(prefix='test_mtp_')
    recorder.tracker = SimpleNamespace(should_log=lambda step: False, log=lambda record, step: record)
    # record() publishes loop position onto handler.state and reads the one-shot should_log flag; a
    # bare namespace stands in for the real CallbackHandler (this test drives only the metric drain).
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
    """Two reads per step would double-count; zero would report a tracker that grows forever."""
    model = _FakeModel({'mtp_loss': 1.0})
    recorder = _recorder_with(model)
    recorder.record()
    recorder.record()
    assert model.pop_calls == 2
    assert recorder.history[0]['mtp_loss'] == 1.0
    assert 'mtp_loss' not in recorder.history[1]


# --- The legacy Megatron CLI bridge -----------------------------------------------------------------
# args_to_configs copies same-name fields, and the two surfaces disagree about the MTP loss scale: it
# is non-Optional on the legacy side, so its default reads as an explicit choice. Nothing else needs
# deriving -- ``--mtp_num_layers`` means "build and train" on BOTH surfaces.


class _LegacyArgs:
    """Just the MTP surface of MegatronSftArguments, with legacy's own defaults."""

    def __init__(self, mtp_num_layers=None, mtp_loss_scaling_factor=0.1, mtp_decoder_input_detach=False):
        self.mtp_num_layers = mtp_num_layers
        self.mtp_loss_scaling_factor = mtp_loss_scaling_factor
        self.mtp_decoder_input_detach = mtp_decoder_input_detach


def _bridged(**kwargs):
    """A ModelConfig filled the way the legacy same-name copy fills it, then reconciled.

    (The old ``cli.megatron._fill_from_args`` is gone; the copy is performed inline here so the
    reconciliation -- the part under test -- still runs against a bridge-shaped ModelConfig.)
    """
    from swift.dev.cli._megatron_compat import _fix_mtp
    from swift.dev.config import ModelConfig
    args = _LegacyArgs(**kwargs)
    model_config = ModelConfig(model='dummy')
    for field in ('mtp_num_layers', 'mtp_loss_scaling_factor', 'mtp_decoder_input_detach'):
        setattr(model_config, field, getattr(args, field))
    _fix_mtp(model_config)
    return model_config


def _validate_bridged(model_config):
    """Run the full cross-config validation over an already-built ModelConfig.

    Separate from ``_validate``, which builds its own from keyword overrides -- here the object the
    bridge produced is precisely what is under test.
    """
    from swift.dev.config import validate_configs
    configs = _configs()
    configs['model_config'] = model_config
    validate_configs(**configs)


def test_a_legacy_run_without_mtp_stays_without_mtp():
    """Regression: legacy's ``mtp_loss_scaling_factor: float = 0.1`` is copied on EVERY run.

    Left alone it reaches dev as an explicit scaling factor, and validate_configs then rejects a
    perfectly ordinary non-MTP run for configuring a factor with no MTP layer to scale -- i.e. adding
    the MTP knobs would have broken the whole legacy Megatron CLI, not just its MTP users.
    """
    model_config = _bridged()
    assert model_config.mtp_num_layers is None
    assert model_config.mtp_loss_scaling_factor is None
    _validate_bridged(model_config)  # must not raise


def test_legacy_mtp_num_layers_alone_still_trains_the_mtp_heads():
    """--mtp_num_layers means "train them" on the legacy surface and must keep meaning that.

    legacy's trainer hands ``labels`` to the model, so the MTP loss is computed and logged off that one
    flag. dev's twinkle now has the same contract: the depth is the switch, nothing to derive -- but a
    derivation that silently dropped the flag would be a regression, hence this test.
    """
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
    with pytest.raises(ValueError, match='mtp_num_layers is unset'):
        validate_configs(**configs)


def test_an_eagle_drafter_needs_no_mtp_head():
    """EAGLE brings its own checkpoint; only method='mtp' drafts from the model's own heads."""
    _validate_rollout(vllm_speculative_config={'method': 'eagle', 'model': 'draft-id', 'num_speculative_tokens': 2})


def test_the_family_spelled_methods_are_recognised_as_model_native():
    """vLLM names the same idea per family ('qwen3_next_mtp', 'deepseek_mtp'), not only 'mtp'."""
    from swift.dev.config import RolloutConfig, validate_configs
    configs = _configs()
    configs['rollout_config'] = RolloutConfig(
        vllm_speculative_config={'method': 'qwen3_next_mtp', 'num_speculative_tokens': 1})
    with pytest.raises(ValueError, match='mtp_num_layers is unset'):
        validate_configs(**configs)


def _warnings_from(call):
    """The ``swift.dev`` warnings ``call`` emits.

    ``swift.dev`` sets ``propagate = False`` (it has its own stderr handler), so pytest's caplog
    never sees these records; a temporary handler on that exact logger does.
    """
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
    messages = _warnings_from(
        lambda: _validate_rollout(
            model={'mtp_num_layers': 1, 'mtp_freeze': True}, vllm_speculative_config=_MTP_SPEC))
    assert any('acceptance rate decays' in message for message in messages)


def test_a_trained_head_does_not_warn_about_drift():
    """The default: the head rides the same weight sync as the policy, so nothing goes stale."""
    messages = _warnings_from(
        lambda: _validate_rollout(model={'mtp_num_layers': 1}, vllm_speculative_config=_MTP_SPEC))
    assert not any('acceptance rate decays' in message for message in messages)


def test_deeper_drafting_than_the_heads_is_warned():
    messages = _warnings_from(
        lambda: _validate_rollout(
            model={'mtp_num_layers': 1},
            vllm_speculative_config={'method': 'mtp', 'num_speculative_tokens': 3},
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
