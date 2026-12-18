# Copyright (c) ModelScope Contributors. All rights reserved.
"""A full-parameter DPO/KTO reference on one card: --sampler_mode colocate puts its group on the
trainer's cards, and --offload_ref_model swaps it with the CPU around its logps forwards."""
import pytest


def test_colocated_reference_group_overlays_the_trainer_cards(monkeypatch):
    """A shared auxiliary group takes the trainer's own ranks; the default stays a disjoint card."""
    import twinkle

    from swift.dev.config import DistributedConfig
    from swift.dev.recipe.utils import initialize_supervised_twinkle

    captured = {}
    monkeypatch.setattr(twinkle, 'initialize', lambda **kwargs: captured.update(kwargs))

    def groups_of(*auxiliary):
        initialize_supervised_twinkle(
            DistributedConfig(mode='ray', parallel_spec='dp2'),
            seed=1,
            full_determinism=False,
            tf32=None,
            auxiliary_groups=auxiliary)
        return [(group.name, group.ranks, group.shared) for group in captured['groups']]

    assert groups_of(('ref', 1)) == [('model', [0, 1], False), ('ref', [2], False)]
    assert groups_of(('ref', 2, True)) == [('model', [0, 1], False), ('ref', [0, 1], True)]


def test_colocated_reference_is_laid_out_like_the_trainer(monkeypatch):
    """The shared group holds one worker per trainer rank: the reference must be built with the
    trainer's mesh, not the single-rank mesh of its own-card placement."""
    from swift.dev.config import DistributedConfig, ModelConfig, RLConfig
    from swift.dev.recipe.rlhf.assembly import _build_reference

    built = {}

    def fake_build_ref_model(**kwargs):
        built.update(kwargs)
        return 'frozen'

    import swift.dev.builder as builders
    monkeypatch.setattr(builders, 'build_ref_model', fake_build_ref_model)
    configs = dict(
        template=None,
        model_config=ModelConfig(model='m'),
        rl_config=RLConfig(rl_type='dpo', ref_model='m'),
        tuner_config=None,
        distributed_config=DistributedConfig(mode='ray', parallel_spec='dp2'),
        model=object(),
        remote_group='ref',
    )
    assert _build_reference(**configs) == 'frozen'
    assert built['device_mesh'] is None and built['parallel_spec'] is None
    assert _build_reference(**configs, colocate=True) == 'frozen'
    assert (built['device_mesh'].world_size, built['device_mesh'].data_world_size) == (2, 2)
    assert built['parallel_spec'] == 'dp2'


def test_offline_reference_forwards_resolved_role_fsdp(monkeypatch):
    from swift.dev.config import DistributedConfig, ModelConfig, RLConfig
    from swift.dev.recipe.rlhf.assembly import _build_reference

    built = {}

    def fake_build_ref_model(**kwargs):
        built.update(kwargs)
        return 'frozen'

    import swift.dev.builder as builders
    monkeypatch.setattr(builders, 'build_ref_model', fake_build_ref_model)
    policy = DistributedConfig(mode='ray', parallel_spec='dp2', fsdp='fsdp2', fsdp_config={'repeat': 1})
    rl_config = RLConfig(rl_type='dpo', ref_model='m')
    common = dict(
        template=None,
        model_config=ModelConfig(model='m'),
        tuner_config=None,
        distributed_config=policy,
        model=object(),
        remote_group='ref')
    assert _build_reference(rl_config=rl_config, **common) == 'frozen'
    assert built['fsdp'] == 'fsdp2' and built['fsdp_config'] == {'repeat': 1}

    rl_config.ref_fsdp = 'none'
    assert _build_reference(rl_config=rl_config, **common) == 'frozen'
    assert built['fsdp'] is None and built['fsdp_config'] is None


class _Reference:

    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    def reload_to_gpu(self):
        self.calls.append('reload')

    def offload_to_cpu(self):
        self.calls.append('offload')

    def forward_only(self, **kwargs):
        self.calls.append('forward')
        if self.fail:
            raise RuntimeError('forward failed')
        return {'logps': [1.0]}


def _encoder(reference, **kwargs):
    from swift.dev.recipe.rlhf.encoder import PreferenceBatchEncoder

    return PreferenceBatchEncoder(model=object(), template=None, rl_type='dpo', reference=reference, **kwargs)


def test_reference_is_swapped_around_its_forward():
    """Off on: the reference is brought back before its forward and moved away after it, on the
    training and the evaluation path alike (both go through _ref_logps)."""
    reference = _Reference()
    assert _encoder(reference, offload_ref_model=True)._ref_logps([{'input_ids': [1]}], micro_batch_size=1) == [1.0]
    assert reference.calls == ['reload', 'forward', 'offload']
    # a failing forward still hands the card back
    failing = _Reference(fail=True)
    with pytest.raises(RuntimeError, match='forward failed'):
        _encoder(failing, offload_ref_model=True)._ref_logps([{'input_ids': [1]}], micro_batch_size=1)
    assert failing.calls == ['reload', 'forward', 'offload']
    # off: nothing is moved
    resident = _Reference()
    _encoder(resident)._ref_logps([{'input_ids': [1]}], micro_batch_size=1)
    assert resident.calls == ['forward']


def test_offload_ref_model_needs_a_separately_built_reference():
    """LoRA without --ref_adapters reads the reference off the policy itself, and the reference-free
    algorithms build none: there are no weights to move, so the flag is refused."""
    from types import SimpleNamespace

    from swift.dev.config import RLConfig
    from swift.dev.config.validate import _check_remote_rl, _check_rl_ref_model

    lora = SimpleNamespace(tuner='lora')
    full = SimpleNamespace(tuner='full')
    _check_rl_ref_model(full, RLConfig(rl_type='dpo', offload_ref_model=True))
    _check_rl_ref_model(lora, RLConfig(rl_type='dpo', ref_model='m', ref_adapters=['a'], offload_ref_model=True))
    for tuner, rl_config in (
        (lora, RLConfig(rl_type='dpo', offload_ref_model=True)),
        (full, RLConfig(rl_type='cpo', offload_ref_model=True)),
        (full, RLConfig(rl_type='dpo', reference_free=True, offload_ref_model=True)),
        (full, RLConfig(rl_type='grpo', offload_ref_model=True)),
    ):
        with pytest.raises(ValueError, match='builds none'):
            _check_rl_ref_model(tuner, rl_config)
    # a served reference is placed by the server, not moved by a local actor
    with pytest.raises(ValueError, match='mode remote does not support --offload_ref_model'):
        _check_remote_rl(RLConfig(rl_type='dpo', offload_ref_model=True), None)


def test_offload_ref_model_without_colocate_warns(caplog):
    """The reference then has a card of its own: moving it buys nothing, which is said, not refused."""
    import logging

    from swift.dev.config import RLConfig, RolloutConfig
    from swift.dev.config.validate import validate_rollout_config

    with caplog.at_level(logging.WARNING, logger='swift.dev'):
        validate_rollout_config(RolloutConfig(), RLConfig(rl_type='dpo', offload_ref_model=True))
    assert any('write --sampler_mode colocate' in record.message for record in caplog.records)
    caplog.clear()
    validate_rollout_config(RolloutConfig(sampler_mode='colocate'), RLConfig(rl_type='dpo', offload_ref_model=True))
    assert not [record for record in caplog.records if 'offload_ref_model' in record.message]


def test_cli_flags_land_on_the_configs(monkeypatch):
    from swift.dev.cli.rl import parse_rl_configs

    for name in ('NPROC_PER_NODE', 'WORLD_SIZE'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr('swift.dev.utils.hub.safe_snapshot_download', lambda model, **kwargs: model)
    configs = parse_rl_configs([
        '--model', 'm', '--load_args', 'false', '--dataset', 'd', '--rlhf_type', 'dpo', '--max_length', '512',
        '--sampler_mode', 'colocate', '--offload_ref_model', 'true'
    ])
    assert configs['rollout_config'].sampler_mode == 'colocate'
    assert configs['rl_config'].offload_ref_model is True
