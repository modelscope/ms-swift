# Copyright (c) ModelScope Contributors. All rights reserved.
# attn_impl must resolve to an AttnBackend enum (default flash): mcore compares the field by
# identity, so a string would silently compare unequal to every member.
from __future__ import annotations

import pytest
import sys
from contextlib import contextmanager
from unittest import mock

pytest.importorskip('megatron.core', reason='needs megatron-core for AttnBackend')

from megatron.core.transformer.enums import AttnBackend  # noqa: E402

from swift.dev.utils.naming import flash_version_pin, resolve_megatron_attn_backend  # noqa: E402


@pytest.mark.parametrize('value, expected', [
    ('flash', AttnBackend.flash),
    ('fused', AttnBackend.fused),
    ('unfused', AttnBackend.unfused),
    ('local', AttnBackend.local),
    ('auto', AttnBackend.auto),
])
def test_each_megatron_value_maps_to_its_enum(value, expected):
    assert resolve_megatron_attn_backend(value) is expected


def test_default_is_flash_not_mcore_auto():
    """Unset attn_impl must mean flash, NOT mcore's auto (a deliberate divergence)."""
    assert resolve_megatron_attn_backend(None) is AttnBackend.flash


def test_result_is_an_enum_member_not_a_string():
    """The whole point: mcore compares by identity, so a string would silently mean 'not flash'."""
    for value in (None, 'flash', 'fused', 'auto'):
        got = resolve_megatron_attn_backend(value)
        assert isinstance(got, AttnBackend), f'{value!r} resolved to {type(got).__name__}, not the enum'
        assert not isinstance(got, str), f'{value!r} resolved to a bare string'


def test_case_is_normalised():
    assert resolve_megatron_attn_backend('FLASH') is AttnBackend.flash
    assert resolve_megatron_attn_backend('Fused') is AttnBackend.fused


@pytest.mark.parametrize(
    'hf_value, expected',
    [
        ('flash_attn', AttnBackend.flash),  # HF's alias for FA; carries no version of its own
        ('sdpa', AttnBackend.unfused),  # TE: unfused IS the native PyTorch impl
        ('eager', AttnBackend.local),  # mcore's own non-TE pytorch attention
    ])
def test_transformers_style_values_are_translated_not_rejected(hf_value, expected):
    """attn_impl is one shared field: flash_attn->flash, sdpa->unfused, eager->local.
    flash_attention_2/_3/_4 are version pins, refused together with Megatron's flash_2/_3/_4."""
    assert resolve_megatron_attn_backend(hf_value) is expected


def test_only_kernels_without_a_counterpart_are_rejected():
    """flex_attention has no Megatron/TE implementation; rejecting beats silently substituting
    another kernel."""
    with pytest.raises(NotImplementedError) as exc:
        resolve_megatron_attn_backend('flex_attention')
    message = str(exc.value)
    assert 'no Megatron equivalent' in message, message
    # The message must list both what Megatron has and what does translate, or the user is stuck.
    assert 'flash' in message and 'sdpa' in message, message


@pytest.mark.parametrize(
    'pinned, version',
    [
        ('flash_2', 2),
        ('flash_3', 3),
        ('flash_4', 4),  # Megatron spelling
        ('flash_attention_2', 2),
        ('flash_attention_3', 3),
        ('flash_attention_4', 4),  # transformers
    ])
def test_flash_version_pin_selects_the_flash_kernel(pinned, version):
    """A version pin resolves to the flash kernel; the version is enforced separately.
    Both spellings (flash_N and flash_attention_N) must agree."""
    assert resolve_megatron_attn_backend(pinned) is AttnBackend.flash
    assert flash_version_pin(pinned) == version


@pytest.mark.parametrize('unversioned', ['flash', 'flash_attn', 'sdpa', 'eager', 'auto'])
def test_unversioned_names_pin_nothing(unversioned):
    """Only a trailing integer makes a name a pin; bare aliases stay a plain kernel choice."""
    assert flash_version_pin(unversioned) is None


def test_unsupported_pin_version_fails_fast():
    """TE has an availability flag per FA major version; a version it has none for cannot be pinned."""
    with pytest.raises(NotImplementedError, match='no availability flag'):
        resolve_megatron_attn_backend('flash_5')


def test_flash_version_pin_is_a_noop_without_a_pin():
    """No pin -> TE's own flags are left exactly as they were, so its dispatcher keeps its choice."""
    from transformer_engine.pytorch.attention.dot_product_attention.utils import FlashAttentionUtils

    from swift.dev.utils.naming import flash_version_pin

    flags = ('is_installed', 'v3_is_installed', 'v4_is_installed')
    before = {f: getattr(FlashAttentionUtils, f, None) for f in flags}
    assert flash_version_pin('flash') is None
    assert flash_version_pin(None) is None
    assert {f: getattr(FlashAttentionUtils, f, None) for f in flags} == before


def test_flash_version_pin_disables_the_other_versions():
    """The pin turns the OTHER versions off (TE's only version lever); the action lives in
    twinkle's _apply_flash_version_pin. Run against a stub: it mutates module-level state that
    would leak into later tests."""
    from twinkle.model.megatron.strategy.megatron import _apply_flash_version_pin

    class _Stub:
        is_installed = True
        v3_is_installed = True
        v4_is_installed = True

    module = mock.MagicMock()
    module.FlashAttentionUtils = _Stub
    with mock.patch.dict(sys.modules, {'transformer_engine.pytorch.attention.dot_product_attention.utils': module}):
        assert _apply_flash_version_pin('flash_3') == 3
    assert _Stub.v3_is_installed is True, 'the requested version must stay enabled'
    assert _Stub.is_installed is False and _Stub.v4_is_installed is False, \
        'the other versions must be disabled so TE cannot fall back to them'


def test_flash_version_pin_rejects_a_version_that_is_not_installed():
    """Asking for a build that is not installed must fail loudly, not fall back to another version."""
    from twinkle.model.megatron.strategy.megatron import _apply_flash_version_pin

    class _Stub:
        is_installed = True
        v3_is_installed = False
        v4_is_installed = False

    module = mock.MagicMock()
    module.FlashAttentionUtils = _Stub
    with mock.patch.dict(sys.modules, {'transformer_engine.pytorch.attention.dot_product_attention.utils': module}):
        with pytest.raises(ValueError, match='not installed'):
            _apply_flash_version_pin('flash_3')
    assert _Stub.is_installed is True, 'a failed pin must not have disabled anything'


def test_unknown_value_is_rejected():
    with pytest.raises(NotImplementedError, match='Unknown attn_impl'):
        resolve_megatron_attn_backend('nonsense')


@contextmanager
def _capture_megatron_kwargs(defer=False):
    """Capture MegatronModel's kwargs with a stubbed HF config load (build_model resolves the
    config before constructing MegatronModel). Yields the mock class for .call_args.kwargs."""
    from unittest.mock import MagicMock, patch

    with patch('twinkle.Platform.get_platform', return_value=MagicMock(defer_megatron_imports=defer)), \
            patch('swift.dev.builder.model._resolve_model_loader', return_value=None), \
            patch('swift.dev.builder.model._build_hf_config', return_value=MagicMock()), \
            patch('twinkle.model.megatron.MegatronModel') as mock_model:
        yield mock_model


def test_build_model_forwards_the_backend_to_megatron(tmp_path):
    """The resolved enum must reach MegatronModel's kwargs, where mcore reads it from."""
    from swift.dev.builder.model import build_model
    from swift.dev.config import DistributedConfig, ModelConfig

    model_dir = tmp_path / 'm'
    model_dir.mkdir()
    with _capture_megatron_kwargs() as mock_model:
        build_model(
            ModelConfig(model=str(model_dir), attn_impl='fused'),
            DistributedConfig(backend='megatron', mode='local', parallel_spec='dp1'))
    assert mock_model.call_args is not None, 'MegatronModel was never constructed'
    forwarded = mock_model.call_args.kwargs.get('attention_backend')
    assert forwarded is AttnBackend.fused, f'build_model forwarded {forwarded!r}'


def test_build_model_forwards_attn_impl_for_the_worker_side_pin(tmp_path):
    """The raw attn_impl string must reach MegatronModel: the pin flips TE module globals
    per-process, so in Ray mode it must be applied worker-side, not on the driver."""
    from swift.dev.builder.model import build_model
    from swift.dev.config import DistributedConfig, ModelConfig

    model_dir = tmp_path / 'm'
    model_dir.mkdir()
    with _capture_megatron_kwargs() as mock_model:
        build_model(
            ModelConfig(model=str(model_dir), attn_impl='flash_3'),
            DistributedConfig(backend='megatron', mode='local', parallel_spec='dp1'))
    kwargs = mock_model.call_args.kwargs
    assert kwargs.get('attention_backend') is AttnBackend.flash, 'the kernel choice'
    assert kwargs.get('attn_impl') == 'flash_3', 'the raw string the worker needs for the pin'


def test_strategy_applies_the_pin_and_keeps_attn_impl_out_of_the_mcore_config():
    """MegatronStrategy.__init__ applies the pin worker-side and binds attn_impl as a named
    param: mcore's ModelConfig has no attn_impl attribute, so it must never ride **kwargs into
    get_model_config."""
    from twinkle.model.megatron.strategy.megatron import MegatronStrategy

    seen = {}

    def _fake_get_model_config(self, hf_config, parallel_kwargs, **kwargs):
        seen['config_kwargs'] = kwargs
        return object()

    class _FakeMesh:
        tp_world_size = pp_world_size = cp_world_size = 1
        ep_size = etp_world_size = 1
        vpp_size = 1
        # Mirrors twinkle's DeviceMesh.order, which MegatronStrategy lowercases on init.
        order = 'tp-cp-ep-dp-pp'
        sequence_parallel = False

    with mock.patch('twinkle.model.megatron.strategy.megatron._apply_flash_version_pin', return_value=3) as pin, \
            mock.patch('megatron.core.mpu.initialize_model_parallel'), \
            mock.patch('megatron.core.tensor_parallel.random.model_parallel_cuda_manual_seed'), \
            mock.patch.object(MegatronStrategy, 'get_model_config', _fake_get_model_config), \
            mock.patch.object(MegatronStrategy, '_finalize_quantized_param_config'), \
            mock.patch.object(MegatronStrategy, '_check_fsdp'):
        MegatronStrategy('/model/dir', device_mesh=_FakeMesh(), attn_impl='flash_3', config=mock.MagicMock())
    pin.assert_called_once_with('flash_3')
    assert 'attn_impl' not in seen['config_kwargs'], \
        'attn_impl must be bound by __init__, never forwarded into ModelConfig'


def test_both_bridge_backends_get_the_same_backend(tmp_path):
    """mcore-bridge and megatron-bridge must read the same resolved attention kernel."""
    from swift.dev.builder.model import build_model
    from swift.dev.config import DistributedConfig, ModelConfig

    model_dir = tmp_path / 'm'
    model_dir.mkdir()
    seen = {}
    for bridge in ('mcore-bridge', 'megatron-bridge'):
        with _capture_megatron_kwargs() as mock_model:
            build_model(
                ModelConfig(model=str(model_dir)),
                DistributedConfig(backend='megatron', mode='local', parallel_spec='dp1', bridge_backend=bridge))
        seen[bridge] = mock_model.call_args.kwargs.get('attention_backend')
    assert seen['mcore-bridge'] is seen['megatron-bridge'] is AttnBackend.flash, \
        f'bridge backends disagree on the attention kernel: {seen}'


@pytest.mark.parametrize('mode', ['local', 'ray'])
def test_deferred_backend_does_not_inspect_bridge(tmp_path, mode):
    from swift.dev.builder.model import build_model
    from swift.dev.config import DistributedConfig, ModelConfig

    with _capture_megatron_kwargs(defer=True) as model, \
            mock.patch('swift.dev.builder.model._drop_unsupported_bridge_kwargs', side_effect=AssertionError):
        build_model(
            ModelConfig(model=str(tmp_path), attn_impl='fused'),
            DistributedConfig(backend='megatron', mode=mode, parallel_spec='dp1'))
    assert model.call_args.kwargs['attention_backend'] == 'fused'
