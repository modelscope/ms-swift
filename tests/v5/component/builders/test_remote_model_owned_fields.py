# Copyright (c) ModelScope Contributors. All rights reserved.
"""``--mode remote`` refuses the ModelConfig knobs the served model owns, instead of dropping them."""
import dataclasses

import pytest

from swift.dev.builder import build_model
from swift.dev.config import DistributedConfig, ModelConfig

REFUSED = ['torch_dtype', 'max_model_len', 'new_special_tokens', 'init_strategy', 'attn_impl', 'rope_scaling']
READ_BY_CLIENT = ['model', 'model_type', 'num_labels', 'task_type', 'problem_type']


@pytest.mark.parametrize('name', REFUSED)
def test_remote_mode_refuses_locally_owned_model_knobs(monkeypatch, name):
    """The remote branch of ``build_model`` must refuse every explicit ModelConfig knob the client
    never reads (torch_dtype, max_model_len, attn_impl, rope_scaling, ...), not silently accept it.
    """
    import swift.dev.builder.remote as remote

    built = []
    monkeypatch.setattr(remote, 'build_remote_model', lambda *args, **kwargs: built.append(kwargs) or 'CLIENT')

    remote_config = DistributedConfig(mode='remote', server_base_url='http://x')
    config = ModelConfig(model='m', **{name: 'x'})
    config._explicit_fields = {name}
    with pytest.raises(ValueError, match=name):
        build_model(config, remote_config)
    assert built == []


@pytest.mark.parametrize('name', READ_BY_CLIENT)
def test_remote_mode_reads_the_fields_it_declares(monkeypatch, name):
    """Every ModelConfig field is either read by the client (declared in _REMOTE_CLIENT_MODEL_FIELDS)
    or refused -- nothing is silently dropped.
    """
    from swift.dev.builder.model import _REMOTE_CLIENT_MODEL_FIELDS

    every_field = {f.name for f in dataclasses.fields(ModelConfig)}
    assert _REMOTE_CLIENT_MODEL_FIELDS == set(READ_BY_CLIENT) <= every_field

    import swift.dev.builder.remote as remote

    monkeypatch.setattr(remote, 'build_remote_model', lambda *args, **kwargs: 'CLIENT')
    # the ``model`` row sets the served id itself -- passing model='m' alongside it would hand the
    # constructor the same keyword twice (TypeError before the builder is ever reached).
    kwargs = {'model': 'x'} if name == 'model' else {'model': 'm', name: 'x' if name != 'num_labels' else 2}
    config = ModelConfig(**kwargs)
    config._explicit_fields = {name}
    assert build_model(config, DistributedConfig(mode='remote', server_base_url='http://x')) == 'CLIENT'
