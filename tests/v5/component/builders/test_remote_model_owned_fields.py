# Copyright (c) ModelScope Contributors. All rights reserved.
"""S14-2: ``--mode remote`` refuses the ModelConfig knobs the served model owns, instead of dropping them."""
import dataclasses

import pytest

from swift.dev.builder import build_model
from swift.dev.config import DistributedConfig, ModelConfig

REFUSED = ['torch_dtype', 'max_model_len', 'new_special_tokens', 'init_strategy', 'attn_impl', 'rope_scaling']
READ_BY_CLIENT = ['model', 'model_type', 'num_labels', 'task_type', 'problem_type']


@pytest.mark.parametrize('name', REFUSED)
def test_remote_mode_refuses_locally_owned_model_knobs(monkeypatch, name):
    """S14-2: the remote branch of ``build_model`` only refused quantize / megatron / moe; an explicit
    ``--torch_dtype``, ``--max_model_len``, ``--attn_impl``, ``--rope_scaling`` ... was accepted and never
    reached the served engine.

    Kills: a ModelConfig field the client never reads but the refusal lets through (the row stops
    raising). Reverse: widen ``_REMOTE_CLIENT_MODEL_FIELDS`` by one refused name -> that row goes red.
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
    """The consumed set is a declaration, not a hand-picked refusal list: an explicit field the client
    itself reads (the served id, the family key of the readout head, the task type and problem type
    that select the head and the loss, num_labels) reaches the client builder, and every ModelConfig
    field is either read or refused -- nothing is silently dropped.

    Kills: a field added to ModelConfig outside both sets (the completeness assertion fails); a consumed
    name missing from the declaration (the second test refuses it). Reverse: add ``'attn_impl'`` to
    ``_REMOTE_CLIENT_MODEL_FIELDS`` -> the refused ``attn_impl`` row goes red; drop ``'task_type'``
    -> the ``task_type`` row goes red and a remote seq_cls / reranker / decision run cannot name its
    task (the head and the loss are both selected by it).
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
