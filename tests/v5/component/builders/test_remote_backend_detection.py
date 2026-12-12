# Copyright (c) ModelScope Contributors. All rights reserved.
"""``--mode remote`` describes the engine the server actually runs, and never guesses one."""
import pytest

from swift.dev.config import DistributedConfig, ModelConfig


@pytest.fixture(autouse=True)
def _clear_probe_cache():
    import swift.dev.builder.remote as remote
    remote._served_training_backends.clear()
    yield
    remote._served_training_backends.clear()


def _serve(monkeypatch, entries):
    import requests

    import swift.dev.builder.remote as remote

    class Response:

        def raise_for_status(self):
            pass

        def json(self):
            return {'supported_models': entries}

    monkeypatch.setattr(requests, 'get', lambda *a, **kw: Response())
    return remote


@pytest.mark.parametrize('published,expected', [('transformers', 'hf'), ('megatron', 'megatron')])
def test_a_published_engine_lands_in_the_config(monkeypatch, published, expected):
    remote = _serve(monkeypatch, [{'model_name': 'Qwen/student', 'training_backend': published}])
    config = DistributedConfig(mode='remote', server_base_url='http://x/api/v1')
    remote.detect_remote_backend(ModelConfig(model='Qwen/student'), config)
    assert config.backend == expected


@pytest.mark.parametrize('entry', [{
    'model_name': 'Qwen/student'
}, {
    'model_name': 'Qwen/student',
    'training_backend': None
}, {
    'model_name': 'Qwen/student',
    'training_backend': 'mock'
}, {
    'model_name': 'Qwen/other',
    'training_backend': 'megatron'
}])
def test_an_unknown_engine_keeps_the_client_default(monkeypatch, entry):
    """An old server omits the field, a sampler-only entry has none, and an unmapped engine name is
    not a guess: all of them leave the config on its own default branch."""
    remote = _serve(monkeypatch, [entry])
    config = DistributedConfig(mode='remote', server_base_url='http://x/api/v1')
    remote.detect_remote_backend(ModelConfig(model='Qwen/student'), config)
    assert config.backend is None


def test_the_served_id_is_matched_with_its_scheme_stripped(monkeypatch):
    remote = _serve(monkeypatch, [{'model_name': 'Qwen/student', 'training_backend': 'megatron'}])
    config = DistributedConfig(mode='remote', server_base_url='http://x/api/v1')
    remote.detect_remote_backend(ModelConfig(model='ms://Qwen/student'), config)
    assert config.backend == 'megatron'


def test_an_explicit_backend_is_the_authority_and_skips_the_probe(monkeypatch):
    import requests

    import swift.dev.builder.remote as remote

    def refuse(*a, **kw):
        raise AssertionError('the probe must not run when --backend is explicit')

    monkeypatch.setattr(requests, 'get', refuse)
    config = DistributedConfig(mode='remote', server_base_url='http://x/api/v1', backend='hf')
    remote.detect_remote_backend(ModelConfig(model='Qwen/student'), config)
    assert config.backend == 'hf'


def test_a_dead_gateway_costs_one_probe_and_keeps_the_default(monkeypatch):
    import requests

    import swift.dev.builder.remote as remote

    calls = []

    def refuse(*a, **kw):
        calls.append(a)
        raise OSError('connection refused')

    monkeypatch.setattr(requests, 'get', refuse)
    config = DistributedConfig(mode='remote', server_base_url='http://x/api/v1')
    for _ in range(2):
        remote.detect_remote_backend(ModelConfig(model='Qwen/student'), config)
    assert config.backend is None
    assert len(calls) == 1
