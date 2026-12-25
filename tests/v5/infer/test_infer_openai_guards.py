# Copyright (c) ModelScope Contributors. All rights reserved.
"""CPU guards for ``--sampler openai`` (local-engine knobs are refused, not dropped) and the decision
forward pass (the SGLang route uses the resolved template family)."""
import pytest

from swift.dev.builder.sampler import _resolve_sampler
from swift.dev.cli.infer import parse_infer_configs
from swift.dev.config import DistributedConfig, InferConfig, ModelConfig, TemplateConfig
from swift.dev.config.validate import validate_infer_config

# --- validate_infer_config, sampler='openai' ------------------------------------------------------------


def test_openai_sampler_needs_a_url_and_refuses_local_engine_knobs():
    """``sampler='openai'`` builds no local engine: a missing url or engine_kwargs is refused, and
    ``--infer_url`` is only accepted under the openai sampler."""
    with pytest.raises(ValueError, match='needs --infer_url'):
        validate_infer_config(InferConfig(sampler='openai'))
    served = {'infer_url': 'http://127.0.0.1:8100/v1'}
    with pytest.raises(ValueError, match='ignores --engine_kwargs'):
        validate_infer_config(InferConfig(sampler='openai', engine_kwargs={'gpu_memory_utilization': 0.5}, **served))
    validate_infer_config(InferConfig(sampler='openai', **served))
    with pytest.raises(ValueError, match='need --sampler openai'):
        validate_infer_config(InferConfig(sampler='vllm', **served))


# --- legacy remote-generation sampler names are refused with their replacement -------------------


@pytest.mark.parametrize('spec', ['client', 'no', 'twinkle'])
def test_legacy_remote_sampler_names_are_refused(spec):
    """The legacy ``client`` / ``no`` / ``twinkle`` sampler names are refused with their replacement
    instead of falling into plugin resolution."""
    with pytest.raises(ValueError, match='not migrated'):
        _resolve_sampler(spec)


# --- openai + --stream true ---------------------------------------------------------------------------


def test_openai_sampler_refuses_stream_true(tmp_path):
    """An API sampler answers a whole turn per request: the interactive default is single-shot and an
    explicit ``--stream true`` is refused rather than ignored."""
    model = tmp_path / 'model'
    model.mkdir()
    served = ['--model', str(model), '--sampler', 'openai', '--infer_url', 'http://127.0.0.1:8100/v1']
    assert parse_infer_configs(served)['generation_config'].stream is False  # the interactive default
    with pytest.raises(ValueError, match='cannot --stream true'):
        parse_infer_configs([*served, '--stream', 'true'])


# --- _forward_sampler releases the sampler it built ---------------------------------------------------


class _Sampler:

    def __init__(self):
        self.shutdown_calls = 0

    def shutdown(self):
        self.shutdown_calls += 1


def test_forward_sampler_yields_the_sampler_and_shuts_it_down(monkeypatch):
    """``_forward_sampler`` is a context manager: it releases the sampler it built on exit (also on
    exception), unless shutdown=False hands the lifetime to the caller."""
    import swift.dev.builder as builder
    from swift.dev.recipe.infer.inferencer import _forward_sampler

    sampler, calls = _Sampler(), {}

    def build_sampler(model_config, **kwargs):
        calls.update(model=model_config, **kwargs)
        return sampler

    monkeypatch.setattr(builder, 'load_model_processor', lambda model_config: (None, 'PROC'))
    monkeypatch.setattr(builder, 'build_template', lambda template_config, processor, **kwargs: 'TPL')
    monkeypatch.setattr(builder, 'build_sampler', build_sampler)
    monkeypatch.setattr(builder, 'build_parallel_mesh', lambda distributed_config, **kwargs: 'MESH')

    model_config, template_config = ModelConfig(model='m'), TemplateConfig()
    with _forward_sampler(model_config, template_config, DistributedConfig(mode='local'), ['a'], None, 'vllm',
                          {'tensor_parallel_size': 1}, True) as (built, processor, adapter):
        assert built is sampler and processor == 'PROC' and adapter == 'a'
        assert sampler.shutdown_calls == 0  # released on exit, not before the body runs
    assert sampler.shutdown_calls == 1
    assert calls['model'] is model_config and calls['backend'] == 'vllm'
    assert calls['engine_args'] == {'tensor_parallel_size': 1} and calls['adapters'] == ['a']
    assert calls['device_mesh'] == 'MESH' and calls['template'] == 'TPL'

    # an exception in the body still releases the sampler
    with pytest.raises(RuntimeError, match='boom'):
        with _forward_sampler(model_config, template_config, DistributedConfig(mode='local'), None, None, 'vllm', None,
                              True):
            raise RuntimeError('boom')
    assert sampler.shutdown_calls == 2

    # shutdown=False hands the sampler's lifetime to the caller
    with _forward_sampler(model_config, template_config, DistributedConfig(mode='local'), None, None, 'vllm', None,
                          False) as (built, _, _):
        assert built is sampler
    assert sampler.shutdown_calls == 2


# --- the decision route reads the resolved template family ------------------------------------------


@pytest.mark.parametrize(
    ('model_type', 'template', 'backend', 'sglang'),
    [
        ('kev', None, 'sglang', True),
        ('clef', None, 'sglang', True),
        ('kev', 'kev', 'sglang', True),
        ('jev', None, 'sglang', False),  # no sampler serves jev -> transformers forward
    ],
)
def test_decision_routes_to_sglang_by_loader_default_template(monkeypatch, model_type, template, backend, sglang):
    """The SGLang route is chosen on the RESOLVED template family (the loader default when
    ``--template`` is unset), not the raw ``--template`` string."""
    import swift.dev.recipe.infer.inferencer as inferencer

    routed = []

    def via_sglang(*args, **kwargs):
        routed.append('sglang')
        return ['per-row']

    def via_transformers(*args, **kwargs):
        routed.append('transformers')
        return ['per-row']

    monkeypatch.setattr(inferencer, '_forward_rows', lambda *args, **kwargs: [{'label': 0}])
    monkeypatch.setattr(inferencer, '_decision_via_transformers', via_transformers)
    monkeypatch.setattr(inferencer, '_decision_via_sampler', via_sglang)
    monkeypatch.setattr(inferencer, '_finalize_forward_results', lambda *args, **kwargs: 'FINAL')

    recipe = inferencer.Inferencer.__new__(inferencer.Inferencer)  # the route reads attributes only
    recipe.model_config = ModelConfig(model=f'x/{model_type}', model_type=model_type)
    recipe.template_config = TemplateConfig(template=template)
    recipe.backend = backend
    recipe.infer_config = InferConfig()
    for name in ('dataset_config', 'max_rows', 'split_dataset_ratio', 'distributed_config', 'adapters', 'engine_args',
                 'shutdown', 'quantize_config', 'output_path'):
        setattr(recipe, name, None)

    assert recipe._forward_pass('decision') == 'FINAL'
    assert routed == ['sglang' if sglang else 'transformers']


def test_decision_wrong_engine_refuses(monkeypatch):
    """A family another sampler CAN score, picked on the wrong engine, is refused -- not silently
    rerouted onto a transformers forward that would ignore the engine knobs the user set."""
    import pytest

    import swift.dev.recipe.infer.inferencer as inferencer

    monkeypatch.setattr(inferencer, '_forward_rows', lambda *args, **kwargs: [{'label': 0}])

    def refuse(*args, **kwargs):
        raise AssertionError('must not reach any scoring path')

    monkeypatch.setattr(inferencer, '_decision_via_transformers', refuse)
    monkeypatch.setattr(inferencer, '_decision_via_sampler', refuse)

    recipe = inferencer.Inferencer.__new__(inferencer.Inferencer)
    recipe.model_config = ModelConfig(model='x/kev', model_type='kev')
    recipe.template_config = TemplateConfig(template=None)
    recipe.backend = 'vllm'
    recipe.infer_config = InferConfig()
    for name in ('dataset_config', 'max_rows', 'split_dataset_ratio', 'distributed_config', 'adapters', 'engine_args',
                 'shutdown', 'quantize_config', 'output_path'):
        setattr(recipe, name, None)

    with pytest.raises(ValueError, match='use --sampler sglang'):
        recipe._forward_pass('decision')
