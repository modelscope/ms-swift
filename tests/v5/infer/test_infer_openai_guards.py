# Copyright (c) ModelScope Contributors. All rights reserved.
"""P10-P12 (the ``--sampler openai`` surface) and S11-1 / S11-2 (the decision forward pass). CPU only.

``swift infer`` guards: a served model answers over its chat-completions API, so every knob that needs a
local engine is refused instead of dropped, and the legacy remote-generation samplers name their replacement.
The decision forward: the ``_forward_sampler`` helper is a context manager that releases the sampler it
built, and the SGLang route is chosen on the RESOLVED template family (the loader default when ``--template``
is unset).
"""
import pytest

from swift.dev.builder.sampler import _resolve_sampler
from swift.dev.cli.infer import parse_infer_configs
from swift.dev.config import InferConfig, ModelConfig, TemplateConfig
from swift.dev.config.validate import validate_infer_config


# --- P10: validate_infer_config, sampler='openai' ------------------------------------------------------------

def test_openai_sampler_needs_a_url_and_refuses_local_engine_knobs():
    """P10: ``sampler='openai'`` builds no local engine.

    Kills: the missing-url / save_rollout_tokens / engine_kwargs refusals dropped (the knobs would be silently
    ignored), or ``--infer_url`` accepted under a local sampler.
    Reverse: delete the ``sampler == 'openai'`` branch -> the first three rows stop raising.
    """
    with pytest.raises(ValueError, match='needs --infer_url'):
        validate_infer_config(InferConfig(sampler='openai'))
    served = {'infer_url': 'http://127.0.0.1:8100/v1'}
    with pytest.raises(ValueError, match='cannot --save_rollout_tokens'):
        validate_infer_config(InferConfig(sampler='openai', save_rollout_tokens=True, **served))
    with pytest.raises(ValueError, match='ignores --engine_kwargs'):
        validate_infer_config(InferConfig(sampler='openai', engine_kwargs={'gpu_memory_utilization': 0.5}, **served))
    validate_infer_config(InferConfig(sampler='openai', **served))
    with pytest.raises(ValueError, match='need --sampler openai'):
        validate_infer_config(InferConfig(sampler='vllm', **served))


# --- P11: the legacy remote-generation sampler names are refused with their replacement -------------------

@pytest.mark.parametrize('spec', ['client', 'no', 'twinkle'])
def test_legacy_remote_sampler_names_are_refused(spec):
    """P11: legacy's ``client`` / ``no`` samplers have no v5 counterpart; without the guard they fell into plugin
    resolution and died with an unrelated "plugin not found".

    Kills: the guard removed. Reverse: delete the ``spec in ("client", "no", "twinkle")`` branch -> a different
    error (plugin resolution) is raised and ``match`` fails.
    """
    with pytest.raises(ValueError, match='not migrated'):
        _resolve_sampler(spec)


# --- P12: openai + --stream true ---------------------------------------------------------------------------

def test_openai_sampler_refuses_stream_true(tmp_path):
    """P12: an API sampler answers a whole turn per request, so the interactive default is single-shot there and an
    explicit ``--stream true`` is refused rather than ignored.

    Kills: ``--stream true`` silently turned off. Reverse: drop the refusal -> ``parse_infer_configs`` returns.
    """
    model = tmp_path / 'model'
    model.mkdir()
    served = ['--model', str(model), '--sampler', 'openai', '--infer_url', 'http://127.0.0.1:8100/v1']
    assert parse_infer_configs(served)['generation_config'].stream is False  # the interactive default
    with pytest.raises(ValueError, match='cannot --stream true'):
        parse_infer_configs([*served, '--stream', 'true'])


# --- S11-1: _forward_sampler releases the sampler it built ---------------------------------------------------

class _Sampler:
    def __init__(self):
        self.shutdown_calls = 0

    def shutdown(self):
        self.shutdown_calls += 1


def test_forward_sampler_yields_the_sampler_and_shuts_it_down(monkeypatch):
    """S11-1: ``_forward_sampler`` has a ``yield`` but lost ``@contextlib.contextmanager``, so both ``with`` call
    sites (pooling, generative reranker) raised TypeError at runtime, and the sampler built before the ``try``
    was never released.

    Kills: the decorator dropped (``with`` over a plain generator); ``shutdown`` skipped on the normal path.
    Reverse: remove ``@contextlib.contextmanager`` -> ``with`` raises TypeError.
    """
    import swift.dev.builder as builder
    from swift.dev.recipe.infer.inferencer import _forward_sampler

    sampler, calls = _Sampler(), {}

    def build_sampler(model_config, **kwargs):
        calls.update(model=model_config, **kwargs)
        return sampler

    monkeypatch.setattr(builder, 'load_model_processor', lambda model_config: (None, 'PROC'))
    monkeypatch.setattr(builder, 'build_template', lambda template_config, processor: 'TPL')
    monkeypatch.setattr(builder, 'build_sampler', build_sampler)
    monkeypatch.setattr(builder, 'build_parallel_mesh', lambda distributed_config, **kwargs: 'MESH')

    model_config, template_config = ModelConfig(model='m'), TemplateConfig()
    with _forward_sampler(model_config, template_config, None, ['a'], None, 'vllm', {'tensor_parallel_size': 1},
                          True) as (built, processor, adapter):
        assert built is sampler and processor == 'PROC' and adapter == 'a'
        assert sampler.shutdown_calls == 0  # released on exit, not before the body runs
    assert sampler.shutdown_calls == 1
    assert calls['model'] is model_config and calls['backend'] == 'vllm'
    assert calls['engine_args'] == {'tensor_parallel_size': 1} and calls['adapters'] == ['a']
    assert calls['device_mesh'] == 'MESH' and calls['template'] == 'TPL'

    # an exception in the body still releases the sampler
    with pytest.raises(RuntimeError, match='boom'):
        with _forward_sampler(model_config, template_config, None, None, None, 'vllm', None, True):
            raise RuntimeError('boom')
    assert sampler.shutdown_calls == 2

    # shutdown=False hands the sampler's lifetime to the caller
    with _forward_sampler(model_config, template_config, None, None, None, 'vllm', None, False) as (built, _, _):
        assert built is sampler
    assert sampler.shutdown_calls == 2


# --- S11-2: the decision route reads the resolved template family ------------------------------------------

@pytest.mark.parametrize(
    ('model_type', 'template', 'backend', 'sglang'),
    [
        ('kev', None, 'sglang', True),
        ('clef', None, 'sglang', True),
        ('kev', 'kev', 'sglang', True),
        ('jev', None, 'sglang', False),  # no native SGLang pooler -> transformers forward
        ('kev', None, 'vllm', False),  # the right family, the wrong engine
    ],
)
def test_decision_routes_to_sglang_by_loader_default_template(monkeypatch, model_type, template, backend, sglang):
    """S11-2: the SGLang route was keyed on the raw ``--template`` string, so an unset ``--template`` (the loader's
    family default, kev / clef) never reached the SGLang pooler it was built for.

    Kills: routing on ``template_config.template`` (rows 1-2 take the transformers forward). Reverse: replace
    ``decision_family`` with ``self.template_config.template`` -> rows 1-2 flip to the transformers forward.
    """
    import swift.dev.recipe.infer.inferencer as inferencer
    import swift.dev.recipe.infer.sglang_decision as sglang_decision

    routed = []

    def via_sglang(*args, **kwargs):
        routed.append('sglang')
        return ['per-row']

    def via_transformers(*args, **kwargs):
        routed.append('transformers')
        return ['per-row']

    monkeypatch.setattr(inferencer, '_forward_rows', lambda *args, **kwargs: [{'label': 0}])
    monkeypatch.setattr(inferencer, '_decision_via_transformers', via_transformers)
    monkeypatch.setattr(inferencer, '_finalize_forward_results', lambda *args, **kwargs: 'FINAL')
    monkeypatch.setattr(sglang_decision, 'decision_via_sglang', via_sglang)

    recipe = inferencer.Inferencer.__new__(inferencer.Inferencer)  # the route reads attributes only
    recipe.model_config = ModelConfig(model=f'x/{model_type}', model_type=model_type)
    recipe.template_config = TemplateConfig(template=template)
    recipe.backend = backend
    recipe.infer_config = InferConfig()
    for name in ('dataset_config', 'max_rows', 'split_dataset_ratio', 'distributed_config', 'adapters',
                 'engine_args', 'shutdown', 'quantize_config', 'output_path'):
        setattr(recipe, name, None)

    assert recipe._forward_pass('decision') == 'FINAL'
    assert routed == ['sglang' if sglang else 'transformers']
