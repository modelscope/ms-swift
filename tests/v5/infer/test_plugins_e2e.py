# Copyright (c) ModelScope Contributors. All rights reserved.
import json
import os
import pytest
from pathlib import Path
from twinkle.data_format.sampling import SampledSequence, SampleResponse
from twinkle.template.tools import HermesQwenParser
from types import SimpleNamespace

from swift.dev.config import (DatasetConfig, DistributedConfig, GenerationConfig, InferConfig, ModelConfig,
                              PluginConfig, RewardConfig, RolloutConfig, TemplateConfig)
from swift.dev.recipe.infer.run_infer import run_infer
from swift.dev.utils.plugin import PluginRegistry
from tests.v5.infer.conftest import write_cache_file

MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'
_REPO = Path(__file__).resolve().parents[3]
CUSTOM_PLUGINS = _REPO / 'examples' / 'v5' / 'infer' / 'plugin' / 'custom_plugins.py'
CUSTOM_SAMPLER = _REPO / 'examples' / 'v5' / 'infer' / 'plugin' / 'custom_sampler.py'

# The three prompts ``demo_synthetic``'s DatasetLoader synthesises (custom_plugins.py). The loader's rows
# come back shuffled, so tests compare them as a set and key caches by prompt, never by position.
_SYNTHETIC = ('What is 2+2?', 'Name a primary colour.', 'Say hello in one word.')

_PARSER = HermesQwenParser()
_OM, _CM = _PARSER.open_marker, _PARSER.close_marker
# The tool-call markup is assembled from the parser's own markers and chr(60)/chr(62) -- never typed as
# literal angle-bracket tags, which in a source string are indistinguishable from harness control markup.
_LT, _GT = chr(60), chr(62)


def _hermes_call(name, arg_key, arg_val):
    """A tool call in the markup the dev 'hermes' agent_template reads: a JSON object named-call
    between the open/close markers (the XML parameter form is the twinkle parser's dialect)."""
    payload = json.dumps({'name': name, 'arguments': {arg_key: arg_val}})
    return _OM + '\n' + payload + '\n' + _CM


@pytest.fixture(scope='module')
def example_plugins():
    """Import ``custom_plugins.py`` once through the real loader; registration is process-global and
    idempotent. The subprocess test needs a clean interpreter and must not use this fixture."""
    PluginRegistry.load_configured(PluginConfig(external_plugins=[str(CUSTOM_PLUGINS)]))
    return CUSTOM_PLUGINS


@pytest.fixture(scope='module')
def tokenizer_processor():
    """The cached Qwen2.5-0.5B processor with ``load_model=False`` (tokenizer only: no weights, no GPU).
    A fresh box without it cached skips rather than fails, and every tokenizer-dependent test inherits that."""
    from swift.model import get_model_processor
    try:
        _, proc = get_model_processor(MODEL, load_model=False)
    except Exception as exc:  # noqa: BLE001 -- an unfetchable tokenizer is not a plugin defect
        pytest.skip(f'{MODEL}: tokenizer not fetchable ({type(exc).__name__})')
    return proc


# reward (sync + async) + dataset loader + plugin loading, through run_infer


def _expected_score(text: str) -> float:
    """Sum of the two example rules: sync ``length_bonus`` caps len/100 at 1.0, async
    ``async_length_bonus`` caps len/200 at 1.0; the ORM channel adds them with unit weights."""
    return min(len(text) / 100.0, 1.0) + min(len(text) / 200.0, 1.0)


def test_reward_and_dataset_plugins_drive_the_scoring_pipeline(example_plugins, tmp_path):
    """One ``run_infer`` pass wires three plugin kinds: rows come from the ``demo_synthetic`` dataset
    loader and each candidate's score is the sum of the sync and async reward rules."""
    cache = write_cache_file(
        str(tmp_path / 'cache.jsonl'), [([{
            'role': 'user',
            'content': 'What is 2+2?'
        }], ['4', 'four', 'twenty-two']),
                                        ([{
                                            'role': 'user',
                                            'content': 'Name a primary colour.'
                                        }], ['red', 'crimson', 'vermilion']),
                                        ([{
                                            'role': 'user',
                                            'content': 'Say hello in one word.'
                                        }], ['hi', 'hello', 'greetings'])])
    infer_config = InferConfig(cache_files=[cache], num_return_sequences=3, batch_size=3, output_format='all')

    results = run_infer(
        ModelConfig(task_type='causal_lm'),
        TemplateConfig(),
        DatasetConfig(dataset=['demo_synthetic']),  # the registered dataset-loader plugin, loaded for real
        infer_config,
        GenerationConfig(),
        reward_config=RewardConfig(orm=['length_bonus', 'async_length_bonus']),  # one sync + one async rule
        plugin_config=PluginConfig(external_plugins=[str(CUSTOM_PLUGINS)]),
        backend='no',
        distributed_config=DistributedConfig(mode='local'),
        split_dataset_ratio=0.0)  # run over the whole 3-row dataset, not its (empty) eval split

    # the dataset plugin supplied exactly its three synthetic prompts
    assert len(results) == 3
    assert {row['messages'][0]['content'] for row in results} == set(_SYNTHETIC)
    for row in results:
        assert len(row['responses']) == 3
        # both rules scored every candidate, and their sum is what landed in the row
        assert row['scores'] == pytest.approx([_expected_score(text) for text in row['responses']], rel=1e-5)
        # the scores vary with length, so a real function ran rather than a constant stub
        assert len(set(round(s, 6) for s in row['scores'])) > 1


def test_reward_name_is_unresolvable_without_the_plugin_file():
    """In a fresh interpreter (the registry is process-global), ``length_bonus`` stays missing after
    loading a different plugin file and resolves only once ``custom_plugins.py`` is loaded."""
    import subprocess
    import sys

    custom_tools = _REPO / 'examples' / 'v5' / 'infer' / 'plugin' / 'custom_tools.py'
    script = (
        'from swift.dev.utils.plugin import PluginRegistry;'
        'from swift.dev.config import PluginConfig;'
        f'PluginRegistry.load_configured(PluginConfig(external_plugins=[{str(custom_tools)!r}]));'
        "print('PRE:' + ('RESOLVED' if PluginRegistry.kind('reward').entries.get('length_bonus') else 'MISSING'));"
        f'PluginRegistry.load_configured(PluginConfig(external_plugins=[{str(CUSTOM_PLUGINS)!r}]));'
        "print('POST:' + ('RESOLVED' if PluginRegistry.get('reward', 'length_bonus') else 'MISSING'))")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(_REPO / 'twinkle' / 'src'), str(_REPO)]))
    proc = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, env=env, cwd=str(_REPO))
    assert proc.returncode == 0, proc.stderr
    assert 'PRE:MISSING' in proc.stdout, proc.stdout
    assert 'POST:RESOLVED' in proc.stdout, proc.stdout


# model loader + template plugins, through the real builders


def test_model_loader_plugin_registers_its_family(example_plugins):
    """``@register_model`` puts ``demo_qwen2`` into ``MODEL_MAPPING`` with its declared family, so
    ``--model_type demo_qwen2`` selects this loader."""
    from swift.dev.model.loader import MODEL_MAPPING

    loader = MODEL_MAPPING.get('demo_qwen2')
    assert loader is not None and loader.__name__ == 'DemoQwen2Loader'
    assert loader.template == 'qwen2_5'
    assert loader.models == [MODEL]
    assert loader.architectures == ['Qwen2ForCausalLM']


def test_template_plugin_builds_and_is_tool_capable(example_plugins, tokenizer_processor):
    """``--template demo_chatml`` builds a real template encoding the chatml markup; its
    ``agent_template='hermes'`` declaration makes it tool-capable."""
    from swift.dev.builder.template import build_template

    template = build_template(TemplateConfig(template='demo_chatml', max_length=2048), tokenizer_processor)
    encoded = template.encode({'messages': [{'role': 'user', 'content': 'hi'}]})
    ids = encoded['input_ids'] if isinstance(encoded, dict) else encoded
    decoded = template.tokenizer.decode(ids)
    # the exact chatml markup the TemplateMeta declares; tokens are built from chr(60)/chr(62) --
    # literal FIM-style control tokens in source edits get mangled.
    im_start = chr(60) + '|im_start|' + chr(62)
    im_end = chr(60) + '|im_end|' + chr(62)
    assert decoded == f'{im_start}user\nhi{im_end}\n{im_start}assistant\n'

    # agent_template resolves (does not raise): the template is tool-capable.
    assert template.agent_template is not None


# sampler plugin, resolved from an external source


def test_sampler_plugin_resolves_from_its_source_file():
    """A custom sampler is selected by pointing ``--sampler`` at its file; ``_resolve_sampler`` loads
    the source and picks the twinkle ``Sampler`` subclass, with no built-in engine attached."""
    from twinkle.sampler import TransformersSampler

    from swift.dev.builder.sampler import _resolve_sampler

    cls, engine = _resolve_sampler(str(CUSTOM_SAMPLER))
    assert cls.__name__ == 'LoggingTransformersSampler'
    assert issubclass(cls, TransformersSampler)
    assert engine is None  # an external source is not one of the named built-in engines


# tool plugin, through the real multi-turn rollout


class _ScriptedToolSampler:
    """Canned ``word_count`` call on turn 0, canned answer afterwards, each continuation built through
    the real ``append_completion``. The reply is chosen by counting assistant turns (the engine samples
    a group concurrently); ``sample`` is ``_enable_continous_work`` (one trajectory per call)."""

    def __init__(self, template, call_text, answer_text):
        self.template = template
        self.call_text = call_text
        self.answer_text = answer_text

    def sample(self, states, sampling_params=None, **kwargs):
        if isinstance(states, dict):
            states = [states]
        responses = []
        for state in states:
            messages = state.get('messages') or []
            turns = sum(1 for m in messages if m.get('role') == 'assistant')
            text = self.call_text if turns == 0 else self.answer_text
            tokens = self.template.tokenizer.encode(text, add_special_tokens=False)
            logprobs = [[(tok, -0.1)] for tok in tokens]
            completion = self.template.append_completion(state, list(tokens))
            seq = SampledSequence(
                stop_reason='stop', tokens=tokens, logprobs=logprobs, decoded=text, new_input_feature=completion)
            responses.append(SampleResponse(sequences=[seq]))
        return responses

    sample._enable_continous_work = True

    def shutdown(self):
        pass

    def close(self):
        pass


def test_tool_plugin_runs_the_real_multiturn_loop(example_plugins, tokenizer_processor, tmp_path):
    """The example's ``demo_chatml`` template + ``word_count`` tool drive a real multi-turn rollout
    through ``run_infer``; only the sampler is scripted, so the real tool observation proves the
    plugin executed."""
    import swift.dev.builder as builders

    prompt = {'messages': [{'role': 'user', 'content': 'How many words are in "hello there world"?'}]}
    call = _hermes_call('word_count', 'text', 'hello there world')

    def _fake_build_sampler(model_config, *, template=None, **kwargs):
        return _ScriptedToolSampler(template, call, 'There are 3 words.')

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(builders, 'load_prompt_only_rows', lambda *a, **k: [prompt])
        patch.setattr(builders, 'build_sampler', _fake_build_sampler)
        results = run_infer(
            ModelConfig(model=MODEL, task_type='causal_lm'),
            TemplateConfig(template='demo_chatml', max_length=2048),
            DatasetConfig(),
            InferConfig(num_return_sequences=1, batch_size=1, output_format='all'),
            GenerationConfig(max_new_tokens=64, temperature=1.0),
            rollout_config=RolloutConfig(
                max_turns=4, tools=['word_count'], sandbox_num_envs=1,
                sandbox_workspace_root=str(tmp_path / 'sandbox')),
            plugin_config=PluginConfig(external_plugins=[str(CUSTOM_PLUGINS)]),
            backend='transformers',
            distributed_config=DistributedConfig(mode='local'),
            split_dataset_ratio=0.0)

    assert len(results) == 1
    trajectory = results[0]['messages']
    assert [m['role'] for m in trajectory] == ['user', 'assistant', 'tool', 'assistant']
    call_turn = trajectory[1]
    assert call_turn['tool_calls'] == [{
        'type': 'function',
        'function': {
            'name': 'word_count',
            'arguments': {
                'text': 'hello there world'
            }
        }
    }]
    # the real word_count plugin ran: "hello there world" -> '3', tagged with the tool that produced it
    assert trajectory[2] == {'role': 'tool', 'content': '3', 'name': 'word_count'}
    assert trajectory[-1] == {'role': 'assistant', 'content': 'There are 3 words.'}


# per-channel parallel_spec, at the seam run_infer resolves it


def test_per_channel_parallel_spec_attaches_to_the_model_slot_only(example_plugins):
    """``resolve_reward_channel`` attaches the parallel spec to a reward-model slot only; a rule-only
    channel stays model-less and the spec is inert there."""
    from swift.dev.reward.scorer import resolve_reward_channel

    # a rule-only channel holds no model, so the spec stays inert (no spec to attach anywhere)
    plan = resolve_reward_channel(RewardConfig(orm=['length_bonus'], orm_parallel_spec='dp2'), 'orm', MODEL, 'no')
    assert [type(entry).__name__ for entry in plan.entries] == ['str']  # just the rule name

    # an adapter with no model id resolves to a sampler-reusing generative judge, which DOES carry the spec
    plan = resolve_reward_channel(
        RewardConfig(prm_adapters=['/tmp/reward_adapter'], prm_parallel_spec='dp2'), 'prm', MODEL, 'transformers')
    (spec, ) = plan.specs
    assert spec.kind == 'generative_reuse'
    assert spec.parallel_spec == 'dp2'
