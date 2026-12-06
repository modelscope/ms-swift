# Copyright (c) ModelScope Contributors. All rights reserved.
"""Real multi-turn tool rollout through ``run_infer`` / ``infer_cli``: each episode leases a LocalEnv,
gets its own ToolManager and really executes the tool; only the sampler is scripted."""
import json
import os
from pathlib import Path

import pytest
from twinkle.data_format.sampling import SampledSequence, SampleResponse
from twinkle.template.tools import HermesQwenParser

MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'
_REPO = Path(__file__).resolve().parents[3]
_CUSTOM_TOOLS = _REPO / 'examples' / 'v5' / 'infer' / 'plugin' / 'custom_tools.py'

_PARSER = HermesQwenParser()
_OM, _CM = _PARSER.open_marker, _PARSER.close_marker
# The tool-call markup is assembled from the parser's own markers and chr(60)/chr(62) -- never typed as
# literal angle-bracket tags, which in a source string are indistinguishable from harness control markup.
_LT, _GT = chr(60), chr(62)


def _hermes_call(name, arg_key, arg_val):
    """A tool call in the markup the dev 'hermes' agent_template reads: a JSON named-call between the
    open/close markers (the XML parameter form is the twinkle parser's dialect, not the dev one)."""
    payload = json.dumps({'name': name, 'arguments': {arg_key: arg_val}})
    return _OM + '\n' + payload + '\n' + _CM


class _ScriptedToolSampler:
    """Canned tool call on turn 0, canned answer afterwards, each ``new_input_feature`` built through
    the real ``concat_input_feature``. The reply is chosen by counting assistant turns (the group runs
    concurrently on one shared sampler); ``sample`` is ``_enable_continous_work`` (one trajectory per
    call)."""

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
                stop_reason='stop', tokens=tokens, logprobs=logprobs, decoded=text,
                new_input_feature=completion)
            responses.append(SampleResponse(sequences=[seq]))
        return responses

    sample._enable_continous_work = True

    def sample_stream(self, trajectory, params, adapter_path=None, **kwargs):
        """The TUI's tool-calling turn streams (a MessageLedger episode): yield the whole reply as
        one delta with a 'stop' finish, which the loop records and parses for tool calls."""
        messages = trajectory.get('messages') or []
        turns = sum(1 for m in messages if m.get('role') == 'assistant')
        yield self.call_text if turns == 0 else self.answer_text, 'stop'

    def shutdown(self):
        pass

    def close(self):
        pass


def _fake_build_sampler(call_text, answer_text):
    """A stand-in for ``builders.build_sampler`` that scripts the sampler off the REAL template the
    recipe already built and passes in (so no weights, no GPU)."""

    def _build(model_config, *, template=None, **kwargs):
        return _ScriptedToolSampler(template, call_text, answer_text)

    return _build


@pytest.fixture(scope='module')
def template():
    """The real dev template over the cached tokenizer (``load_model=False``); a box without it
    cached skips, and the skip cascades to every test here."""
    from swift.dev.builder.template import build_template
    from swift.dev.config import TemplateConfig
    from swift.model import get_model_processor
    try:
        _, proc = get_model_processor(MODEL, load_model=False)
    except Exception as exc:  # noqa: BLE001 -- an unfetchable tokenizer is not a rollout defect
        pytest.skip(f'{MODEL}: tokenizer not fetchable ({type(exc).__name__})')
    return build_template(TemplateConfig(template='qwen2_5', max_length=2048), proc)


@pytest.fixture(scope='module')
def group_run(template, tmp_path_factory):
    """Drive ``run_infer``'s multi-turn tool path once and share the result: one prompt, a 2-candidate
    group, the calculator plugin, ``output_format='all'``. Candidates are captured at emit (the only
    place the token account is still whole); ``template`` is requested only to inherit its skip."""
    import swift.dev.builder as builders
    import swift.dev.recipe.infer.inferencer as inferencer
    from swift.dev.config import (DatasetConfig, DistributedConfig, GenerationConfig, InferConfig, ModelConfig,
                                  PluginConfig, RolloutConfig, TemplateConfig)
    from swift.dev.recipe.infer.run_infer import run_infer

    work = tmp_path_factory.mktemp('group')
    out_path = str(work / 'rollout.jsonl')
    prompt = {'messages': [{'role': 'user', 'content': 'What is 2*(3+4)? Use the calculator.'}]}
    captured = {}
    real_emit = inferencer._emit_all

    def emit_capture(*args, **kwargs):
        captured['candidates'] = args[3]
        return real_emit(*args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(builders, 'load_prompt_only_rows', lambda *a, **k: [prompt])
        patch.setattr(
            builders, 'build_sampler',
            _fake_build_sampler(_hermes_call('calculator', 'expression', '2*(3+4)'), 'The answer is 14.'))
        patch.setattr(inferencer, '_emit_all', emit_capture)
        rows = run_infer(
            ModelConfig(model=MODEL, task_type='causal_lm'),
            TemplateConfig(template='qwen2_5', max_length=2048),
            DatasetConfig(),
            InferConfig(num_return_sequences=2, batch_size=1),
            GenerationConfig(max_new_tokens=64, temperature=1.0),
            rollout_config=RolloutConfig(
                max_turns=4, tools=['calculator'], sandbox_num_envs=1,
                sandbox_workspace_root=str(work / 'sandbox')),
            plugin_config=PluginConfig(external_plugins=[str(_CUSTOM_TOOLS)]),
            backend='transformers',
            distributed_config=DistributedConfig(mode='local'),
            split_dataset_ratio=0.0,
            output_path=out_path)
    return rows, out_path, captured['candidates']


# --- dataset path: run_infer + calculator + the whole group in one row (dataset_tools.sh) -------


def test_multiturn_trajectory_runs_the_real_tool_loop(group_run):
    """The headline: a real tool episode ran end to end. user -> assistant(tool_call) -> tool(observation)
    -> assistant(answer), where the observation is the REAL calculator plugin's result (``2*(3+4)`` ->
    ``'14'``, an int -- not ``'14.0'``), proving the per-episode ``ToolManager`` dispatched into it."""
    rows, _, _ = group_run
    assert len(rows) == 1
    row = rows[0]
    assert len(row['all_messages']) == 2

    traj = row['all_messages'][0]
    assert [m['role'] for m in traj] == ['user', 'assistant', 'tool', 'assistant']
    call = traj[1]
    assert call['content'] == ''  # the whole turn was the call, so cleaning left nothing
    assert call['tool_calls'] == [{
        'type': 'function',
        'function': {
            'name': 'calculator',
            'arguments': {
                'expression': '2*(3+4)'
            }
        }
    }]
    # The real calculator executed, and the observation is tagged with the tool that produced it.
    assert traj[2] == {'role': 'tool', 'content': '14', 'name': 'calculator'}
    assert traj[-1] == {'role': 'assistant', 'content': 'The answer is 14.'}
    assert row['responses'] == ['The answer is 14.', 'The answer is 14.']


def test_response_token_ids_align_with_sampled_tokens(group_run, template):
    """``response_token_ids`` must be the EXACT tokens the sampler returned, in input order, with one
    rollout logprob each -- a shifted token account means wrong old_logps and a wrong importance ratio."""
    _, _, candidates = group_run
    candidate = candidates[0]
    response_token_ids = list(candidate['response_token_ids'])
    rollout_logps = list(candidate['rollout_logps'])

    assert response_token_ids, 'a generated trajectory must keep its trainable tokens'
    assert len(response_token_ids) == len(rollout_logps), 'one old_logp per response token, exactly'
    # The right tokens, not a run shifted by one: decoding them reproduces the final answer the sampler
    # actually emitted (the tool-call markup decodes to its text, the special markers drop out).
    decoded = template.tokenizer.decode(response_token_ids, skip_special_tokens=True)
    assert 'The answer is 14.' in decoded, decoded


def test_group_row_keeps_every_candidate_trajectory(group_run):
    """The 'all' row contract for a multi-turn group: ``messages`` is the FIRST candidate's full
    trajectory and ``all_messages`` holds every candidate's; the jsonl on disk round-trips the row."""
    rows, out_path, candidates = group_run
    row = rows[0]
    assert {'messages', 'responses', 'all_messages'} <= set(row)
    assert row['messages'] == candidates[0]['messages']
    assert row['all_messages'] == [candidate['messages'] for candidate in candidates]
    assert len(row['all_messages']) == len(candidates) > 1

    with open(out_path, encoding='utf-8') as f:
        written = [json.loads(line) for line in f if line.strip()]
    assert len(written) == 1 and written[0]['responses'] == row['responses']


def test_external_plugins_registers_the_calculator(group_run):
    """``--external_plugins`` imported the example's ``custom_tools.py``: its ``@register`` ran, so
    ``calculator`` resolves under the ``tool`` extension point."""
    from swift.dev.builder.sandbox import TOOL
    group_run  # the run above loaded the plugin file through PluginRegistry.load_configured
    assert 'calculator' in TOOL.entries


def test_cli_loads_external_tool_plugin_in_a_fresh_interpreter():
    """In a fresh interpreter (the CLI's import order), ``load_configured`` must declare swift's
    built-in plugin kinds before importing a user file, or ``@register('tool', ...)`` hits an empty
    registry; in-process tests cannot see this because the kinds are process-global."""
    import subprocess
    import sys

    script = (
        'from swift.dev.utils.plugin import PluginRegistry;'
        'from swift.dev.config import PluginConfig;'
        f'PluginRegistry.load_configured(PluginConfig(external_plugins=[{str(_CUSTOM_TOOLS)!r}]));'
        "print('REGISTERED' if PluginRegistry.get('tool', 'calculator') else 'MISSING')")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(_REPO / 'twinkle' / 'src'), str(_REPO)]))
    proc = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, env=env, cwd=str(_REPO))
    assert proc.returncode == 0, proc.stderr
    assert 'REGISTERED' in proc.stdout, proc.stdout


# --- interactive path: infer_cli + sandbox + a real run_command (tui_tools_multiturn.sh) ---


def test_infer_cli_multiturn_sandbox_executes_a_real_command(template, monkeypatch, capsys, tmp_path):
    """``infer_cli`` with ``--tools sandbox`` runs the same per-episode rollout with the env-bound
    ``run_command`` over a real LocalEnv: a real shell command writes a proof file into the leased
    workspace, and the REPL prints the tool trace and the final answer."""
    import builtins

    import swift.dev.builder as builders
    from swift.dev.config import GenerationConfig, ModelConfig, RolloutConfig, TemplateConfig
    from swift.dev.recipe.infer.infer_tui import infer_cli

    proof = tmp_path / 'proof.txt'
    call = _hermes_call('run_command', 'command', f'echo executed > {proof}')
    monkeypatch.setattr(builders, 'build_sampler', _fake_build_sampler(call, 'The command printed hello.'))

    lines = ['run something', 'quit']
    state = {'i': 0}

    def fake_input(prompt=''):
        index = state['i']
        state['i'] += 1
        if index < len(lines):
            return lines[index]
        raise EOFError

    monkeypatch.setattr(builtins, 'input', fake_input)

    infer_cli(
        ModelConfig(model=MODEL, task_type='causal_lm'),
        TemplateConfig(template='qwen2_5', max_length=2048),
        GenerationConfig(max_new_tokens=64, temperature=1.0),
        backend='transformers',
        rollout_config=RolloutConfig(
            max_turns=4, tools=['sandbox'], sandbox_num_envs=1,
            sandbox_workspace_root=str(tmp_path / 'sandbox')))

    out = capsys.readouterr().out
    assert 'called tools: run_command' in out, out
    assert 'The command printed hello.' in out, out
    assert 'Bye' in out
    # The real LocalEnv ran the command in the workspace it leased -- the proof only exists if the
    # env-bound EnvTool actually dispatched, which a traced-but-unexecuted call would not produce.
    assert proof.exists() and proof.read_text().strip() == 'executed'
