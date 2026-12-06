# Copyright (c) ModelScope Contributors. All rights reserved.
"""End-to-end multi-turn TOOL rollout through dev's real production wiring (no GPU, no weights).

The other infer tests each stop short of this seam:

* ``test_sandbox.py`` pins ``build_tool_sandbox`` / ``build_env_pool`` / ``tool_manager_for`` with the
  twinkle env classes monkeypatched -- pure wiring, nothing ever executes a tool.
* ``test_template_contract.py`` drives twinkle's ``MultiTurnRollout`` DIRECTLY with one shared
  ``ToolManager`` -- it never crosses dev's ``RolloutEngine`` / ``configure_multi_turn`` /
  ``_generate_with_envs`` per-episode path, and never runs dev's ``trajectory_to_rollout_sample`` (the
  translation layer where ``_trainable_positions`` lives).
* ``test_pipeline_fast.py`` serves candidates from a cache (``sampler='no'``), so it never samples.

This file closes that gap the way the two tool examples
actually run (``dataset_tools.sh`` / ``tui_tools_multiturn.sh``): ``run_infer`` and ``infer_cli`` build the REAL ``RolloutEngine``, call
``build_tool_sandbox`` -> ``configure_multi_turn(env_pool, tool_plugins)``, and drive
``_generate_with_envs`` -- each episode leases a real ``LocalEnv``, gets its OWN ``ToolManager`` from the
plugin's ``build(env)``, really executes the tool, and the finished trajectory is translated by dev's
``trajectory_to_rollout_sample``. Only the sampler is scripted (canned replies through the real
template's ``concat_input_feature``), so no model forward and no GPU are needed; everything downstream of
``sample`` is production code.

That full loop is what caught a real off-by-one in ``_trainable_positions`` (output-order
``completion_mask`` intersected against input-order ``labels``): it slipped every trainable position, so
``response_token_ids`` no longer named the tokens the sampler returned and ``_sampled_token_logprobs``
rejected them -- crashing exactly the multi-turn tool dump ``dataset_tools.sh`` runs.
``test_response_token_ids_align_with_sampled_tokens`` is the regression that pins the fix.
"""
import json
import os
from pathlib import Path

import pytest
from twinkle.data_format.sampling import SampledSequence, SampleResponse
from twinkle.template.tools import HermesQwenParser

MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'
_REPO = Path(__file__).resolve().parents[3]
# 1a1d516e7 split examples into examples/v5, then 2818563be renamed infer/code -> infer/plugin.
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
    """Returns a canned tool call on the first turn and a canned answer afterwards, building each
    ``new_input_feature`` through the REAL ``DevMixin.concat_input_feature`` -- the exact object the
    ledger adopts via ``record``.

    The reply is chosen by counting assistant turns already on the pif, NOT by mutable sampler state,
    because ``_generate_with_envs`` runs the group's trajectories concurrently on one shared sampler
    (a turn counter would race). ``sample`` is declared ``_enable_continous_work`` since the multi-turn
    engine samples one trajectory per call and refuses a sampler that would slice such a batch.
    """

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
    """The REAL dev template over the cached tokenizer (``load_model=False``: tokenizer only, CPU-only).
    A fresh box without the tokenizer cached skips rather than fails, and every test here depends on it
    so the skip cascades."""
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
    """Drive ``run_infer``'s real multi-turn tool path ONCE (the ``dataset_tools.sh`` shape) and share
    the result: one prompt, a 2-candidate group, the calculator tool loaded from ``--external_plugins``,
    ``output_format='all'`` (every candidate's full trajectory in ``all_messages``). The candidates are
    captured on their way into the emit, which is the only place the token account is still whole.
    ``template`` is requested only to inherit its skip; ``run_infer`` builds its own."""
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
    """Regression for the ``_trainable_positions`` off-by-one. ``response_token_ids`` must be the EXACT
    tokens the sampler returned, in input order, with one rollout logprob each. Selecting the
    output-order mask against input-order labels slipped every position, so the token account no
    longer named the sampled ones (``_sampled_token_logprobs`` raises on it; a lenient consumer would
    keep a misaligned account -- wrong old_logps -> wrong importance ratio)."""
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
    trajectory and ``all_messages`` holds every candidate's, so no candidate's tool calls are lost.
    (The prompt-only ``messages`` shape belonged to the removed 'grpo' format.) The jsonl on disk
    round-trips the returned row."""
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
    """``--external_plugins`` really imported ``examples/infer/code/custom_tools.py``: its ``@register``
    ran, so ``calculator`` resolves under the ``tool`` extension point. (That it also EXECUTED is proven
    by the ``'14'`` observation in ``test_multiturn_trajectory_runs_the_real_tool_loop``.)"""
    from swift.dev.builder.sandbox import TOOL
    group_run  # the run above loaded the plugin file through PluginRegistry.load_configured
    assert 'calculator' in TOOL.entries


def test_cli_loads_external_tool_plugin_in_a_fresh_interpreter():
    """Regression for a real, example-breaking bug the in-process tests above structurally cannot see.

    ``swift infer`` loads ``--external_plugins`` inside ``process_configs`` -- BEFORE any recipe imports
    ``swift.dev.rollout.sandbox``, the module whose import declares the ``tool`` kind. A plugin doing
    ``@PluginRegistry.register('tool', 'calculator')`` therefore hit an empty ``PluginRegistry.KINDS`` and
    crashed with "plugin kind `tool` is not registered", breaking ``dataset_tools.sh`` on EVERY
    backend (the crash is in the config lifecycle, before backend selection). The in-process tests miss it
    because some earlier test in the session already imported sandbox, populating ``KINDS`` process-wide.

    A fresh interpreter reproduces the CLI's import order exactly, so this pins the fix: ``load_configured``
    must declare swift's built-in kinds itself (``_declare_builtin_kinds``) before importing a user file.
    """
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
    """The interactive example's defining capability: ``infer_cli`` with ``--tools sandbox`` runs the
    SAME per-episode rollout, but the tool is the env-bound ``run_command`` (``EnvTool.from_env`` over a
    real ``LocalEnv``), not a plugin that ignores its env. A real shell command writes a proof file into
    the leased workspace, so this asserts the sandbox truly executed -- not merely that the call was
    traced -- and that the REPL prints the tool trace and the final answer."""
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
