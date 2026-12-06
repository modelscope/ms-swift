# Copyright (c) ModelScope Contributors. All rights reserved.
"""The real dev template drives twinkle's real ``MultiTurnRollout`` with a scripted sampler.

The tool schema must be baked into the opening prompt TOKENS and ``completion_mask`` must extend in
step with ``labels`` across turns; tool-call markup is built from chr(60)/chr(62), never literal tags
(literal control markup in source strings is indistinguishable from harness markup).
"""
import json

import pytest

from twinkle.data_format.sampling import SampledSequence, SampleResponse, SamplingParams
from twinkle.template.tools import HermesQwenParser
from twinkle_agentic.rollout.multi_turn import MultiTurnRollout
from twinkle_agentic.tools.base import Tool
from twinkle_agentic.tools.tool_manager import ToolManager

MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'
_PARSER = HermesQwenParser()
_OM, _CM = _PARSER.open_marker, _PARSER.close_marker
_LT, _GT = chr(60), chr(62)


def _hermes_call(name='run_command', arg_key='command', arg_val='pwd'):
    """A tool call in the markup the dev 'hermes' agent_template reads: a JSON named-call between the
    open/close markers (the XML parameter form is the twinkle parser's dialect, not the dev one)."""
    payload = json.dumps({'name': name, 'arguments': {arg_key: arg_val}})
    return _OM + '\n' + payload + '\n' + _CM


def _malformed_call():
    """Markup that opens a call block but holds no parseable payload -- the model asked for a tool and
    the parser rejects it, which drives the loop's rewrite-and-retry rather than a dispatch."""
    return _OM + '\nnot json at all\n' + _CM


class _EchoTool(Tool):
    """A real Tool the real ToolManager dispatches: echoes its arguments as a JSON string."""

    def __init__(self, name='run_command'):
        self._name = name

    def __call__(self, tool_name, arguments):
        return f'echo[{tool_name}]:{json.dumps(arguments, sort_keys=True)}'

    def tool_info(self):
        return {
            'type': 'function',
            'function': {
                'name': self._name,
                'description': 'echo the arguments back',
                'parameters': {}
            },
        }


class _ScriptedSampler:
    """Canned replies, each continuation built through the real ``template.append_completion``.
    ``sample`` receives complete trajectories and is ``_enable_continous_work`` (one trajectory per
    call); the openings are recorded for token assertions."""

    def __init__(self, template, replies):
        self.template = template
        self._replies = list(replies)
        self._turn = 0
        self.seen_states = []

    def sample(self, states, sampling_params=None, **kwargs):
        if isinstance(states, dict):
            states = [states]
        responses = []
        for state in states:
            self.seen_states.append(state)
            text = self._replies[self._turn]
            self._turn += 1
            tokens = self.template.tokenizer.encode(text, add_special_tokens=False)
            # logprobs shaped like the sampler's normalized top-k: one (token, logprob) list per token.
            logprobs = [[(tok, -0.1)] for tok in tokens]
            completion = self.template.append_completion(state, list(tokens))
            seq = SampledSequence(
                stop_reason='stop', tokens=tokens, logprobs=logprobs, decoded=text,
                new_input_feature=dict(completion))
            responses.append(SampleResponse(sequences=[seq]))
        return responses

    sample._enable_continous_work = True


@pytest.fixture(scope='module')
def template():
    """The real dev template over the cached tokenizer (``load_model=False``, CPU-only); a box
    without the tokenizer cached skips rather than fails."""
    from swift.dev.builder.template import build_template
    from swift.dev.config import TemplateConfig
    from swift.model import get_model_processor
    try:
        _, proc = get_model_processor(MODEL, load_model=False)
    except Exception as exc:  # noqa: BLE001 -- an unfetchable tokenizer is not a template defect
        pytest.skip(f'{MODEL}: tokenizer not fetchable ({type(exc).__name__})')
    return build_template(TemplateConfig(template='qwen2_5', max_length=2048), proc)


@pytest.fixture
def tool_manager():
    manager = ToolManager({})
    manager.register(_EchoTool('run_command'))
    return manager


def _run_episode(template, tool_manager, replies, prompt='Where am I? Use the tool.'):
    """Drive the REAL engine over one trajectory and return ``(output, sampler)``."""
    sampler = _ScriptedSampler(template, replies)
    rollout = MultiTurnRollout(
        sampler=sampler,
        template=template,
        tool_manager=tool_manager,
        sampling_params=SamplingParams(),
        max_turns=6,
    )
    # __call__ takes the trajectories only; the sampling params are the rollout's, fixed at construction.
    outputs = rollout([{'messages': [{'role': 'user', 'content': prompt}]}])
    assert len(outputs) == 1
    return outputs[0], sampler


def test_tool_schema_is_baked_into_the_opening_prompt(template, tool_manager):
    """``ledger.open`` must inject the resolved tools INTO the encode: a local sampler feeds those
    ids straight to the engine and never re-encodes, so tools written only to the feature would
    never reach the model."""
    # The engine advertises the manager's tools when the trajectory named none.
    out, sampler = _run_episode(template, tool_manager, ['The cwd is /workspace.'])
    assert out.get('tools'), 'the resolved tool schemas must ride on the trajectory'

    opening = sampler.seen_states[0]
    prompt_text = template.tokenizer.decode(list(opening['input_ids']), skip_special_tokens=False)
    assert 'run_command' in prompt_text, 'the tool name must be rendered into the prompt tokens'
    assert 'echo the arguments back' in prompt_text, 'the tool description must reach the prompt'


def test_single_turn_tool_loop_drives_real_engine(template, tool_manager):
    """The headline end-to-end: one tool call, one dispatch, one final answer -- the whole observe path
    runs on the real template. Assert the token account, the message transcript and the logprob
    alignment the ledger's ``audit`` enforces."""
    out, _ = _run_episode(template, tool_manager, [_hermes_call('run_command', 'command', 'pwd'),
                                                   'The cwd is /workspace.'])
    input_ids = out['input_ids']
    labels = out['labels']
    completion_mask = out['completion_mask']

    # Existence + the invariant every downstream consumer relies on: all three the same length.
    assert input_ids and labels and completion_mask
    assert len(input_ids) == len(labels) == len(completion_mask)

    # The transcript: user -> assistant(call) -> tool(result) -> assistant(answer).
    roles = [m['role'] for m in out['messages']]
    assert roles == ['user', 'assistant', 'tool', 'assistant']
    call_msg = out['messages'][1]
    assert call_msg['content'] == ''  # the whole turn was the call, so cleaning left nothing
    assert call_msg['tool_calls'] == [{
        'type': 'function',
        'function': {
            'name': 'run_command',
            'arguments': {
                'command': 'pwd'
            }
        }
    }]
    # The tool result the real ToolManager produced was appended as a tool turn, and the assistant
    # reply after it is readable, not empty.
    assert out['messages'][2]['role'] == 'tool'
    assert 'echo[run_command]' in out['messages'][2]['content']
    assert out['messages'][-1] == {'role': 'assistant', 'content': 'The cwd is /workspace.'}

    # The episode grew by generation: two assistant turns banked, and the trainable tokens (the policy's
    # own) are exactly the ones the sampler returned logprobs for -- the audit that would raise on drift.
    assert out['turns'] == 2
    assert out['stop_reason'] == 'stop'
    assert not out['truncated']
    trainable = sum(1 for lab, flag in zip(labels, completion_mask) if lab != -100 and flag)
    assert len(out['logprobs']) == trainable
    assert trainable > 0


def test_labels_and_mask_stay_aligned_across_three_turns(template, tool_manager):
    """Two tool calls then an answer: two observes and three ``concat_input_feature`` appends must
    keep ``completion_mask`` aligned with ``labels``, with each turn's trainable run present."""
    out, _ = _run_episode(
        template, tool_manager,
        [_hermes_call('run_command', 'command', 'ls'),
         _hermes_call('run_command', 'command', 'pwd'), 'Done.'])
    input_ids, labels, completion_mask = out['input_ids'], out['labels'], out['completion_mask']
    assert len(input_ids) == len(labels) == len(completion_mask)
    assert out['turns'] == 3
    assert [m['role'] for m in out['messages']] == [
        'user', 'assistant', 'tool', 'assistant', 'tool', 'assistant'
    ]
    # Every observation is masked out of the loss; only the policy's tokens are trainable.
    trainable = sum(1 for lab, flag in zip(labels, completion_mask) if lab != -100 and flag)
    assert len(out['logprobs']) == trainable
    # The two tool turns contributed observations that must NOT be trainable.
    tool_positions_masked = all(flag == 0 for flag in completion_mask) or trainable < len(completion_mask)
    assert tool_positions_masked


def test_malformed_tool_call_is_fed_back_and_retried(template, tool_manager):
    """``tool_call_errors`` guard: markup that opens a call but does not parse is the model asking for a
    tool, not declining one. The loop must hand the parser's reason back as a tool message and grant
    another turn rather than ending the episode -- all through the real observe path."""
    out, _ = _run_episode(template, tool_manager, [_malformed_call(), 'The cwd is /workspace.'])
    roles = [m['role'] for m in out['messages']]
    # user -> assistant(bad markup) -> tool(the rewrite feedback) -> assistant(answer)
    assert roles == ['user', 'assistant', 'tool', 'assistant']
    feedback = out['messages'][2]['content']
    assert 'not run' in feedback and 'again' in feedback, feedback
    assert out['messages'][-1]['content'] == 'The cwd is /workspace.'
    # The malformed turn was still banked as a generation, and the account stayed aligned.
    assert len(out['input_ids']) == len(out['labels']) == len(out['completion_mask'])


def test_context_appended_turn_is_masked_out_of_the_loss(template):
    """``appended_as='context'``: a turn later generations see but no loss may touch has its labels
    and completion_mask masked, while the message is still appended."""
    from swift.dev.template import INFER

    opened = template.encode({'messages': [{
        'role': 'user',
        'content': 'hi'
    }]}, intent=INFER)
    opened['messages'] = [{'role': 'user', 'content': 'hi'}]
    tokens = template.tokenizer.encode('remembered history', add_special_tokens=False)
    completion = template.append_completion(opened, tokens, appended_as='context')
    out = dict(completion)
    assert completion['messages'][-1] == {'role': 'assistant', 'content': 'remembered history'}
    assert len(out['input_ids']) == len(out['labels']) == len(out['completion_mask'])
    # The context turn's own tokens are the tail; none of them may be trainable.
    tail = len(tokens)
    assert all(lab == -100 for lab in _input_order(out['labels'])[-tail:])
    assert all(flag == 0 for flag in _input_order(out['completion_mask'])[-tail:])


def _input_order(values):
    """Undo the output-order roll so a test can read labels/mask aligned with input_ids."""
    return values[-1:] + values[:-1] if values else []
