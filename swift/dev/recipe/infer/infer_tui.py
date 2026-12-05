# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional, Sequence, Tuple

if TYPE_CHECKING:
    from swift.dev.config import (
        GenerationConfig,
        ModelConfig,
        QuantizeConfig,
        RolloutConfig,
        TemplateConfig,
    )

# ANSI colors, mirroring auto/app.py so the two terminal tools feel alike.
_CYAN = '\033[1;36m'
_GREEN = '\033[1;32m'
_YELLOW = '\033[1;33m'
_DIM = '\033[2m'
_RESET = '\033[0m'

#: Keep the conversation bounded; pruning cuts at a user boundary so a turn is never half-dropped.
_MAX_HISTORY_MESSAGES = 50

#: Sentinel returned by ``_CliState.read_query`` for 'quit', kept distinct from an empty line (which
#: means "reprompt") and from None (a command that was already handled).
_QUIT = object()


def infer_cli(
    model_config: ModelConfig,
    template_config: TemplateConfig,
    generation_config: Optional[GenerationConfig] = None,
    *,
    backend: Literal['vllm', 'sglang', 'transformers', 'openai'] = 'vllm',
    engine_args: Optional[Dict[str, Any]] = None,
    adapters: Optional[List[str]] = None,
    quantize_config: Optional[QuantizeConfig] = None,
    multi_round: bool = True,
    rollout_config: Optional[RolloutConfig] = None,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> None:
    """Interactive REPL. Commands: ``clear`` / ``reset-system`` / ``multi-line`` / ``single-line`` / ``quit``.

    History is kept across turns unless ``multi_round`` is False. With ``rollout_config.tools`` and
    ``max_turns`` set, each turn runs the tool-calling rollout (streamed live when the sampler
    streams); otherwise a plain chat turn (streamed when ``generation_config.stream``). A multimodal
    template prompts for media paths first, matching legacy's ``input_mm_data``. ``backend='openai'``
    chats with a served model over its OpenAI API (``base_url`` / ``api_key``), one request per turn;
    that backend loads no local model, so ``model_config.model`` is only the served name.
    """
    from dataclasses import asdict

    from swift.dev.builder import (apply_generation_baseline, build_sampler, build_template, load_model_processor,
                                    to_sampling_params)

    template = None
    if backend != 'openai':
        _, processor = load_model_processor(model_config)
        template = build_template(template_config, processor)
    is_multimodal = bool(getattr(getattr(template, 'model_meta', None), 'is_multimodal', False))
    sampler = build_sampler(
        model_config,
        backend=backend,
        engine_args=engine_args,
        template=template,
        adapters=adapters,
        quantize_config=quantize_config,
        base_url=base_url,
        api_key=api_key)
    adapter_path = adapters[0] if adapters else None
    # The OpenAI backend has no local model: --model is only the served name, and the server keeps
    # its own generation defaults. Every local backend still reads the model's generation_config.json.
    local_model = None if backend == 'openai' else model_config.model
    apply_generation_baseline(generation_config, local_model)
    params = to_sampling_params(generation_config)
    stream = bool(generation_config is not None and generation_config.stream)

    # Tools need the multi-turn engine, which requires max_turns; validate already rejects tools
    # without it, so this gate is just "did the user actually configure a tool rollout".
    tools_on = bool(rollout_config is not None and rollout_config.tools
                    and rollout_config.max_turns is not None)
    rollout = None
    if tools_on:
        from swift.dev.builder.streaming import build_rollout

        # The run's tools come from rollout_config; the env opens one session per episode -- for the
        # REPL that is the single interactive conversation; teardown is rollout.close(), not shutdown.
        rollout = build_rollout(sampler, template, rollout_config, sampling_params=asdict(params),
                                adapter_path=adapter_path)

    state = _CliState(system=template_config.system)
    _print_welcome(tools_on, stream)
    try:
        while True:
            try:
                query = state.read_query()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if query is None:
                continue
            if query is _QUIT:
                break

            state.add_query(query)
            if is_multimodal:
                # A multimodal template needs its media before the turn is built: prompt_media fills
                # state.media, which to_trajectory then attaches (legacy's input_mm_data).
                try:
                    state.prompt_media(['images', 'audios', 'videos'])
                except (EOFError, KeyboardInterrupt):
                    # End of input here must exit like it does at the query prompt, not traceback.
                    print()
                    break
            trajectory = state.to_trajectory()
            if rollout is not None:
                response = _run_tool_turn(rollout, trajectory)
            elif stream:
                response = _run_stream_turn(sampler, trajectory, params, adapter_path)
            else:
                response = _run_plain_turn(sampler, trajectory, params, adapter_path)
            if multi_round:
                state.add_response(response)
            else:
                state.clear()
    finally:
        # Releasing the model spins down the vLLM engine core and its workers, silently for a few
        # seconds -- say so, or a second Ctrl+C mid-exit dumps a traceback and leaks IPC objects.
        print(f'\n{_DIM}Shutting down (releasing the model and sandbox), please wait...{_RESET}', flush=True)
        try:
            if rollout is not None:
                rollout.close()
            # An API sampler holds no engine to release; a local one spins down its workers here.
            shutdown = getattr(sampler, 'shutdown', None)
            if shutdown is not None:
                shutdown()
        except KeyboardInterrupt:
            # The OS reclaims the workers' memory and IPC objects once the process dies, and atexit's
            # shutdown is idempotent -- acknowledge instead of propagating a scary stack.
            print(f'{_YELLOW}Interrupted during shutdown; exiting.{_RESET}', flush=True)
    print(f'\n{_DIM}Bye.{_RESET}')


def _print_welcome(tools_on: bool, stream: bool) -> None:
    mode = 'tool-calling' if tools_on else ('streaming' if stream else 'single-shot')
    print(f'{_CYAN}swift infer{_RESET} — interactive {mode} chat')
    print(f'{_DIM}Commands: clear | reset-system | multi-line | single-line | quit{_RESET}')
    if tools_on:
        print(f"{_DIM}Tools are on: each turn runs the model's tool loop until it answers or hits max_turns.{_RESET}")
    print()


def _run_stream_turn(sampler: Any, trajectory: Dict[str, Any], params: Any, adapter_path: Optional[str]) -> str:
    """One streamed chat turn: echo tokens as they arrive, return the full text."""
    print(f'{_CYAN}Agent:{_RESET} ', end='', flush=True)
    pieces: List[str] = []
    for delta, _finish_reason in sampler.sample_stream(trajectory, params, adapter_path=adapter_path):
        if delta:
            print(delta, end='', flush=True)
            pieces.append(delta)
    print(flush=True)
    return ''.join(pieces)


def _run_plain_turn(sampler: Any, trajectory: Dict[str, Any], params: Any, adapter_path: Optional[str]) -> str:
    """One non-streamed chat turn."""
    from swift.dev.builder import sampled_texts
    texts = sampled_texts(sampler.sample([trajectory], params, adapter_path=adapter_path))
    response = texts[0][0] if texts and texts[0] else ''
    print(f'{_CYAN}Agent:{_RESET} {response}', flush=True)
    return response


def _run_tool_turn(rollout: Any, trajectory: Dict[str, Any]) -> str:
    """One human turn through the tool-calling rollout, streamed live.

    ``rollout.stream`` yields the episode as it happens: ``StreamDelta`` deltas echo as they arrive
    (across every tool-loop turn), ``StreamToolCall`` traces each turn's dispatched tools, and the
    final ``StreamDone`` carries the transcript. Only the final assistant text re-enters the history
    -- the tool plumbing is per-turn, and the next human turn starts from the answer. A sampler
    without ``sample_stream`` (an API sampler) runs the same loop as one batch call instead.
    """
    from twinkle_agentic.rollout import StreamDelta, StreamDone, StreamToolCall

    if not hasattr(rollout.sampler, 'sample_stream'):
        return _run_tool_turn_batch(rollout, trajectory)
    print(f'{_CYAN}Agent:{_RESET} ', end='', flush=True)
    response = ''
    truncated = False
    # sampling_params, the adapter and the tools are the rollout's own -- nothing per-turn needs re-passing.
    for event in rollout.stream(trajectory):
        if isinstance(event, StreamDelta):
            if event.text:
                print(event.text, end='', flush=True)
        elif isinstance(event, StreamToolCall):
            if event.names:
                print(f'\n  {_DIM}↳ called tools: {", ".join(event.names)}{_RESET}')
            # The next turn generates a fresh reply; give it its own speaker prefix.
            print(f'{_CYAN}Agent:{_RESET} ', end='', flush=True)
        elif isinstance(event, StreamDone):
            # StreamDone carries the MESSAGE-level transcript trajectory (a plain dict), not
            # a rollout-internal record: the reply is the final assistant turn's text.
            trajectory = event.trajectory
            assistant_turns = [m for m in trajectory.get('messages', []) if m.get('role') == 'assistant']
            response = (assistant_turns[-1].get('content') or '') if assistant_turns else ''
            truncated = bool(trajectory.get('truncated'))
    print(flush=True)
    if truncated:
        print(f'  {_YELLOW}[trajectory truncated at max_turns / max_trajectory_tokens]{_RESET}')
    return response


def _run_tool_turn_batch(rollout: Any, trajectory: Dict[str, Any]) -> str:
    """One human turn through the tool-calling rollout as a single batch call (no live streaming)."""
    from twinkle.data_format import last_assistant_text

    rows = rollout([trajectory])
    response = last_assistant_text(rows[0]) if rows else ''
    if rows and rows[0].get('truncated'):
        print(f'  {_YELLOW}[trajectory truncated at max_turns / max_trajectory_tokens]{_RESET}')
    print(f'{_CYAN}Agent:{_RESET} {response}', flush=True)
    return response


class _CliState:
    """Conversation state for :func:`infer_cli`, i.e. legacy's ``InferCliState``."""

    def __init__(self, system: Optional[str] = None):
        self.system = system
        self.messages: List[Dict[str, Any]] = []
        self.media: Dict[str, List[str]] = {'images': [], 'audios': [], 'videos': []}
        self.multiline = False

    def clear(self) -> None:
        self.messages = []
        self.media = {key: [] for key in self.media}

    def add_query(self, query: str) -> None:
        self.messages.append({'role': 'user', 'content': query})

    def add_response(self, response: str) -> None:
        self.messages.append({'role': 'assistant', 'content': response})
        self._prune()

    def _prune(self) -> None:
        """Bound the history, cutting at a user boundary so an assistant answer is never orphaned."""
        if len(self.messages) <= _MAX_HISTORY_MESSAGES:
            return
        cut = len(self.messages) - _MAX_HISTORY_MESSAGES
        while cut < len(self.messages) and self.messages[cut].get('role') != 'user':
            cut += 1
        if cut < len(self.messages):
            self.messages = self.messages[cut:]

    def to_trajectory(self) -> Dict[str, Any]:
        trajectory: Dict[str, Any] = {'messages': list(self.messages)}
        if self.system:
            trajectory['messages'] = [{'role': 'system', 'content': self.system}] + trajectory['messages']
        for key, values in self.media.items():
            if values:
                trajectory[key] = list(values)
        return trajectory

    def read_query(self):
        """Read one turn, handling the commands. Returns the query, None (handled), or ``_QUIT``."""
        raw = self._read_raw()
        stripped = raw.strip()
        if not stripped:
            return None
        lowered = stripped.lower()
        if lowered in ('quit', 'exit', 'q'):
            return _QUIT
        if lowered == 'clear':
            self.clear()
            print(f'{_DIM}History cleared.{_RESET}')
            return None
        if lowered == 'reset-system':
            self.system = input('Enter the new system prompt: ').strip() or None
            self.clear()
            print(f'{_DIM}System set to {self.system!r}; history cleared (a mid-conversation system swap '
                  f'would leave turns answered under the old one).{_RESET}')
            return None
        if lowered in ('multi-line', 'single-line'):
            self.multiline = lowered == 'multi-line'
            print(f'{_DIM}multi-line mode: {self.multiline}{_RESET}')
            return None
        return stripped

    def _read_raw(self) -> str:
        if not self.multiline:
            return input(f'{_GREEN}You:{_RESET} ')
        print(f'{_GREEN}You:{_RESET} {_DIM}(multi-line; end with a single "#" on its own line){_RESET}')
        lines = []
        while True:
            line = input()
            if line.strip() == '#':
                break
            lines.append(line)
        return '\n'.join(lines)

    def prompt_media(self, kinds: Sequence[str]) -> None:
        """Ask for media paths -- one per line, blank line to finish each kind (legacy's ``input_mm_data``).

        Each kind loops until a blank line, so any number of media can attach to this turn; the paths
        land in ``self.media`` and ``to_trajectory`` attaches them. The running count in the prompt is
        what signals "you can keep going" -- without it the prompt reads as one-path-only.
        """
        for kind in kinds:
            singular = kind[:-1]
            while True:
                collected = len(self.media.get(kind) or [])
                hint = f', {collected} added' if collected else ''
                path = input(f'Input {singular} path/url, one per line (blank to finish{hint}): ').strip()
                if not path:
                    break
                self.media.setdefault(kind, []).append(path)
