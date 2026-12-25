# Copyright (c) ModelScope Contributors. All rights reserved.
"""The researcher engine: native vLLM in a releasable, checkpoint-specific subprocess.

The controller never holds the model. It talks to this module over files: one
``request_*.json`` in, one ``response_*.json`` out, so a crashed controller leaves the
engine serving and a resumed one reattaches to the exact recorded process instead of
re-loading weights. The engine loads its own checkpoint at startup; when the lineage
adopts a new one, ``ResearchPolicy`` stops the process and the next ``complete()`` starts
a fresh one on the new weights.

Its GPUs are separate from the harness step allocation: ``config.json``'s
``inference.cuda_visible_devices`` names the researcher's cards, and every harness step
claims from the run's remaining ``rsi_gpu_slots``. A training step and the engine can
therefore run at the same time without contending for the same card.
"""
import json
import os
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path

# The controller imports this module after run_rsi spliced the harness branch in; the
# ``python -m`` path splices for itself, the same append contract worker_entry uses (never
# prepend: business modules must keep resolving to the ambient twinkle).
_extra = os.environ.get('RSI_HARNESS_TWINKLE_ROOT')
if _extra:
    import twinkle
    _splice = str(Path(_extra) / 'twinkle')
    if _splice not in twinkle.__path__:
        twinkle.__path__.append(_splice)

from twinkle.harness.engine import atomic_json, read_json  # noqa: E402

# Keys config.json's ``inference`` block uses for this module itself; the rest pass
# straight through to the vLLM engine constructor (tensor_parallel_size, max_model_len,
# gpu_memory_utilization, ...).
_CONTROL_KEYS = ('cuda_visible_devices', 'max_output_tokens', 'temperature', 'top_p', 'top_k', 'template_options')


def _flatten_ids(ids):
    """Unwrap to a flat list of ints: BatchEncodings nest one BatchEncoding deep (and behave
    like neither dict nor list under isinstance), fast tokenizers hand back Encoding rows."""
    if isinstance(ids, dict) or hasattr(ids, 'keys'):  # dict and dict-like (BatchEncoding)
        return _flatten_ids(ids['input_ids'])
    if isinstance(ids, (list, tuple)) and len(ids) and not isinstance(ids[0], int):
        return _flatten_ids(ids[0])
    if hasattr(ids, 'ids'):
        return list(ids.ids)
    return [int(token) for token in ids]


def _prompt_ids(tokenizer, messages, tools, template_options=None):
    """Native token ids for one chat request, the same ids generation will consume."""
    ids = tokenizer.apply_chat_template(
        messages, tools=tools, add_generation_prompt=True, tokenize=True, **(template_options or {}))
    return _flatten_ids(ids)


def fit_messages(messages, tools, tokenizer, budget, template_options=None):
    """Fit native token counts, dropping only whole historical tool exchanges."""
    prefix, history, suffix = messages[:2], messages[2:-1], messages[-1:]

    def fits(start):
        result = prefix + history[start:] + suffix
        return result, len(_prompt_ids(tokenizer, result, tools, template_options)) <= budget

    result, okay = fits(0)
    if okay:
        return result
    # Drop from the oldest exchange, but never split one: an assistant tool call without
    # its tool result is a template the chat format cannot render.
    boundaries = [i for i, message in enumerate(history) if i and message['role'] != 'tool'] + [len(history)]
    result, okay = fits(len(history))
    if not okay:
        raise ValueError('Current objective and state exceed the native context budget')
    low, high = 0, len(boundaries) - 1
    while low <= high:
        middle = (low + high) // 2
        candidate, okay = fits(boundaries[middle])
        if okay:
            result = candidate
            high = middle - 1
        else:
            low = middle + 1
    return result


class AttachedProcess:
    """Recover only the exact engine process recorded by this run."""

    def __init__(self, saved, root):
        if saved['host'] != socket.gethostname():
            raise RuntimeError('Resume the researcher on its original allocation head')
        self.saved, self.root, self.pid = saved, str(root), saved['pid']
        self.returncode = None

    def poll(self):
        try:
            from twinkle.harness.local import process_identity
            identity = process_identity(self.pid)
            cmd = Path('/proc', str(self.pid), 'cmdline').read_bytes()
            if (identity['state'] == 'Z' or identity['start_ticks'] != self.saved['start_ticks']
                    or b'swift.dev.recipe.rsi.policy' not in cmd or self.root.encode() not in cmd):
                raise ProcessLookupError('Recorded engine identity changed')
        except OSError:
            self.returncode = 0 if (Path(self.root) / 'policy/stopped.json').exists() else 1
        return self.returncode

    def wait(self, timeout):
        deadline = time.monotonic() + timeout
        while self.poll() is None:
            if time.monotonic() > deadline:
                raise subprocess.TimeoutExpired(str(self.pid), timeout)
            time.sleep(.2)
        return self.returncode


def parse_response(decoded, stop_reason):
    from twinkle.template.tools.qwen import HermesQwenParser
    if str(stop_reason) == 'length':
        raise ValueError('Research response exceeded its output budget')
    parser = HermesQwenParser()
    text = decoded.split('</think>', 1)[-1].removesuffix('<|im_end|>').strip()
    calls = []
    if '<tool_call>' in text and '</tool_call>' in text:
        for call in parser.parse(text):
            fn = call['function']
            calls.append({
                'id': 'call_' + uuid.uuid4().hex,
                'type': 'function',
                'function': {
                    'name': fn['name'],
                    # Keep the arguments a mapping: the Qwen chat template renders tool calls
                    # with an ``arguments|items`` loop, which rejects a JSON string.
                    'arguments': fn['arguments']
                }
            })
    return {'role': 'assistant', 'content': parser.clean(text).strip(), 'tool_calls': calls}


class ResearchPolicy:

    def __init__(self, root):
        self.root = Path(root).resolve()
        self.process = None
        self.checkpoint = None
        saved_path = self.root / 'policy/process.json'
        if saved_path.exists():
            saved = read_json(saved_path)
            attached = AttachedProcess(saved, self.root)
            if attached.poll() is None:
                self.process, self.checkpoint = attached, saved['checkpoint']

    def close(self):
        if self.process is None:
            return
        atomic_json(self.root / 'policy/stop.json', {'at': time.time()})
        try:
            self.process.wait(timeout=180)
        except subprocess.TimeoutExpired as exc:
            # Do not reserve inference GPUs while engine ownership is unresolved.
            raise RuntimeError('Research engine has not released its allocation') from exc
        if self.process.returncode:
            raise RuntimeError('Research engine teardown failed; inspect the actual worker log')
        self.process = self.checkpoint = None

    def complete(self, checkpoint, messages, tools):
        folder = self.root / 'policy'
        folder.mkdir(parents=True, exist_ok=True)
        if self.process is not None and (self.checkpoint != checkpoint or self.process.poll() is not None):
            self.close()
        if self.process is None:
            for name in ('stop.json', 'ready.json', 'stopped.json'):
                (folder / name).unlink(missing_ok=True)
            # Abandon incomplete old requests instead of replaying tool turns.
            for pending in folder.glob('request_*.json'):
                reply = pending.with_name(pending.name.replace('request_', 'response_'))
                if not reply.exists():
                    atomic_json(reply, {'status': 'failed', 'error': 'Previous inference session interrupted'})
            with (folder / 'worker.log').open('ab') as log:
                env = dict(os.environ)
                import swift
                env['PYTHONPATH'] = os.pathsep.join([str(Path(swift.__file__).parents[1]), env.get('PYTHONPATH', '')])
                self.process = subprocess.Popen([
                    sys.executable, '-m', 'swift.dev.recipe.rsi.policy', '--root',
                    str(self.root), '--checkpoint', checkpoint
                ],
                                                stdout=log,
                                                stderr=subprocess.STDOUT,
                                                env=env,
                                                start_new_session=True)
            self.checkpoint = checkpoint
            from twinkle.harness.local import process_identity
            atomic_json(
                folder / 'process.json', {
                    'pid': self.process.pid,
                    'host': socket.gethostname(),
                    'start_ticks': process_identity(self.process.pid)['start_ticks'],
                    'checkpoint': checkpoint
                })
            deadline = time.monotonic() + 2400
            while not (folder / 'ready.json').exists():
                self.check_alive(deadline)
                time.sleep(1)
            if read_json(folder / 'ready.json')['checkpoint'] != checkpoint:
                raise RuntimeError('Research engine loaded the wrong checkpoint')
        ident = uuid.uuid4().hex
        request = folder / ('request_' + ident + '.json')
        response = folder / ('response_' + ident + '.json')
        atomic_json(request, {'messages': messages, 'tools': tools})
        deadline = time.monotonic() + 1800
        while not response.exists():
            self.check_alive(deadline)
            time.sleep(.2)
        result = read_json(response)
        if result.get('status') != 'succeeded':
            raise RuntimeError(result.get('error', 'Research inference failed'))
        return result

    def check_alive(self, deadline):
        if self.process.poll() is not None:
            raise RuntimeError('Research engine exited; inspect its worker log')
        if time.monotonic() > deadline:
            raise TimeoutError('Research engine timed out')


def serve(root, checkpoint):
    import os
    root = Path(root)
    folder = root / 'policy'
    config = read_json(root / 'config.json')['inference']
    # Card pinning must happen before vllm reads the CUDA device list.
    if config.get('cuda_visible_devices') is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(config['cuda_visible_devices'])
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    engine = {k: v for k, v in config.items() if k not in _CONTROL_KEYS}
    # Template rendering options for the decision calls, e.g. Qwen3's enable_thinking:
    # a thinking pass spends the output budget before the tool call and small models
    # reach the call with nothing left to put in its arguments.
    options = dict(config.get('template_options') or {})
    llm = LLM(model=checkpoint, **engine)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    max_output_tokens = int(config.get('max_output_tokens', 16384))
    budget = int(engine.get('max_model_len', 32768)) - max_output_tokens
    sampling = SamplingParams(
        max_tokens=max_output_tokens,
        temperature=float(config.get('temperature', .6)),
        top_p=float(config.get('top_p', .95)),
        top_k=int(config.get('top_k', 20)),
        stop=['<|im_end|>'],
        include_stop_str_in_output=True)
    atomic_json(folder / 'ready.json', {'checkpoint': checkpoint, 'at': time.time()})
    while not (folder / 'stop.json').exists():
        pending = [
            p for p in sorted(folder.glob('request_*.json'))
            if not p.with_name(p.name.replace('request_', 'response_')).exists()
        ]
        for path in pending:
            request = read_json(path)
            started = time.monotonic()
            try:
                request['messages'] = fit_messages(request['messages'], request['tools'], tokenizer, budget, options)
                ids = _prompt_ids(tokenizer, request['messages'], request['tools'], options)
                seq = llm.generate([{'prompt_token_ids': ids}], sampling)[0].outputs[0]
                result = {
                    'status': 'succeeded',
                    'checkpoint': checkpoint,
                    'message': parse_response(seq.text or '', seq.stop_reason),
                    'usage': {
                        'input_tokens': len(ids),
                        'output_tokens': len(seq.token_ids or []),
                        'seconds': time.monotonic() - started
                    }
                }
            except Exception as exc:
                result = {'status': 'failed', 'error': f'{type(exc).__name__}: {exc}'}
            atomic_json(path.with_name(path.name.replace('request_', 'response_')), result)
        time.sleep(.2)
    atomic_json(folder / 'stopped.json', {'checkpoint': checkpoint, 'at': time.time()})


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--checkpoint', required=True)
    args = parser.parse_args()
    serve(args.root, args.checkpoint)
