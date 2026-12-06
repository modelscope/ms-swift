# Copyright (c) ModelScope Contributors. All rights reserved.
"""Closing a stream mid-generation must abort and JOIN the worker before releasing the generate
lock, leaving the engine reusable and uncorrupted."""
import pytest

pytestmark = [pytest.mark.slow, pytest.mark.accel(1)]


def _engine(model_path):
    import torch
    from twinkle.sampler.transformers_sampler.transformers_engine import TransformersEngine

    return TransformersEngine(model_id=model_path, dtype=torch.float32)


def _prompt_ids(model_path):
    from swift.dev.builder import build_template
    from swift.dev.config import TemplateConfig
    from swift.model import get_model_processor

    _, proc = get_model_processor(model_path, model_type='qwen2', load_model=False)
    template = build_template(TemplateConfig(template='qwen2_5', max_length=256), proc)
    return list(template.encode({'messages': [{'role': 'user', 'content': 'Say hello.'}]})['input_ids'])


def _stream_workers_alive():
    import threading

    return [t for t in threading.enumerate() if t.name == 'TransformersEngine-stream' and t.is_alive()]


def _hf_greedy(model_path, prompt_ids, max_new_tokens):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.float32)
    model.eval()
    tok = AutoTokenizer.from_pretrained(model_path)
    ids = torch.tensor([prompt_ids], dtype=torch.long)
    with torch.inference_mode():
        out = model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id or tok.eos_token_id)
    tokens = out[0, ids.shape[-1]:].tolist()
    del model
    return tokens


def _close_mid_stream(engine, prompt_ids, max_new_tokens):
    """Consume one delta, then close the stream early (the abandoned-consumer path).

    EOS stopping is disabled for the call so generation is guaranteed to still be running at
    close time; the engine tokenizer is restored right after.
    """
    import asyncio

    from twinkle.data_format.sampling import SamplingParams

    async def _run():
        gen = engine.generate_stream(prompt_ids, SamplingParams(max_tokens=max_new_tokens, temperature=0.0))
        first = None
        async for delta, reason in gen:
            if delta:
                first = delta
                break
        await gen.aclose()
        return first

    eos = engine.tokenizer.eos_token_id
    engine.tokenizer.eos_token_id = None
    try:
        return asyncio.run(_run())
    finally:
        engine.tokenizer.eos_token_id = eos


def test_midclose_joins_worker_and_engine_still_generates(tiny_qwen2_5):
    import asyncio

    from twinkle.data_format.sampling import SamplingParams

    engine = _engine(tiny_qwen2_5)
    try:
        prompt_ids = _prompt_ids(tiny_qwen2_5)
        first = _close_mid_stream(engine, prompt_ids, max_new_tokens=256)
        assert first, 'stream produced no delta before close'
        assert not _stream_workers_alive(), \
            'aborted stream worker outlived aclose() -- generate still runs after lock release'

        # The engine is reusable: greedy batch generate equals the independent plain-HF oracle.
        resp = engine.generate_batch([prompt_ids], SamplingParams(max_tokens=12, temperature=0.0),
                                     logprobs=False)
        got = [int(t) for t in resp[0].sequences[0].tokens]
        oracle = _hf_greedy(tiny_qwen2_5, prompt_ids, 12)
        assert got == oracle, f'post-close generate diverges from plain-HF greedy: {got} vs {oracle}'
        assert not _stream_workers_alive()
    finally:
        asyncio.run(engine.shutdown())


def _force_text_token(engine, word=' hello'):
    """Make greedy decoding emit printable text every step, so the stream's FIRST delta is non-empty.

    TextStreamer only emits up to the last SPACE, so the forced word must carry a leading space
    (' hello', not 'hello') or every delta stays empty and the consumer never breaks early. The
    readout must be REPLACED, not edited in place: the fixture ties word embeddings, so a fresh
    untied Linear (zero weight, constant bias) wins argmax for any hidden state without touching
    the input embedding.
    """
    import torch

    ids = engine.tokenizer.encode(word, add_special_tokens=False)
    assert ids, f'{word!r} must tokenize to at least one token'
    old = engine.model.get_output_embeddings()
    head = torch.nn.Linear(old.in_features, old.out_features, bias=True,
                           device=old.weight.device, dtype=old.weight.dtype)
    with torch.no_grad():
        head.weight.zero_()
        head.bias.fill_(-1e4)
        head.bias[ids[0]] = 1e4
    engine.model.set_output_embeddings(head)


def test_reverse_no_abort_join_leaves_worker_running(tiny_qwen2_5, monkeypatch):
    """Reverse control: strip ``aborted.set()`` + ``thread.join()`` from the finally
    (test-boundary source re-exec). The abandoned worker must then outlive aclose()."""
    import asyncio
    import inspect
    import textwrap

    from twinkle.sampler.transformers_sampler import transformers_engine as mod
    from twinkle.sampler.transformers_sampler.transformers_engine import TransformersEngine

    src = inspect.getsource(TransformersEngine.generate_stream)
    src = textwrap.dedent(src)
    lines = [ln for ln in src.splitlines()
             if ln.strip() not in ('aborted.set()', 'thread.join()')]
    assert len(lines) < len(src.splitlines()), 'reverse injection must remove the abort+join lines'
    namespace = dict(vars(mod))
    exec(compile('\n'.join(lines), '<reverse_generate_stream>', 'exec'), namespace)
    monkeypatch.setattr(TransformersEngine, 'generate_stream', namespace['generate_stream'])

    engine = _engine(tiny_qwen2_5)
    try:
        _force_text_token(engine)
        prompt_ids = _prompt_ids(tiny_qwen2_5)
        first = _close_mid_stream(engine, prompt_ids, max_new_tokens=512)
        assert first, 'reverse premise failed: no non-empty delta arrived before the stream ended'
        alive = _stream_workers_alive()
        assert alive, 'reverse control failed: without abort+join the worker must still be generating'
        for t in alive:
            t.join(timeout=60)
    finally:
        asyncio.run(engine.shutdown())