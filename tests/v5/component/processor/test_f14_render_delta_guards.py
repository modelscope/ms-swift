# Copyright (c) ModelScope Contributors. All rights reserved.
"""F14 (gap_20261129) — 17-F-1 (U5:20), 17-F-2 (U5b:14), 20-F-1 (U5b:15), PR tier.

17-F-1  ``Template._rendered_messages`` folds every leading system block into ONE head message
        before the left-truncation span recovery. Two systems + user + assistant, max_length=48,
        truncation_strategy='left' -> ``ids == full_ids[-48:]`` AND the projected messages carry a
        single folded system head (the turn after the folded systems is not mis-placed).
17-F-2  ``Template.render_delta`` refuses an appended system message after the first turn
        (``ValueError`` 'cannot append a system message'); with an EMPTY history the guard does not
        fire (a new conversation may open on a system head).
20-F-1  qwen3_5 + enable_thinking: the ``\\n`` + ``\\n\\n`` BPE seam means the official before/after
        renders are NOT token-prefix-extensional; ``render_delta`` re-tokenizes the bridge TEXT so
        ``delta == tokenizer.encode(after_text[len(before_text):])`` (NOT the token-space slice).

Oracle: the untruncated render's tail slice (17-F-1), the guard's conditional contract (17-F-2),
and the official jinja TEXT + independent tokenizer encode (20-F-1) — not another product path.
CPU-only (real cached tokenizers via TinyModel.tokenizer_dir; no weights). Unmarked L1.
"""
import os
import time

import pytest

from tests.v5.tiny import TinyModel


def _qwen25():
    from swift.dev.builder import build_template
    from swift.dev.config import TemplateConfig
    from swift.model import get_model_processor
    _, proc = get_model_processor(
        TinyModel.tokenizer_dir('Qwen/Qwen2.5-0.5B-Instruct'), model_type='qwen2', load_model=False)
    return build_template, TemplateConfig, proc


# --- 17-F-1 -------------------------------------------------------------------------------------

_TWO_SYSTEM_ROW = {'messages': [
    {'role': 'system', 'content': 'You are a careful math tutor. Always show the final answer plainly.'},
    {'role': 'system', 'content': 'Answer in English. Be brief but complete.'},
    {'role': 'user', 'content': 'What is 2+2?'},
    {'role': 'assistant', 'content': 'It is 4.'},
]}


def test_17f1_left_truncation_folds_system_head_and_keeps_the_tail():
    from swift.dev.template import TRAIN
    build_template, TemplateConfig, proc = _qwen25()
    trunc = build_template(TemplateConfig(template='qwen2_5', max_length=48, truncation_strategy='left'), proc)
    full = build_template(TemplateConfig(template='qwen2_5', max_length=None), proc)
    full_ids = list(full.encode(_TWO_SYSTEM_ROW, intent=TRAIN)['input_ids'])
    assert len(full_ids) > 48, 'fixture must exceed max_length so truncation actually slices'
    enc = trunc.encode(_TWO_SYSTEM_ROW, intent=TRAIN)
    assert list(enc['input_ids']) == full_ids[-48:]
    # the fix's discriminant: the two leading systems fold into ONE head, and the user/assistant
    # turns that follow are retained intact (pre-fix span recovery mis-places them).
    roles = [m['role'] for m in enc['messages']]
    assert roles == ['system', 'user', 'assistant'], roles
    assert enc['messages'][-1]['content'] == 'It is 4.'
    assert enc['messages'][-2]['content'] == 'What is 2+2?'


def test_17f1_reverse_raw_unfolded_spans_misplace_the_system_head(monkeypatch, capsys):
    """Single-point reverse: re-impose the pre-fix RAW (unfolded) message list in
    ``_rendered_messages``; the span recovery then keeps a spurious second system head. The marker
    is emitted from INSIDE the patched function and is runtime-only (pid + time_ns)."""
    from swift.dev.template import TRAIN
    from swift.dev.template.base import Template, TemplateInputs
    build_template, TemplateConfig, proc = _qwen25()
    trunc = build_template(TemplateConfig(template='qwen2_5', max_length=48, truncation_strategy='left'), proc)

    def _raw(self, source):
        print(f'F14_17F1_REV_MARKER pid={os.getpid()} ns={time.time_ns()}', flush=True)
        chosen = source.chosen if isinstance(source, TemplateInputs) else TemplateInputs.from_dict(dict(source)).chosen
        systems = [{'role': 'system', 'content': s} for s in (chosen.system.split('\n\n') if chosen.system else [])]
        return systems + list(chosen.messages)  # pre-fix: leading systems NOT folded

    monkeypatch.setattr(Template, '_rendered_messages', _raw)
    enc = trunc.encode(_TWO_SYSTEM_ROW, intent=TRAIN)
    captured = capsys.readouterr()
    assert 'F14_17F1_REV_MARKER' in captured.out
    roles = [m['role'] for m in enc['messages']]
    assert roles != ['system', 'user', 'assistant'], 'pre-fix must mis-place the system head'
    assert roles.count('system') == 2, roles  # the spurious unfolded second head
    monkeypatch.undo()
    restored = trunc.encode(_TWO_SYSTEM_ROW, intent=TRAIN)
    assert [m['role'] for m in restored['messages']] == ['system', 'user', 'assistant']


# --- 17-F-2 -------------------------------------------------------------------------------------

def test_17f2_render_delta_refuses_an_appended_system_message():
    build_template, TemplateConfig, proc = _qwen25()
    dev = build_template(TemplateConfig(template='qwen2_5', max_length=None), proc)
    prompt = [{'role': 'system', 'content': 'Be concise.'}, {'role': 'user', 'content': 'What is 2+2?'}]
    with pytest.raises(ValueError, match='cannot append a system message'):
        dev.render_delta(prompt, [{'role': 'system', 'content': 'x'}],
                         gen_prompt_before=True, gen_prompt_after=False)


def test_17f2_empty_history_may_open_on_a_system_head():
    """Contrast (the guard is conditional on a NON-EMPTY history): with messages_before=[] the
    system-append guard does not fire. Using the template's own default system keeps the empty
    before-render monotonic with the appended [system, user] head, so the call completes."""
    build_template, TemplateConfig, proc = _qwen25()
    dev = build_template(TemplateConfig(template='qwen2_5', max_length=None), proc)
    default_system = dev.template_meta.default_system
    delta = dev.render_delta(
        [], [{'role': 'system', 'content': default_system}, {'role': 'user', 'content': 'hi'}],
        gen_prompt_before=False, gen_prompt_after=False)
    assert isinstance(delta, list) and len(delta) > 0


# --- 20-F-1 -------------------------------------------------------------------------------------

def test_20f1_qwen3_5_seam_retokenizes_the_bridge_text():
    from swift.dev.builder import build_template
    from swift.dev.config import TemplateConfig
    from swift.model import get_model_processor
    _, proc = get_model_processor(TinyModel.tokenizer_dir('Qwen/Qwen3.5-0.8B'), model_type='qwen3_5', load_model=False)
    dev = build_template(TemplateConfig(template='qwen3_5', max_length=None, enable_thinking=True), proc)
    renderer = proc if hasattr(proc, 'apply_chat_template') else proc.tokenizer
    tok = renderer if hasattr(renderer, 'encode') else renderer.tokenizer
    history = [{'role': 'user', 'content': 'What is 2+2?'}]
    appended = [{'role': 'assistant', 'reasoning_content': '', 'content': '4'}]
    before_text = renderer.apply_chat_template(
        list(history), tokenize=False, add_generation_prompt=True, enable_thinking=True)
    after_text = renderer.apply_chat_template(
        history + appended, tokenize=False, add_generation_prompt=False, enable_thinking=True)
    # preconditions: the seam is real (before ends on the think opener; after extends it; the
    # official ids are NOT a token-prefix extension because of the \n + \n\n BPE merge).
    assert before_text.endswith('\n')
    assert after_text.startswith(before_text)
    before_ids = list(tok.encode(before_text, add_special_tokens=False))
    after_ids = list(tok.encode(after_text, add_special_tokens=False))
    assert after_ids[:len(before_ids)] != before_ids, 'fixture must exercise a non-prefix BPE seam'

    delta = list(dev.render_delta(list(history), [dict(m) for m in appended],
                                  gen_prompt_before=True, gen_prompt_after=False))
    suffix_ids = list(tok.encode(after_text[len(before_text):], add_special_tokens=False))
    assert delta == suffix_ids, 'delta must be the re-tokenized bridge TEXT'
    # the discriminant: it is NOT the naive token-space slice (which would merge across the seam).
    assert delta != after_ids[len(before_ids):]
