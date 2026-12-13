# Copyright (c) ModelScope Contributors. All rights reserved.
"""Render-delta and truncation guards: leading system blocks fold into ONE head before left-truncation
span recovery; render_delta refuses an appended system message on a non-empty history; and at a BPE
seam the delta is the re-tokenized bridge TEXT, not a token-space slice."""
import os
import pytest
import time

from tests.v5.tiny import TinyModel


def _qwen25():
    from swift.dev.builder import build_template
    from swift.dev.config import TemplateConfig
    from swift.model import get_model_processor
    _, proc = get_model_processor(
        TinyModel.tokenizer_dir('Qwen/Qwen2.5-0.5B-Instruct'), model_type='qwen2', load_model=False)
    return build_template, TemplateConfig, proc


# Folded system head under left truncation

_TWO_SYSTEM_ROW = {
    'messages': [
        {
            'role': 'system',
            'content': 'You are a careful math tutor. Always show the final answer plainly.'
        },
        {
            'role': 'system',
            'content': 'Answer in English. Be brief but complete.'
        },
        {
            'role': 'user',
            'content': 'What is 2+2?'
        },
        {
            'role': 'assistant',
            'content': 'It is 4.'
        },
    ]
}


def test_17f1_left_truncation_folds_system_head_and_keeps_the_tail():
    from swift.dev.template import TRAIN
    build_template, TemplateConfig, proc = _qwen25()
    trunc = build_template(TemplateConfig(template='qwen2_5', max_length=48, truncation_strategy='left'), proc)
    full = build_template(TemplateConfig(template='qwen2_5', max_length=None), proc)
    full_ids = list(full.encode(_TWO_SYSTEM_ROW, intent=TRAIN)['input_ids'])
    assert len(full_ids) > 48, 'fixture must exceed max_length so truncation actually slices'
    enc = trunc.encode(_TWO_SYSTEM_ROW, intent=TRAIN)
    assert list(enc['input_ids']) == full_ids[-48:]
    # the two leading systems fold into ONE head, and the user/assistant turns that follow are
    # retained intact.
    roles = [m['role'] for m in enc['messages']]
    assert roles == ['system', 'user', 'assistant'], roles
    assert enc['messages'][-1]['content'] == 'It is 4.'
    assert enc['messages'][-2]['content'] == 'What is 2+2?'


def test_17f1_reverse_raw_unfolded_spans_misplace_the_system_head(monkeypatch, capsys):
    """Reverse control: a RAW (unfolded) message list in ``_rendered_messages`` makes the span
    recovery keep a spurious second system head. The marker is runtime-only (pid + time_ns)."""
    from swift.dev.template import TRAIN
    from swift.dev.template.base import Template, TemplateInputs
    build_template, TemplateConfig, proc = _qwen25()
    trunc = build_template(TemplateConfig(template='qwen2_5', max_length=48, truncation_strategy='left'), proc)

    def _raw(self, source):
        print(f'F14_17F1_REV_MARKER pid={os.getpid()} ns={time.time_ns()}', flush=True)
        chosen = source.chosen if isinstance(source, TemplateInputs) else TemplateInputs.from_dict(dict(source)).chosen
        systems = [{'role': 'system', 'content': s} for s in (chosen.system.split('\n\n') if chosen.system else [])]
        return systems + list(chosen.messages)  # unfolded: leading systems NOT folded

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


# render_delta system-append guard


def test_17f2_render_delta_refuses_an_appended_system_message():
    build_template, TemplateConfig, proc = _qwen25()
    dev = build_template(TemplateConfig(template='qwen2_5', max_length=None), proc)
    prompt = [{'role': 'system', 'content': 'Be concise.'}, {'role': 'user', 'content': 'What is 2+2?'}]
    with pytest.raises(ValueError, match='cannot append a system message'):
        dev.render_delta(prompt, [{'role': 'system', 'content': 'x'}], gen_prompt_before=True, gen_prompt_after=False)


def test_17f2_empty_history_may_open_on_a_system_head():
    """The guard is conditional on a NON-EMPTY history: with messages_before=[] the system-append
    guard does not fire. Using the template's own default system keeps the empty before-render
    monotonic with the appended [system, user] head, so the call completes."""
    build_template, TemplateConfig, proc = _qwen25()
    dev = build_template(TemplateConfig(template='qwen2_5', max_length=None), proc)
    default_system = dev.template_meta.default_system
    delta = dev.render_delta([], [{
        'role': 'system',
        'content': default_system
    }, {
        'role': 'user',
        'content': 'hi'
    }],
                             gen_prompt_before=False,
                             gen_prompt_after=False)
    assert isinstance(delta, list) and len(delta) > 0


# BPE seam re-tokenization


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

    delta = list(
        dev.render_delta(list(history), [dict(m) for m in appended], gen_prompt_before=True, gen_prompt_after=False))
    suffix_ids = list(tok.encode(after_text[len(before_text):], add_special_tokens=False))
    assert delta == suffix_ids, 'delta must be the re-tokenized bridge TEXT'
    # the discriminant: it is NOT the naive token-space slice (which would merge across the seam).
    assert delta != after_ids[len(before_ids):]
