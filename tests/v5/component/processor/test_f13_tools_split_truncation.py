# Copyright (c) ModelScope Contributors. All rights reserved.
"""F13 (gap_20261129) — A2 (U7:12): tools-split left truncation across [qwen2_5, llama3, llama4].

``Template._get_system`` (swift/dev/template/base.py, the ``if tools:`` block): a split-projection
prefix can be the folded system head ALONE (``inputs.messages == []``); the pre-fix code indexed
``inputs.messages[0]`` (IndexError). The fix passes ``user_message=None`` to
``agent_template._format_tools``. R2 (test_system_only_truncation.py) covers the llama side; this
row parameterizes the TRUNCATION path over the three families, merged with R2's contract.

Oracle (independent): the untruncated render of the SAME row — left truncation must keep exactly
its tail ``max_length`` tokens (a slice contract, independent of the span recovery under test),
and labels stay pre-shifted on supervised positions.

Reverse (single point, in-process): monkeypatch ``Template._get_system`` to re-impose the OLD
``inputs.messages[0]`` indexing, emitting a runtime-only marker from INSIDE the patched function;
the span-recovery prefix render then raises IndexError (RED for the pre-fix reason); monkeypatch
restores -> GREEN. The marker token is runtime-only (pid + time_ns): grep-proven 0 hits in both
source trees afterwards.

CPU-only (real cached tokenizers via TinyModel.tokenizer_dir; no weights). Unmarked L1.
"""
import os
import time

import pytest

FAMILIES = {
    'qwen2_5': ('Qwen/Qwen2.5-0.5B-Instruct', 'qwen2'),
    'llama3': ('LLM-Research/Meta-Llama-3-8B-Instruct', None),
    'llama4': ('LLM-Research/Llama-4-Scout-17B-16E', 'llama4'),
}
MAXLEN = 64


def _templates(family):
    from swift.dev.builder import build_template
    from swift.dev.config import TemplateConfig
    from swift.model import get_model_processor
    from tests.v5.tiny import TinyModel

    model_id, model_type = FAMILIES[family]
    _, proc = get_model_processor(TinyModel.tokenizer_dir(model_id), model_type=model_type, load_model=False)
    truncated = build_template(
        TemplateConfig(template=family, max_length=MAXLEN, truncation_strategy='left'), proc)
    full = build_template(TemplateConfig(template=family, max_length=None), proc)
    return truncated, full


def _row():
    system = ('You are a meticulous assistant. ' * 12).strip()
    tools = [{
        'type': 'function',
        'function': {
            'name': 'get_weather',
            'description': 'Get the current weather for a city',
            'parameters': {
                'type': 'object',
                'properties': {'city': {'type': 'string', 'description': 'city name'}},
                'required': ['city'],
            },
        },
    }]
    return {
        'messages': [
            {'role': 'system', 'content': system},
            {'role': 'user', 'content': 'What is 2+2?'},
            {'role': 'assistant', 'content': 'It is 4.'},
        ],
        'tools': tools,
    }


@pytest.mark.parametrize('family', sorted(FAMILIES))
def test_tools_split_left_truncation_keeps_the_tail(family):
    from swift.dev.template import TRAIN

    truncated, full = _templates(family)
    row = _row()
    full_ids = list(full.encode(row, intent=TRAIN)['input_ids'])
    assert len(full_ids) > MAXLEN, 'fixture must exceed max_length so truncation actually slices'
    # pre-fix: IndexError in Template._get_system via the span-recovery re-encode of the
    # system-only head (inputs.messages == [] on the split-projection prefix).
    enc = truncated.encode(row, intent=TRAIN)
    ids = list(enc['input_ids'])
    assert len(ids) <= MAXLEN
    assert ids == full_ids[-MAXLEN:], f'{family}: left truncation must keep the tail of the full render'
    labels = list(enc['labels'])
    supervised = [i for i, v in enumerate(labels) if v != -100]
    assert supervised, f'{family}: truncation must keep some supervised positions'
    for i in supervised[:-1]:
        assert labels[i] == ids[i + 1], f'{family}: label shift broken at {i}'


@pytest.mark.parametrize('family', sorted(FAMILIES))
def test_reverse_old_first_message_index_crashes(family, monkeypatch, capsys):
    """Single-point reverse: re-impose ``inputs.messages[0]`` in _get_system (the pre-fix line).

    The marker is emitted from INSIDE the patched function and is runtime-only (pid + time_ns);
    it never touches either source tree.
    """
    from swift.dev.template import TRAIN
    from swift.dev.template.base import Template

    truncated, _ = _templates(family)
    row = _row()
    original = Template._get_system

    def _old_index(self, inputs):
        if inputs.tools:
            print(f'F13A2_REV_MARKER pid={os.getpid()} ns={time.time_ns()}', flush=True)
            system = inputs.system if inputs.system is not None else self.template_meta.default_system
            first_message = inputs.messages[0]  # pre-fix: IndexError on the system-only prefix
            return self.agent_template._format_tools(inputs.tools, system, first_message)
        return original(self, inputs)

    monkeypatch.setattr(Template, '_get_system', _old_index)
    with pytest.raises(IndexError):
        truncated.encode(row, intent=TRAIN)
    captured = capsys.readouterr()
    assert 'F13A2_REV_MARKER' in captured.out  # the patched function really ran
    # monkeypatch restores here; the green path must work again on the SAME template object.
    monkeypatch.undo()
    enc = truncated.encode(row, intent=TRAIN)
    assert len(enc['input_ids']) <= MAXLEN
