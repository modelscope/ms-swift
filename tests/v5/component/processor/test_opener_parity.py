# Copyright (c) ModelScope Contributors. All rights reserved.
"""The inlined-prompt-opener families render the assistant opener exactly once: it is owned by
``response_opener``, so a prompt that also ends with the opener would render it twice."""

import pytest

from swift.dev.template import INFER
from tests.v5.component.processor.test_chat_template_parity import _CaseSkip, _render_official, _setup_template

MSG = [{'role': 'user', 'content': 'hi'}]

# deepseek_vl2, deepseek_janus_pro and sail_vl2 stay out of the PR matrix until their
# registered transformers/ModelScope environment blockers are resolved.
OPENERS = {
    'glm_edge_v': '<|assistant|>',
}


@pytest.mark.parametrize('tpl', list(OPENERS))
def test_opener_appears_exactly_once(tpl):
    dev, tokenizer, renderer, skip = _setup_template(tpl)
    if skip is not None:
        pytest.skip(skip)
    encoded = dev.encode({'messages': MSG}, intent=INFER)
    decoded = tokenizer.decode(list(encoded['input_ids']))
    assert decoded.count(OPENERS[tpl]) == 1, f'{tpl}: opener {OPENERS[tpl]!r} not rendered exactly once'


def test_glm_edge_v_tokens_match_the_official_jinja():
    dev, tokenizer, renderer, skip = _setup_template('glm_edge_v')
    assert skip is None, f'glm_edge_v representative unexpectedly unavailable: {skip}'
    encoded = dev.encode({'messages': MSG}, intent=INFER)
    reference, _ = _render_official(renderer, MSG, True, False)
    assert list(encoded['input_ids']) == reference
