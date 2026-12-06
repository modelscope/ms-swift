# Copyright (c) ModelScope Contributors. All rights reserved.
"""step3_vl text-only INFER: no pixel_values, the assistant opener appears exactly once, and the
token ids equal the official chat jinja's."""

import pytest

from swift.dev.template import INFER
from tests.v5.component.processor.test_chat_template_parity import (
    _render_official,
    _setup_template,
)

MSG = [{"role": "user", "content": "hi"}]
OPENER = "<|im_start|>assistant"


def test_step3_vl_text_only_render():
    dev, tokenizer, renderer, skip = _setup_template("step3_vl")
    if skip is not None:
        pytest.skip(skip)
    encoded = dev.encode({"messages": MSG}, intent=INFER)
    ids = list(encoded["input_ids"])
    decoded = tokenizer.decode(ids)

    assert "pixel_values" not in encoded, "text-only sample must not carry pixel_values"
    assert decoded.count(OPENER) == 1, "assistant opener must appear exactly once"
    # step3_vl force-thinks: the generation prompt opens the assistant turn then adds the thinking
    # prefix, so the opener is the FINAL turn marker, not necessarily the literal last character.
    assert decoded.split("<|im_end|>")[-1].lstrip("\n").startswith(OPENER)

    reference, _ = _render_official(renderer, MSG, True, False)
    assert ids == reference, "step3_vl text-only ids diverged from the official jinja"
