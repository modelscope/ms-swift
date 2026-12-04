# Copyright (c) ModelScope Contributors. All rights reserved.
"""F03 (S04-1): step3_vl text-only INFER rendering contract.

Oracle: a text-only sample (no image) encodes without raising, carries NO ``pixel_values``, the
assistant opener ``<|im_start|>assistant`` appears exactly once and is the final turn opener, and the
token ids equal the official chat jinja's (independent oracle, rendered separately).

This is the RENDERING contract, distinct from the text-only unbound-name regression a prior chain
already covered: ``encoded.update(image_inputs)`` lives inside ``if images:`` (stepfun.py), so a
text-only pass never touches the unbound ``image_inputs``. Moving that update outside the guard
reproduces the unbound-name failure (measured UnboundLocalError, a NameError subclass) -- the reverse
control in VERDICT.md. The "collision" (KeyError) variant is unreachable: image_inputs only carries
pixel keys, never input_ids/labels.
"""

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
    # prefix ('\\n'), so the opener is the FINAL turn marker (the segment after the last
    # <|im_end|> begins with it), not necessarily the literal last character.
    assert decoded.split("<|im_end|>")[-1].lstrip("\n").startswith(OPENER)

    reference, _ = _render_official(renderer, MSG, True, False)
    assert ids == reference, "step3_vl text-only ids diverged from the official jinja"
