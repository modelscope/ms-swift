# Copyright (c) ModelScope Contributors. All rights reserved.
"""F01 (S02-1): the four inlined-prompt-opener families render the assistant opener exactly once.

The v5 fix moved the opener out of ``prompt`` into a single owner, ``response_opener``, which the
base renders once per assistant turn (``template/base.py`` ~2411). A prompt that ALSO ends with the
opener would render it twice. This guards the opener-count contract at token level for the family
whose representative tokenizer loads in this environment (glm_edge_v).

The other three families are registered ENVIRONMENT blockers this round (measured, see
results/H/f_template_data/VERDICT.md): their representative processors cannot load under
transformers 5.16.1 / Python 3.12 (deepseek_vl2, deepseek_janus_pro) or the hub record is gone with
an empty cache (sail_vl2). They are skipped with the measured reason -- a skip is not a pass.

The glm_edge_v literal ``\\n`` token divergence from the official jinja is a SEPARATE, already
registered product defect (h01_fix_parity/VERDICT.md:109, x5 fd=1); it is pinned here as a strict
xfail citing that registration, not re-discovered.
"""

import pytest

from swift.dev.template import INFER
from tests.v5.component.processor.test_chat_template_parity import (
    _CaseSkip,
    _render_official,
    _setup_template,
)

MSG = [{"role": "user", "content": "hi"}]

OPENERS = {
    "deepseek_vl2": "Assistant:",
    "deepseek_janus_pro": "Assistant:",
    "glm_edge_v": "<|assistant|>",
    "sail_vl2": "<|im_start|>assistant",
}

# Measured environment blockers (full evidence in VERDICT.md). Static reasons keep the PR tier off
# the network / remote-code git fetch that attempting these representatives would trigger.
BLOCKED = {
    "deepseek_vl2": "ENV: transformers 5.16.1 removed is_flash_attn_2_available; DeepSeek-VL2 remote "
    "siglip_vit.py:15 imports it (processor load fails, load_model=False)",
    "deepseek_janus_pro": "ENV: Python 3.12 dataclass mutable default 'params' in Janus VisionConfig "
    "(modeling_vlm.py:73) via transformers 5.x PretrainedConfig.__init_subclass__",
    "sail_vl2": "ENV: modelscope 404 record-not-found for SAIL-VL2-2B and all siblings; cached snapshot empty",
}


@pytest.mark.parametrize("tpl", ["deepseek_vl2", "deepseek_janus_pro", "glm_edge_v", "sail_vl2"])
def test_opener_appears_exactly_once(tpl):
    if tpl in BLOCKED:
        pytest.skip(BLOCKED[tpl])
    dev, tokenizer, renderer, skip = _setup_template(tpl)
    if skip is not None:
        pytest.skip(skip)
    encoded = dev.encode({"messages": MSG}, intent=INFER)
    decoded = tokenizer.decode(list(encoded["input_ids"]))
    assert decoded.count(OPENERS[tpl]) == 1, f"{tpl}: opener {OPENERS[tpl]!r} not rendered exactly once"


@pytest.mark.xfail(
    reason="registered product defect: glm_edge_v emits literal '\\n' (backslash-n) where the official "
    "jinja uses real newlines; h01_fix_parity/VERDICT.md:109 (x5, fd=1). Strict so a fix XPASSes "
    "and prompts updating the registration.",
    strict=True,
)
def test_glm_edge_v_token_parity_is_registered_defect():
    dev, tokenizer, renderer, skip = _setup_template("glm_edge_v")
    assert skip is None, f"glm_edge_v representative unexpectedly unavailable: {skip}"
    encoded = dev.encode({"messages": MSG}, intent=INFER)
    reference, _ = _render_official(renderer, MSG, True, False)
    assert list(encoded["input_ids"]) == reference
