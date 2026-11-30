# Copyright (c) ModelScope Contributors. All rights reserved.
"""S02-1: the response opener has ONE owner, ``response_opener``; no family also inlines it into its prompt.

Checked on the registered ``TemplateMeta`` (no tokenizer needed): the prompt is the user-turn
scaffolding, the opener is appended once per assistant turn by the renderer. A family that spells the
opener in both renders it twice -- the model was trained on one.
"""
import pytest

import swift.dev.template.families  # noqa: F401 -- importing the package registers every family
from swift.dev.template.register import TEMPLATE_MAPPING

#: family -> the opener ``response_opener`` owns
INLINED_OPENER_FAMILIES = {
    'deepseek_vl2': ['<|Assistant|>:'],
    'deepseek_janus_pro': ['<|Assistant|>:'],
    'glm_edge_v': ['<|assistant|>\\n'],  # the family's own spelling: a literal backslash-n
    'sail_vl2': ['<|im_start|>assistant\n'],
}


@pytest.mark.parametrize(('family', 'opener'), sorted(INLINED_OPENER_FAMILIES.items()))
def test_inlined_prompt_opener_families_render_one_opener(family, opener):
    """S02-1: v5 splits the opener out of ``prompt`` into ``response_opener`` (rendered on every turn); these
    four registrations still carried it in the prompt as well.

    Kills: the opener re-inlined into the prompt (rendered twice per turn), or ``response_opener`` dropped
    (the assistant turn opens with nothing). Reverse: append the opener to the last prompt part -> red.
    """
    meta = TEMPLATE_MAPPING[family]
    assert meta.response_opener == opener
    assert meta.prompt, 'the prompt must still carry the user-turn scaffolding'
    for part in meta.prompt:
        for own in opener:
            assert own not in part, (family, part)
        # the other families' openers must not have leaked in either
        for foreign in [o for own in INLINED_OPENER_FAMILIES.values() for o in own if o not in opener]:
            assert foreign not in part, (family, part)
