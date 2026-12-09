# Copyright (c) ModelScope Contributors. All rights reserved.
"""The opener has ONE owner, ``response_opener``; a family that also inlines it into its prompt renders it twice."""
import pytest

import swift.dev.template.families  # noqa: F401 -- importing the package registers every family
from swift.dev.template.register import TEMPLATE_MAPPING

#: family -> the opener ``response_opener`` owns
INLINED_OPENER_FAMILIES = {
    'deepseek_vl2': ['<|Assistant|>:'],
    'deepseek_janus_pro': ['<|Assistant|>:'],
    'glm_edge_v': ['<|assistant|>\n'],  # a real newline, the official jinja's spelling
    'sail_vl2': ['<|im_start|>assistant\n'],
}


@pytest.mark.parametrize(('family', 'opener'), sorted(INLINED_OPENER_FAMILIES.items()))
def test_inlined_prompt_opener_families_render_one_opener(family, opener):
    """The opener must live only in ``response_opener``, never also in the prompt (rendered twice per turn)."""
    meta = TEMPLATE_MAPPING[family]
    assert meta.response_opener == opener
    assert meta.prompt, 'the prompt must still carry the user-turn scaffolding'
    for part in meta.prompt:
        for own in opener:
            assert own not in part, (family, part)
        # the other families' openers must not have leaked in either
        for foreign in [o for own in INLINED_OPENER_FAMILIES.values() for o in own if o not in opener]:
            assert foreign not in part, (family, part)
