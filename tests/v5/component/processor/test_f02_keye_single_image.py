# Copyright (c) ModelScope Contributors. All rights reserved.
"""F02 (S03-1): keye_vl / keye_vl_1_5 single-image TRAIN grid-count contract.

Oracle: encoding one real 224x224 PIL image (TRAIN) does not raise, ``image_grid_thw`` is present,
the count of image token 151655 in ``input_ids`` equals ``image_grid_thw[0].prod() // merge_size**2``
(independently recomputed from the grid), and ``labels`` is the same length as ``input_ids``.

ENVIRONMENT BLOCKER this round: ``keye_vl_utils`` is not installed (measured ModuleNotFoundError at
swift/model/models/mllm.py:307 ``from keye_vl_utils import vision_process`` during processor load, and
swift/dev/template/families/kwai.py:31 inside ``replace_tag``). No package install is allowed, so the
case skips with that reason -- a skip is not a pass. The full oracle below runs once the dependency
is present. The representatives are 8B repos, but only the processor/config is loaded (no weights,
load_model=False), so the case is CPU-only when unblocked.
"""

import numpy as np
import pytest

from tests.v5.tiny import TinyModel


@pytest.mark.parametrize("tpl", ["keye_vl", "keye_vl_1_5"])
def test_single_image_train_grid_count(tpl):
    pytest.importorskip(
        "keye_vl_utils",
        reason="ENV: keye_vl_utils absent (ModuleNotFoundError at mllm.py:307 / kwai.py:31); "
        "no install allowed. Registered BLOCKED in VERDICT.md.",
    )
    from PIL import Image

    from swift.dev.builder import build_template
    from swift.dev.config import TemplateConfig
    from swift.dev.template import TRAIN
    from swift.model import get_model_processor
    from tests.v5.component.processor.test_chat_template_parity import REPRESENTATIVES

    model_dir = TinyModel.tokenizer_dir(REPRESENTATIVES[tpl])
    _, processor = get_model_processor(model_dir, load_model=False)
    dev = build_template(TemplateConfig(template=tpl, max_length=4096), processor)

    image = Image.fromarray((np.random.RandomState(0).rand(224, 224, 3) * 255).astype("uint8"))
    sample = {
        "messages": [
            {"role": "user", "content": "<image>What is this?"},
            {"role": "assistant", "content": "A cat."},
        ],
        "images": [image],
    }
    encoded = dev.encode(sample, intent=TRAIN)
    assert "image_grid_thw" in encoded
    input_ids = list(encoded["input_ids"])
    merge_size = processor.image_processor.merge_size
    expected = int(encoded["image_grid_thw"][0].prod()) // merge_size**2
    assert input_ids.count(151655) == expected
    assert len(encoded["labels"]) == len(input_ids)
