# Copyright (c) ModelScope Contributors. All rights reserved.
"""H02 M62/M63 -- two template-family ``_encode`` guards the regression batch left uncovered.

Both changed in ``85663fda6..74a427df2`` and neither had a case (H02_map F4: the files are ms-swift
``swift/dev/template/families/{kwai,stepfun}.py``, NOT twinkle). Each is a pure-CPU encode pass over a
cached processor (no weights, no accelerator, no network): the encode itself is millisecond-level, the
module fixture only loads a tokenizer + image processor.

* M62 ``KeyeVLTemplate._encode`` -- ``splited_tokens = None`` pre-bind. ``_get_new_tokens`` binds
  ``splited_tokens`` as a DEFAULT ARGUMENT, evaluated on every definition including the images-only
  pass; without the pre-bind an images-only row hit ``UnboundLocalError``. Reverse: delete the
  pre-bind line -> the images-only row raises ``UnboundLocalError``.
* M63 ``Step3VLTemplate._encode`` -- ``encoded.update(image_inputs)`` moved INSIDE the images branch.
  It used to sit AFTER the branch (unconditional), so a text-only row referenced an unbound
  ``image_inputs`` -> ``UnboundLocalError``. Reverse: move the update back after the assignments ->
  the text-only row raises ``UnboundLocalError``. (The move also flips dict precedence, but
  ``image_inputs`` only ever carries pixel/patch keys, never input_ids/labels/loss_scale, so the
  collision variant is unreachable without faking ``_encode``'s own dict -- the honest, real-usage
  regression is the text-only unbound name, which is what M63 maps.)

The Keye case calls ``_encode`` at its production boundary (a ``StdTemplateInputs`` whose media tags
are already rendered to vision tokens and whose images are decoded PIL), because the only thing that
needs the uninstalled ``keye_vl_utils`` package is ``replace_tag`` -- upstream of the changed line.
This exercises the real changed code with the real Keye tokenizer + image processor, no stub.
"""
import numpy as np
import pytest
from PIL import Image

KEYE_MODEL = "Kwai-Keye/Keye-VL-8B-Preview"
STEP3_MODEL = "stepfun-ai/Step3-VL-10B-Base"


def _build(template_type, model_id, model_type):
    from swift.dev.builder import build_template
    from swift.dev.builder.template import build_processor_from_ref
    from swift.dev.config import TemplateConfig
    from swift.dev.template.spec import ModelInfo, ModelRef

    proc = build_processor_from_ref(ModelRef(model_id), ModelInfo("float32", "causal_lm", None, model_type, True))
    return build_template(TemplateConfig(template=template_type, max_length=512), proc)


@pytest.fixture(scope="module")
def keye():
    try:
        return _build("keye_vl", KEYE_MODEL, "keye_vl")
    except Exception as e:  # noqa: BLE001 -- a missing cached processor is an artifact hole, not a fail
        pytest.skip(f"KeyeVL processor not available (model/processor download): {e}")


@pytest.fixture(scope="module")
def step3():
    try:
        return _build("step3_vl", STEP3_MODEL, "step3_vl")
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"Step3VL processor not available (model/processor download): {e}")


def test_keye_images_only_encode_binds_splited_tokens(keye):
    """M62: an images-only row (no videos) encodes without UnboundLocalError.

    Kills: the missing ``splited_tokens = None`` pre-bind -- ``_get_new_tokens``'s default argument
    is evaluated on the images-only pass too. Reverse: delete the pre-bind -> UnboundLocalError.
    """
    from swift.dev.template.inputs import StdTemplateInputs

    img = Image.fromarray((np.random.RandomState(0).rand(56, 56, 3) * 255).astype("uint8"))
    # The state _encode sees in production: media tag already rendered to vision tokens, image decoded.
    inputs = StdTemplateInputs(
        messages=[
            {"role": "user", "content": "<|vision_start|><|image_pad|><|vision_end|>What is this?"},
            {"role": "assistant", "content": "Noise."},
        ],
        images=[img],
    )
    encoded = keye._encode(inputs)  # must not raise UnboundLocalError on splited_tokens
    assert "image_grid_thw" in encoded and "pixel_values" in encoded
    # the single <|image_pad|> placeholder expanded to grid.prod()/merge_size**2 image tokens
    grid = encoded["image_grid_thw"][0]
    merge = keye.processor.image_processor.merge_size**2
    expected = int(grid.prod()) // merge
    assert encoded["input_ids"].count(keye.image_token_id) == expected


def test_step3vl_text_only_encode_no_unbound_image_inputs(step3):
    """M63: a text-only row (no images) encodes without referencing unbound ``image_inputs``.

    Kills: ``encoded.update(image_inputs)`` left outside the images branch. Reverse: move the update
    back after the input_ids/labels/loss_scale assignments -> UnboundLocalError on the text-only row.
    """
    row = {"messages": [{"role": "user", "content": "Hello?"}, {"role": "assistant", "content": "Hi."}]}
    encoded = step3.encode(row)  # must not raise UnboundLocalError on image_inputs
    assert encoded["input_ids"] and encoded["labels"]
    assert "pixel_values" not in encoded
