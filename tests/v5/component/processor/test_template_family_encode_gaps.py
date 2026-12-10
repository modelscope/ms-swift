# Copyright (c) ModelScope Contributors. All rights reserved.
"""KeyeVL._encode must pre-bind ``splited_tokens = None`` (``_get_new_tokens``'s default argument is
evaluated on the images-only pass too); Step3VL._encode must keep ``encoded.update(image_inputs)``
inside the images branch so a text-only row never references an unbound name."""
import numpy as np
import pytest
from PIL import Image

KEYE_MODEL = 'Kwai-Keye/Keye-VL-8B-Preview'
STEP3_MODEL = 'stepfun-ai/Step3-VL-10B-Base'


def _build(template_type, model_id, model_type):
    from swift.dev.builder import build_template
    from swift.dev.builder.template import build_processor_from_ref
    from swift.dev.config import TemplateConfig
    from swift.dev.template.spec import ModelInfo, ModelRef

    proc = build_processor_from_ref(ModelRef(model_id), ModelInfo('float32', 'causal_lm', None, model_type, True))
    return build_template(TemplateConfig(template=template_type, max_length=512), proc)


@pytest.fixture(scope='module')
def keye():
    try:
        return _build('keye_vl', KEYE_MODEL, 'keye_vl')
    except Exception as e:  # noqa: BLE001 -- a missing cached processor is an artifact hole, not a fail
        pytest.skip(f'KeyeVL processor not available (model/processor download): {e}')


@pytest.fixture(scope='module')
def step3():
    try:
        return _build('step3_vl', STEP3_MODEL, 'step3_vl')
    except Exception as e:  # noqa: BLE001
        pytest.skip(f'Step3VL processor not available (model/processor download): {e}')


def test_keye_images_only_encode_binds_splited_tokens(keye):
    """An images-only row (no videos) encodes without UnboundLocalError on ``splited_tokens``."""
    from swift.dev.template.inputs import StdTemplateInputs

    img = Image.fromarray((np.random.RandomState(0).rand(56, 56, 3) * 255).astype('uint8'))
    # The state _encode sees in production: media tag already rendered to vision tokens, image decoded.
    inputs = StdTemplateInputs(
        messages=[
            {
                'role': 'user',
                'content': '<|vision_start|><|image_pad|><|vision_end|>What is this?'
            },
            {
                'role': 'assistant',
                'content': 'Noise.'
            },
        ],
        images=[img],
    )
    encoded = keye._encode(inputs)  # must not raise UnboundLocalError on splited_tokens
    assert 'image_grid_thw' in encoded and 'pixel_values' in encoded
    # the single <|image_pad|> placeholder expanded to grid.prod()/merge_size**2 image tokens
    grid = encoded['image_grid_thw'][0]
    merge = keye.processor.image_processor.merge_size**2
    expected = int(grid.prod()) // merge
    assert encoded['input_ids'].count(keye.image_token_id) == expected


def test_step3vl_text_only_encode_no_unbound_image_inputs(step3):
    """A text-only row (no images) encodes without referencing unbound ``image_inputs``."""
    row = {'messages': [{'role': 'user', 'content': 'Hello?'}, {'role': 'assistant', 'content': 'Hi.'}]}
    encoded = step3.encode(row)  # must not raise UnboundLocalError on image_inputs
    assert encoded['input_ids'] and encoded['labels']
    assert 'pixel_values' not in encoded
