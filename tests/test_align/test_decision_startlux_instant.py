# Copyright (c) ModelScope Contributors. All rights reserved.
"""Test the released 9B Instant checkpoint with STARTLUX_INSTANT_MODEL_DIR set."""

import os
import pytest
import torch
from PIL import Image


@pytest.mark.parametrize('attn_impl', ['eager', 'sdpa', 'flash_attention_2'])
def test_startlux_instant_batch_and_packing(attn_impl):
    model_dir = os.getenv('STARTLUX_INSTANT_MODEL_DIR')
    if not model_dir or not torch.cuda.is_available():
        pytest.skip('Set STARTLUX_INSTANT_MODEL_DIR and run on CUDA.')
    if attn_impl == 'flash_attention_2':
        pytest.importorskip('flash_attn')
        pytest.importorskip('fla')

    from swift.dataset.preprocessor.decision import StartLuxPreprocessor
    from swift.model import get_model_processor
    from swift.template import get_template

    model, processor = get_model_processor(
        model_dir, model_type='startlux_instant', torch_dtype=torch.bfloat16, device_map='cuda:0', attn_impl=attn_impl)
    model.eval()
    text = {
        'state': 'The customer was billed twice.',
        'questions': {
            'duplicate': {
                'type': 'noul',
                'instructions': 'Was the customer billed twice?'
            }
        },
        'answers': {
            'duplicate': True
        },
    }
    image = {
        'state': 'The attached image shows the color of the item.',
        'images': [Image.new('RGB', (56, 56), 'red')],
        'questions': {
            'color': {
                'type': 'choice',
                'instructions': 'What color is the item?',
                'criteria': {
                    'red': 'Red',
                    'green': 'Green',
                    'blue': 'Blue',
                },
            },
        },
        'answers': {
            'color': 'red'
        },
    }
    preprocessor = StartLuxPreprocessor()
    records = [preprocessor.preprocess(record)[0] for record in (text, image)]
    template = get_template(processor, max_length=2048, remove_unused_columns=False)
    template.model = model
    template.set_mode('train')
    template.register_post_encode_hook([model])

    @torch.inference_mode()
    def score(batch, *, packing=False):
        encoded = [template.encode(record, return_length=packing) for record in batch]
        inputs = template.data_collator([encoded] if packing else encoded)
        scores = model(**inputs)
        return [row[mask].cpu() for row, mask in zip(scores.logits, scores.option_mask)]

    expected = [score([record])[0] for record in records]
    batched = score(records)
    assert len(batched) == len(records)
    for actual, target in zip(batched, expected):
        # Compare the option probabilities, allowing BF16 kernel rounding differences.
        torch.testing.assert_close(actual.softmax(-1), target.softmax(-1), rtol=0, atol=0.015)

    if attn_impl == 'flash_attention_2':
        template.padding_free = True
        template.packing = True
        packed = score(records, packing=True)
        assert len(packed) == len(records)
        for actual, target in zip(packed, expected):
            torch.testing.assert_close(actual.softmax(-1), target.softmax(-1), rtol=0, atol=0.015)
