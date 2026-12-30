# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest
import torch

from swift.model.models.gemma import _patch_gemma4_forward


@pytest.fixture
def gemma4_model():
    pytest.importorskip('transformers', minversion='5.13')
    from transformers import Gemma4Config, Gemma4Model, Gemma4TextConfig, Gemma4VisionConfig

    text = Gemma4TextConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        global_head_dim=8,
        layer_types=['sliding_attention', 'full_attention'],
        sliding_window=3,
        use_bidirectional_attention='vision',
        hidden_size_per_layer_input=0)
    vision = Gemma4VisionConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        patch_size=2,
        pooling_kernel_size=2,
        position_embedding_size=16)
    config = Gemma4Config(text_config=text, vision_config=vision, image_token_id=29, video_token_id=30)
    config._attn_implementation = 'sdpa'
    model = Gemma4Model(config).eval()
    _patch_gemma4_forward(model, processor=None)
    return model


def test_gemma4_bidirectional_vision_mask(gemma4_model):
    model = gemma4_model
    # Four image tokens span a three-token window. Only sliding layers allow bidirectional vision attention.
    pixels = torch.rand(1, 16, 12, requires_grad=True)
    inputs = dict(
        input_ids=torch.tensor([[1, 29, 29, 29, 29, 2]]),
        mm_token_type_ids=torch.tensor([[0, 1, 1, 1, 1, 0]]),
        pixel_values=pixels,
        image_position_ids=torch.cartesian_prod(torch.arange(4), torch.arange(4)).unsqueeze(0),
        use_cache=False,
        output_hidden_states=True)
    expected = model.origin_forward(**inputs)
    actual = model(**inputs)
    torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state)
    torch.testing.assert_close(actual.hidden_states, expected.hidden_states)
    if hasattr(expected, 'image_outputs'):
        torch.testing.assert_close(actual.image_outputs.pooler_output, expected.image_outputs.pooler_output)
        # generate() can pre-encode the image and omit the pixels on the first step.
        preencoded = {k: v for k, v in inputs.items() if k not in ('pixel_values', 'image_position_ids')}
        cached = model(**preencoded, mm_encoder_outputs={'image': expected.image_outputs})
        torch.testing.assert_close(cached.last_hidden_state, expected.last_hidden_state)
    expected_grad = torch.autograd.grad(expected.last_hidden_state.sum(), pixels)
    torch.testing.assert_close(torch.autograd.grad(actual.last_hidden_state.sum(), pixels), expected_grad)


def test_gemma4_video_frame_counts(gemma4_model):
    pytest.importorskip('transformers', minversion='5.24')
    from swift.template.templates.gemma import Gemma4Template

    template = Gemma4Template.__new__(Gemma4Template)
    row = dict(
        pixel_values_videos=torch.rand(1, 16, 12),
        video_position_ids=torch.cartesian_prod(torch.arange(4), torch.arange(4)).unsqueeze(0),
        num_frames_per_video=torch.tensor([1]))
    media = template._data_collator_mm_data([row, row])
    torch.testing.assert_close(media['num_frames_per_video'], torch.tensor([1, 1]))
    ids = torch.tensor([[1, 30, 30, 30, 30, 2]] * 2)
    inputs = dict(input_ids=ids, mm_token_type_ids=(ids == 30).long() * 2, use_cache=False, **media)
    expected = gemma4_model.origin_forward(**inputs)
    actual = gemma4_model(**inputs)
    torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state)
