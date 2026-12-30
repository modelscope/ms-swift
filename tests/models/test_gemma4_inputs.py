# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest
import torch

from swift.model.models.gemma import _patch_gemma4_forward


def test_gemma4_inputs_embeds_and_per_layer_inputs():
    pytest.importorskip('transformers', minversion='5.6.2')
    from transformers import Gemma4Config, Gemma4Model, Gemma4TextConfig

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
        vocab_size_per_layer_input=32,
        hidden_size_per_layer_input=4)
    config = Gemma4Config(text_config=text, image_token_id=29, audio_token_id=30, video_token_id=31)
    model = Gemma4Model(config).eval()
    _patch_gemma4_forward(model, processor=None)

    ids = torch.tensor([[1, 2, 3]])
    embeds = model.get_input_embeddings()(ids)
    # A distinct PLE must reach the language model without being recomputed from the token embeddings.
    ple = torch.randn(1, 3, 2, 4, requires_grad=True)
    for per_layer_inputs in (None, ple):
        inputs = dict(inputs_embeds=embeds, per_layer_inputs=per_layer_inputs, use_cache=False)
        # For text only, the native text model also accepts PLE on older Transformers versions.
        expected = model.language_model(**inputs).last_hidden_state
        actual = model(**inputs).last_hidden_state
        torch.testing.assert_close(actual, expected)
        if per_layer_inputs is not None:
            expected_grad = torch.autograd.grad(expected.sum(), ple)
            torch.testing.assert_close(torch.autograd.grad(actual.sum(), ple), expected_grad)

    with pytest.raises(ValueError, match='per_layer_inputs'):
        model(input_ids=ids, per_layer_inputs=ple)
