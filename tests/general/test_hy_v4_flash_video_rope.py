# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest
import torch
from types import SimpleNamespace


def test_v4_video_rope_positions_without_weights():
    from swift.template.templates.tencent import HYV4FlashTemplate, HYV4FlashTemplateMeta

    try:
        from transformers.models.hy_v4_flash.modeling_hy_v4_flash import HYV4FlashModel
    except ModuleNotFoundError as exc:
        if exc.name != 'transformers.models.hy_v4_flash':
            raise
        pytest.skip('Requires Transformers with Hy4-flash support (PR #50903).')

    class RopeOnlyModel:
        """Reuse the upstream position methods without instantiating any network layers."""

        get_rope_index = HYV4FlashModel.get_rope_index
        get_vision_position_ids = HYV4FlashModel.get_vision_position_ids
        config = SimpleNamespace(vision_config=SimpleNamespace(spatial_merge_size=2))

    template = HYV4FlashTemplate(None, HYV4FlashTemplateMeta('hy_v4_flash'))
    template.model = SimpleNamespace(model=RopeOnlyModel())

    # Two temporal patches, with a 2x2 grid after spatial merge.
    # Each of the 2 rows has 2 patch tokens plus a newline: 12 video tokens.
    inputs = {
        'input_ids': torch.tensor([[21] + [template.video_token_id] * 12 + [22, 23]]),
        'mm_token_type_ids': torch.tensor([[0] + [2] * 12 + [0, 0]]),
        'video_grid_thw': torch.tensor([[2, 4, 4]]),
        'attention_mask': torch.ones((1, 15), dtype=torch.long),
    }
    actual = template._get_position_ids(inputs)['position_ids']

    # T/H/W use blocks of three. The largest visual position is 6,
    # so the two following text tokens get 7 and 8 on all three RoPE axes.
    expected = torch.tensor([
        list(range(15)),
        [0, 1, 1, 1, 1, 1, 1, 4, 4, 4, 4, 4, 4, 7, 8],
        [0, 1, 1, 1, 2, 2, 2, 4, 4, 4, 5, 5, 5, 7, 8],
        [0, 1, 2, 3, 1, 2, 3, 4, 5, 6, 4, 5, 6, 7, 8],
    ]).unsqueeze(1)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
