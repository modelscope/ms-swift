# Copyright (c) ModelScope Contributors. All rights reserved.
"""Two mutually-exclusive audio ``input_features`` collate contracts, told apart by the mask field:
``feature_attention_mask`` (Qwen2.5-Omni / Qwen-audio) keeps per-row [N, freq, time] features with a
plain dim-0 concat; ``input_features_mask`` (gemma4) uses the channels-last reshape folded into dim 0."""

import torch

from swift.dev.processor import InputProcessor


def _collate(rows):
    return InputProcessor(framework='transformers').collate_fn([dict(r) for r in rows])[0]


def test_qwen_audio_contract_keeps_batched_layout():
    """feature_attention_mask present -> per-row [N, freq, time] survives un-squeezed, plain dim-0 concat."""
    freq, time = 8, 16
    f0 = torch.arange(1 * freq * time, dtype=torch.float32).reshape(1, freq, time)
    f1 = torch.full((1, freq, time), -1.0)
    rows = [
        {
            'input_features': f0.clone(),
            'feature_attention_mask': torch.ones(1, time, dtype=torch.long)
        },
        {
            'input_features': f1.clone(),
            'feature_attention_mask': torch.ones(1, time, dtype=torch.long)
        },
    ]
    collated = _collate(rows)
    feats = collated['input_features']
    mask = collated['feature_attention_mask']
    # get_audio_features wants [batch, freq, time] + [batch, time] -- NOT the channels-last fold.
    assert feats.shape == (2, freq, time), tuple(feats.shape)
    assert mask.shape == (2, time), tuple(mask.shape)
    # Values preserved exactly (no reshape / no leading-dim squeeze).
    assert torch.equal(feats[0], f0[0])
    assert torch.equal(feats[1], f1[0])


def test_qwen_audio_contract_keeps_multi_audio_leading_dim():
    """A row with N>1 audios keeps its [N, freq, time]; the gemma4 2-D assert must not fire on it."""
    n, freq, time = 3, 8, 16
    feats_in = torch.randn(n, freq, time)
    rows = [
        {
            'input_features': feats_in.clone(),
            'feature_attention_mask': torch.ones(n, time, dtype=torch.long)
        },
        {
            'input_features': torch.zeros(1, freq, time),
            'feature_attention_mask': torch.ones(1, time, dtype=torch.long)
        },
    ]
    collated = _collate(rows)
    # dim-0 concat: 3 audios + 1 audio.
    assert collated['input_features'].shape == (n + 1, freq, time), tuple(collated['input_features'].shape)
    assert collated['feature_attention_mask'].shape == (n + 1, time)
    assert torch.equal(collated['input_features'][:n], feats_in)


def test_gemma4_channels_last_contract_preserved():
    """input_features_mask present -> the original channels-last reshape stays byte-identical."""
    p0, p1 = 6, 4
    f0 = torch.arange(p0 * p1, dtype=torch.float32).reshape(p0, p1)
    f1 = torch.full((p0, p1), -2.0)
    rows = [
        {
            'input_features': f0.clone(),
            'input_features_mask': torch.ones(p0, dtype=torch.long)
        },
        {
            'input_features': f1.clone(),
            'input_features_mask': torch.ones(p0, dtype=torch.long)
        },
    ]
    collated = _collate(rows)
    feats = collated['input_features']
    mask = collated['input_features_mask']
    # 2-D per-sample -> trailing singleton, batch folded into dim 0.
    assert feats.shape == (2 * p0, p1, 1), tuple(feats.shape)
    assert mask.shape == (2 * p0, p1), tuple(mask.shape)
    assert torch.equal(feats[:p0, :, 0], f0)
    assert torch.equal(feats[p0:, :, 0], f1)
    assert torch.equal(mask, torch.ones(2 * p0, p1, dtype=torch.long))
