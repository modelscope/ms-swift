# Copyright (c) ModelScope Contributors. All rights reserved.
"""The Qwen3-TTS training forward hands out ``talker_loss`` / ``sub_talker_logits`` /
``sub_talker_labels`` and twinkle's ``qwen3_tts`` loss combines the two mean cross-entropies,
exactly the v4 objective. The sub-talker head i already predicts codebook i+1 inside
``forward_sub_talker_finetune``, so the published labels are the codebook rows shifted by one."""
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

D, TEXT_V, CODEC_V, MEL = 8, 11, 7, 5


class _Out(dict):

    def __getattr__(self, name):
        return self[name]


class _CodePredictor(nn.Module):

    def __init__(self):
        super().__init__()
        self.embeddings = nn.ModuleList([nn.Embedding(CODEC_V, D) for _ in range(16)])

    def get_input_embeddings(self):
        return self.embeddings


class _Talker(nn.Module):

    def __init__(self):
        super().__init__()
        self.text_projection = nn.Linear(D, D)
        self.model = nn.Module()
        self.model.text_embedding = nn.Embedding(TEXT_V, D)
        self.model.codec_embedding = nn.Embedding(CODEC_V, D)
        self.code_predictor = _CodePredictor()
        self.head = nn.Linear(D, CODEC_V)
        self.sub_head = nn.Linear(D, CODEC_V)

    def forward(self, inputs_embeds=None, attention_mask=None, output_hidden_states=False):
        # HF hands out a per-layer tuple for every output kind: hidden_states[0][-1] is the last layer.
        return _Out(logits=self.head(inputs_embeds), hidden_states=((inputs_embeds, ), ))

    def forward_sub_talker_finetune(self, codec_ids, hidden_states):
        # One score per code-predictor layer 1..15 for each codec position.
        return self.sub_head(hidden_states).unsqueeze(1).expand(-1, 15, -1), None


class _VoiceModel(nn.Module):

    def __init__(self):
        super().__init__()
        self.talker = _Talker()
        self.speaker_encoder = nn.Linear(MEL, D)

    def save_pretrained(self, *args, **kwargs):
        raise AssertionError('the loss parity test never saves')


def _inputs():
    torch.manual_seed(7)
    length = 8
    codec_mask = torch.tensor([[False, False, True, True, True, True, True, True]])
    codec_ids = torch.randint(0, CODEC_V, (1, length, 16))
    codec_0_labels = codec_ids[:, :, 0].masked_fill(~codec_mask, -100)
    input_ids = torch.stack([torch.randint(0, TEXT_V, (1, length)), codec_ids[:, :, 0]], dim=-1)
    return dict(
        input_ids=input_ids,
        attention_mask=torch.ones(1, length, dtype=torch.long),
        ref_mels=torch.randn(1, 1, MEL),
        text_embedding_mask=(~codec_mask).unsqueeze(-1).float(),
        codec_embedding_mask=codec_mask.unsqueeze(-1).float(),
        codec_0_labels=codec_0_labels,
        # The trainer counts the supervised positions off ``labels``; the template hands it the
        # codec-0 labels.
        labels=codec_0_labels,
        codec_ids=codec_ids,
        codec_mask=codec_mask,
    )


@pytest.mark.parametrize('weight', [0.3, 1.5])
def test_total_loss_matches_the_mean_cross_entropy_combination(weight):
    from twinkle.loss import Qwen3TTSLoss

    from swift.dev.patch.transformers_qwen3_tts import Qwen3TTSTrainingPatch

    model = Qwen3TTSTrainingPatch()(_VoiceModel())
    inputs = _inputs()
    outputs = model(**inputs)

    # v4: the talker's own mean cross-entropy plus weight * the mean sub-talker cross-entropy.
    logits = outputs['logits']
    codec_0_targets = inputs['codec_0_labels'][:, 1:].reshape(-1)
    talker_mean = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), codec_0_targets)
    rows = inputs['codec_mask']
    sub_logits, _ = model.talker.forward_sub_talker_finetune(
        inputs['codec_ids'][rows], outputs['hidden_states'][0][-1][:, :-1, :][inputs['codec_mask'][:, 1:]])
    sub_mean = F.cross_entropy(
        sub_logits.reshape(-1, sub_logits.shape[-1]), inputs['codec_ids'][rows][:, 1:].reshape(-1))
    expected = talker_mean + weight * sub_mean

    # The published tensors must carry the same alignment the oracle computed by hand.
    torch.testing.assert_close(outputs['talker_loss'], talker_mean)
    torch.testing.assert_close(outputs['sub_talker_logits'], sub_logits)
    torch.testing.assert_close(outputs['sub_talker_labels'], inputs['codec_ids'][rows][:, 1:])

    # The trainer combines them through the registered qwen3_tts loss.
    reduced = Qwen3TTSLoss(sub_talker_loss_weight=weight)(inputs, outputs)
    torch.testing.assert_close(reduced['loss'], expected)
