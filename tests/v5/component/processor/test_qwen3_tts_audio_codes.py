# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest
import torch
from types import SimpleNamespace

from swift.dev.template.families.qwen import Qwen3TTSTemplate


def _encode(codes, *, online=False):
    template = Qwen3TTSTemplate.__new__(Qwen3TTSTemplate)
    predictor = SimpleNamespace(vocab_size=2048)
    template.config = SimpleNamespace(talker_config=SimpleNamespace(code_predictor_config=predictor))
    template._tokenize = lambda text: [1, 2, 3, 4]
    template._extract_ref_mel = lambda path: torch.zeros(1, 4, 128)
    extra = {'ref_audios': ['ref.wav']}
    if online:
        tokenizer = SimpleNamespace(encode=lambda paths: SimpleNamespace(audio_codes=[codes]))
        template.processor = SimpleNamespace(tts_tokenizer=tokenizer)
    else:
        extra['audio_codes'] = codes
    inputs = SimpleNamespace(messages=[], audios=['target.wav'], extra_kwargs=extra)
    return template._encode(inputs)['tts_audio_codes']


@pytest.mark.parametrize('codes', [
    [],
    [0] * 16,
    [[7], [3]],
    [[0] * 15],
    [[0] * 17],
    [[0] * 16, [1]],
    [[3.9] * 16],
    [[True] * 16],
    [[-1] + [0] * 15],
    [[0] * 15 + [2048]],
])
def test_reject_invalid_audio_codes(codes):
    with pytest.raises(ValueError, match='audio_codes'):
        _encode(codes)


@pytest.mark.parametrize('online', [False, True])
def test_preserve_audio_codes(online):
    codes = torch.arange(32, dtype=torch.int32).reshape(2, 16)
    codes[-1, -1] = 2047
    actual = _encode(codes if online else codes.tolist(), online=online)
    torch.testing.assert_close(actual, codes.long())
