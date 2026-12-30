# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest
import torch
from types import SimpleNamespace

from swift.dev.template.families.qwen import Qwen3TTSTemplate


def _encode(codes, *, online=False, num_code_groups=16):
    template = Qwen3TTSTemplate.__new__(Qwen3TTSTemplate)
    talker = SimpleNamespace(
        num_code_groups=num_code_groups,
        code_predictor_config=SimpleNamespace(vocab_size=2048),
        codec_nothink_id=0,
        codec_think_bos_id=1,
        codec_think_eos_id=2,
        codec_pad_id=3,
        codec_bos_id=4,
        codec_eos_token_id=5)
    template.config = SimpleNamespace(talker_config=talker, tts_pad_token_id=0, tts_bos_token_id=1, tts_eos_token_id=2)
    template.model_meta = SimpleNamespace(is_multimodal=True)
    template.init_env_args()
    template._tokenize = lambda text: [1, 2, 3, 4]
    template._extract_ref_mel = lambda path: torch.zeros(1, 4, 128)
    extra = {'ref_audios': ['ref.wav']}
    if online:
        tokenizer = SimpleNamespace(encode=lambda paths: SimpleNamespace(audio_codes=[codes]))
        template.processor = SimpleNamespace(tts_tokenizer=tokenizer)
    else:
        extra['audio_codes'] = codes
    inputs = SimpleNamespace(messages=[], audios=['target.wav'], extra_kwargs=extra)
    row = template._encode(inputs)
    batch = template.data_collator([row])
    return batch['codec_ids'][batch['codec_mask']]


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


def test_reject_audio_codes_with_wrong_configured_width():
    with pytest.raises(ValueError, match=r'audio_codes.*\[frames, 4\]'):
        _encode([[0] * 16], num_code_groups=4)


@pytest.mark.parametrize('num_code_groups', [4, 16])
@pytest.mark.parametrize('online', [False, True])
def test_preserve_audio_codes(online, num_code_groups):
    codes = torch.arange(2 * num_code_groups, dtype=torch.int32).reshape(2, num_code_groups)
    codes[-1, -1] = 2047
    actual = _encode(codes if online else codes.tolist(), online=online, num_code_groups=num_code_groups)
    torch.testing.assert_close(actual, codes.long())
