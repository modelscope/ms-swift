# Copyright (c) ModelScope Contributors. All rights reserved.
"""``_prompt_key`` is media-sensitive, but text-only rows must keep the md5(messages) key
byte-identically (resume / group id / candidate-cache contract)."""

import hashlib
import json
import os

from swift.dev.recipe.infer.inferencer import _CandidateCache, _dpo_row, _media_fingerprint, _prompt_key
from tests.v5.infer.conftest import make_candidate, write_cache_file

MESSAGES = [{'role': 'user', 'content': '<image>How many red dots are in this image?'}]
IMG_A = b'\x89PNG-fake-image-A' * 4
IMG_B = b'\x89PNG-fake-image-B' * 4


def _messages_md5(messages):
    """The text-only contract key: md5 of the messages json, nothing else."""
    return hashlib.md5(json.dumps(messages, sort_keys=True, ensure_ascii=False,
                                  default=str).encode('utf-8')).hexdigest()


def _candidate(text):
    """One sampled candidate: the prompt plus one assistant turn."""
    return make_candidate(text, messages=MESSAGES + [{'role': 'assistant', 'content': text}])


def _media_row_id(image):
    """The ``id`` a DPO row built for this prompt + media carries."""
    row = {'messages': list(MESSAGES), 'images': [image]}
    trajectory = {'messages': list(MESSAGES), 'images': [image]}
    return _dpo_row(row, trajectory, _candidate('3'), None, None)['id']


def test_dpo_row_id_is_media_sensitive():
    key_a = _prompt_key(MESSAGES, {'images': [IMG_A]})
    key_b = _prompt_key(MESSAGES, {'images': [IMG_B]})
    assert key_a != key_b  # different media -> different keys
    # ... and the row carries exactly that key: same question, different image -> different ids
    assert _media_row_id(IMG_A) == key_a and _media_row_id(IMG_B) == key_b
    text_only = _dpo_row({'messages': MESSAGES}, {'messages': MESSAGES}, _candidate('3'), _candidate('5'), '3')
    assert text_only['id'] == _messages_md5(MESSAGES)


def test_text_only_key_is_byte_identical_to_historical_md5():
    assert _prompt_key(MESSAGES) == _messages_md5(MESSAGES)
    assert _prompt_key(MESSAGES, {'messages': MESSAGES}) == _messages_md5(MESSAGES)
    # empty / null media columns are still text-only: the key must not move
    for empty in ([], None, {}):
        row = {'messages': MESSAGES, 'images': empty, 'videos': empty, 'audios': empty, 'objects': empty}
        assert _prompt_key(MESSAGES, row) == _messages_md5(MESSAGES)
        assert _media_fingerprint(row) == ''


def test_media_fingerprint_is_content_based_not_instance_or_path(tmp_path):
    # same bytes as another object instance, and as an HF {bytes,path} dict with a transient path
    assert _prompt_key(MESSAGES, {'images': [IMG_A]}) == _prompt_key(MESSAGES, {'images': [bytes(IMG_A)]})
    assert _prompt_key(MESSAGES, {'images': [IMG_A]}) == _prompt_key(
        MESSAGES, {'images': [{
            'bytes': IMG_A,
            'path': '/tmp/whatever-a.png'
        }]})
    assert _prompt_key(MESSAGES, {'images': [IMG_A]}) == _prompt_key(
        MESSAGES, {'images': [{
            'path': '/tmp/another-name.png',
            'bytes': IMG_A
        }]})  # dict order irrelevant
    # same content at two different real paths -> one key; different content, same basename -> two
    p1, p2, p3 = tmp_path / 'one.png', tmp_path / 'two.png', tmp_path / 'sub' / 'one.png'
    p3.parent.mkdir()
    p1.write_bytes(IMG_A)
    p2.write_bytes(IMG_A)
    p3.write_bytes(IMG_B)
    assert _prompt_key(MESSAGES, {'images': [str(p1)]}) == _prompt_key(MESSAGES, {'images': [str(p2)]})
    assert _prompt_key(MESSAGES, {'images': [str(p1)]}) != _prompt_key(MESSAGES, {'images': [str(p3)]})
    # a path-only dict reads the file's bytes, matching the raw-bytes form of the same content
    assert _prompt_key(MESSAGES, {'images': [{
        'bytes': None,
        'path': str(p1)
    }]}) == _prompt_key(MESSAGES, {'images': [IMG_A]})
    # PIL instances: two opens of the same file are one prompt; a different image is another
    from PIL import Image

    real_a, real_a_copy, real_b = tmp_path / 'a.png', tmp_path / 'a_copy.png', tmp_path / 'b.png'
    Image.new('RGB', (4, 4), 'red').save(real_a)
    Image.new('RGB', (4, 4), 'red').save(real_a_copy)
    Image.new('RGB', (4, 4), 'blue').save(real_b)
    pil_a1, pil_a2, pil_b = Image.open(real_a), Image.open(real_a_copy), Image.open(real_b)
    assert _prompt_key(MESSAGES, {'images': [pil_a1]}) == _prompt_key(MESSAGES, {'images': [pil_a2]})
    assert _prompt_key(MESSAGES, {'images': [pil_a1]}) != _prompt_key(MESSAGES, {'images': [pil_b]})


def test_media_fingerprint_distinguishes_columns_and_order():
    # the same bytes under a different media column is a different prompt
    assert _prompt_key(MESSAGES, {'images': [IMG_A]}) != _prompt_key(MESSAGES, {'videos': [IMG_A]})
    # list order maps to placeholder order: swapping two media items swaps the prompt
    assert _prompt_key(MESSAGES, {'images': [IMG_A, IMG_B]}) != _prompt_key(MESSAGES, {'images': [IMG_B, IMG_A]})
    # the grounding objects column rides the rendered prompt too
    assert _prompt_key(MESSAGES, {'objects': [{'bbox': [1, 2, 3, 4]}]}) != _prompt_key(MESSAGES)


def test_ndarray_and_rewritten_file_are_content_keyed(tmp_path):
    # ndarray keys must include values, shape and dtype (str() folds large arrays); a rewritten file
    # must re-key even at the same size, and repeated reads of one content stay stable.
    import numpy as np

    flat = np.zeros(2000, dtype=np.float32)
    folded = flat.copy()
    folded[1000] = 1.0
    assert str(flat) == str(folded)  # the fold the default=str path would have relied on
    assert _prompt_key(MESSAGES, {'audios': [flat]}) != _prompt_key(MESSAGES, {'audios': [folded]})
    assert _prompt_key(MESSAGES,
                       {'audios': [np.zeros(4, np.float32)]}) != _prompt_key(MESSAGES,
                                                                             {'audios': [np.zeros((2, 2), np.float32)]})
    assert _prompt_key(MESSAGES,
                       {'audios': [np.zeros(4, np.float32)]}) != _prompt_key(MESSAGES,
                                                                             {'audios': [np.zeros(4, np.float64)]})

    path = tmp_path / 'a.wav'
    keys = []
    for index, content in enumerate((b'\x01' * 64, b'\x02' * 64)):
        path.write_bytes(content)
        # The memo is keyed on (path, mtime_ns, size): stamp an EXPLICIT distinct mtime per content --
        # coarse kernel timestamp ticks can land both same-size rewrites in one tick.
        os.utime(path, ns=(path.stat().st_atime_ns, 1_500_000_000_000_000_000 + index * 1_000_000_000))
        keys.append((_prompt_key(MESSAGES, {'audios': [str(path)]}), _prompt_key(MESSAGES, {'audios': [str(path)]})))
    assert keys[0][0] == keys[0][1] and keys[1][0] == keys[1][1]
    assert keys[0][0] != keys[1][0]
    assert keys[1][0] == _prompt_key(MESSAGES, {'audios': [b'\x02' * 64]})  # path form == raw-bytes form


def test_reverse_control_dropping_media_term_reintroduces_collision(monkeypatch):
    row_a = {'messages': MESSAGES, 'images': [IMG_A]}
    row_b = {'messages': MESSAGES, 'images': [IMG_B]}
    # without the media term both rows collide on md5(messages) ...
    assert _messages_md5(row_a['messages']) == _messages_md5(row_b['messages'])
    # ... and with it they diverge: the fingerprint is load-bearing.
    assert _media_fingerprint(row_a) and _media_fingerprint(row_b)
    assert _prompt_key(MESSAGES, row_a) != _prompt_key(MESSAGES, row_b)
    # genuinely identical media rows still share one key (correct dedup, not row-ordinal keys)
    twin = {'messages': MESSAGES, 'images': [bytes(IMG_A)]}
    assert _prompt_key(MESSAGES, row_a) == _prompt_key(MESSAGES, twin)
    # end-to-end single point: neutralising the fingerprint brings the collision BACK into the row id
    # (two prompts about different images share one ``id``) ...
    import swift.dev.recipe.infer.inferencer as component

    monkeypatch.setattr(component, '_media_fingerprint', lambda row: '')
    assert _media_row_id(IMG_A) == _media_row_id(IMG_B) == _messages_md5(MESSAGES)
    # ... and restoring it removes the collision again.
    monkeypatch.undo()
    assert _media_row_id(IMG_A) != _media_row_id(IMG_B)


def test_candidate_cache_text_only_hits_unchanged_and_media_does_not_cross_serve(tmp_path):
    # text-only: a cache written by an OLD run (md5(messages) keys) still serves this run
    text_cache = write_cache_file(str(tmp_path / 'text.jsonl'), [(MESSAGES, ['3', '5'])])
    cache = _CandidateCache([text_cache])
    assert cache.lookup({'messages': MESSAGES}, 2) is not None
    # media: an entry stored for image A (as a path-only dict, the jsonl-safe reload form) must
    # NOT serve a prompt asking about image B, and must serve image A given as raw bytes
    img_path = tmp_path / 'stored.png'
    img_path.write_bytes(IMG_A)
    media_entry = {
        'messages': MESSAGES + [{
            'role': 'assistant',
            'content': '3'
        }],
        'images': [{
            'bytes': None,
            'path': str(img_path)
        }],
    }
    media_cache_path = tmp_path / 'media.jsonl'
    media_cache_path.write_text(json.dumps(media_entry) + '\n', encoding='utf-8')
    media_cache = _CandidateCache([str(media_cache_path)])
    assert media_cache.lookup({'messages': MESSAGES, 'images': [IMG_A]}, 1) is not None
    assert media_cache.lookup({'messages': MESSAGES, 'images': [IMG_B]}, 1) is None
    assert media_cache.lookup({'messages': MESSAGES}, 1) is None
