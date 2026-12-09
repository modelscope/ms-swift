# Copyright (c) ModelScope Contributors. All rights reserved.
"""Reranker classify client: posts pairs to the sampler's /twinkle/encode (classify has no OpenAI route)."""
from __future__ import annotations

import httpx
import os
import time
import uuid

from twinkle.protocol.headers import build_request_headers

# The gateway root INCLUDING its --route_prefix; the sampler hangs off it at /sampler/{MODEL}.
BASE_URL = os.environ.get('TWINKLE_SERVER_URL', 'http://127.0.0.1:8000/api/v1')
API_KEY = os.environ.get('TWINKLE_SERVER_TOKEN', 'EMPTY')
# Must equal the deployment's --served_model_name; it names the sampler mount and the adapter_name.
MODEL = os.environ.get('TWINKLE_MODEL', 'reranker')

# bge-reranker is an XLM-RoBERTa cross-encoder: </s> is its segment separator, so q + SEP + SEP + p inside a
# single raw-text turn encodes to <s>q</s></s>p</s>, the exact pair format the classify head was trained on.
PAIR_SEPARATOR = '</s></s>'

PAIRS = [
    ('What is the capital of China?', 'The capital of China is Beijing.'),  # relevant
    ('What is the capital of China?', 'Bananas are a good source of potassium.'),  # irrelevant
]


def encode_classify(pairs: list[tuple[str, str]]) -> list[float]:
    url = f'{BASE_URL}/sampler/{MODEL}/twinkle/encode'
    headers = build_request_headers(uuid.uuid4().hex, f'Bearer {API_KEY}')
    body = {
        'inputs': [{
            'messages': [{
                'role': 'user',
                'content': f'{q}{PAIR_SEPARATOR}{p}'
            }]
        } for q, p in pairs],
        'pooling_params': {
            'task': 'classify'
        },
        'adapter_name': MODEL,
    }
    # The gateway's /models answers within seconds, but the sampler replica only registers its HTTP route
    # after vLLM loads the weights (tens of seconds to minutes), so retry until it responds.
    last_err: str | None = None
    for _ in range(120):
        try:
            resp = httpx.post(url, json=body, headers=headers, timeout=120.0)
            envelope = resp.json() if resp.status_code == 200 else {}
            if envelope.get('status') == 'completed':
                data = envelope['result']['data']
                return [float(row[0] if isinstance(row, list) else row) for row in data]
            last_err = f'HTTP {resp.status_code}: {resp.text[:300]}'
        except Exception as exc:  # noqa: BLE001 - connection refused while the replica warms up
            last_err = repr(exc)
        time.sleep(5)
    raise RuntimeError(f'reranker sampler never became ready: {last_err}')


def main() -> None:
    scores = encode_classify(PAIRS)
    for (query, passage), score in zip(PAIRS, scores):
        print(f'q={query!r}\n  p={passage!r}\n  relevance={score:.4f}')
    relevant, irrelevant = scores
    print(f'\nrelevant({relevant:.4f}) > irrelevant({irrelevant:.4f}): {relevant > irrelevant}')


if __name__ == '__main__':
    main()
