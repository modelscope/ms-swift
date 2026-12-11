# Copyright (c) ModelScope Contributors. All rights reserved.
"""Reward client (reference-only: the cached internlm2 checkpoint currently fails to deploy; see deploy.sh)."""
from __future__ import annotations

import httpx
import os
import time
import uuid

from twinkle.protocol.headers import build_request_headers

BASE_URL = os.environ.get('TWINKLE_SERVER_URL', 'http://127.0.0.1:8000/api/v1')
API_KEY = os.environ.get('TWINKLE_SERVER_TOKEN', 'EMPTY')
# Must equal the deployment's --served_model_name; it names the sampler mount and the adapter_name.
MODEL = os.environ.get('TWINKLE_MODEL', 'reward')

CONVERSATIONS = [
    # a helpful, on-topic answer -> should score high
    [{
        'role': 'user',
        'content': 'What is the capital of France?'
    }, {
        'role': 'assistant',
        'content': 'The capital of France is Paris.'
    }],
    # an irrelevant non-answer -> should score low
    [{
        'role': 'user',
        'content': 'What is the capital of France?'
    }, {
        'role': 'assistant',
        'content': 'Bananas are a good source of potassium and grow in tropical climates.'
    }],
]


def encode_reward(conversations: list[list[dict]]) -> list[float]:
    url = f'{BASE_URL}/sampler/{MODEL}/twinkle/encode'
    headers = build_request_headers(uuid.uuid4().hex, f'Bearer {API_KEY}')
    body = {
        'inputs': [{
            'messages': msgs
        } for msgs in conversations],
        'pooling_params': {
            'task': 'classify'
        },
        'adapter_name': MODEL,
    }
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
    raise RuntimeError(f'reward sampler never became ready: {last_err}')


def main() -> None:
    rewards = encode_reward(CONVERSATIONS)
    for msgs, reward in zip(CONVERSATIONS, rewards):
        answer = msgs[-1]['content']
        print(f'answer={answer!r}\n  reward={reward:.4f}')
    good, bad = rewards
    print(f'\ngood({good:.4f}) > bad({bad:.4f}): {good > bad}')


if __name__ == '__main__':
    main()
