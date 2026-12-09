# Copyright (c) ModelScope Contributors. All rights reserved.
"""Token-in-token-out client: the lightweight sampler path plus the --enable_data_plane RL-rollout path.

The template is pinned server-side from ``TemplateConfig``; the client must NOT call ``set_template``.
"""
from __future__ import annotations

import asyncio
import os
import time
from twinkle_client import DataPlaneClient, init_twinkle_client
from twinkle_client.sampler import vLLMSampler

from twinkle.data_format import InputFeature

# Gateway root including route_prefix; twinkle_client appends '/api/v1' unless present, so the server
# MUST run with --route_prefix /api/v1 for the sampler and data-plane paths to resolve.
BASE_URL = os.environ.get('TWINKLE_SERVER_URL', 'http://127.0.0.1:8000/api/v1')
API_KEY = os.environ.get('TWINKLE_SERVER_TOKEN', 'EMPTY')
# Must equal the deployment's --served_model_name (the sampler is mounted under it).
MODEL = os.environ.get('TWINKLE_MODEL', 'policy')
# Set when the server was started with --enable_data_plane; gates the RL-rollout path.
ENABLE_DATA_PLANE = os.environ.get('TWINKLE_ENABLE_DATA_PLANE', '1') == '1'

#: A stand-in prompt as token ids. A real loop encodes with the model's template; the sampler accepts the
#: raw ``input_ids`` either way, which is the point of token-in-token-out.
PROMPT_TOKEN_IDS = [151644, 872, 198, 9707, 151645, 198]


def sample_token_in_token_out(sampler: vLLMSampler, prompt_token_ids: list[int]) -> list:
    """Lightweight path: token ids in, trainable features out, no data plane."""
    responses = sampler.sample(
        [InputFeature(input_ids=list(prompt_token_ids))],
        sampling_params={
            'max_tokens': 64,
            'temperature': 1.0,
            'logprobs': 1
        },
    )
    for response in responses:
        for sequence in response.sequences:
            feature = sequence.new_input_feature or {}
            print(f'[lightweight] stop={sequence.stop_reason} new_tokens={len(sequence.tokens)} '
                  f'trainable_len={len(feature.get("input_ids") or [])}')
            # The sampler decodes each sequence too; show it so the run reads as text, not just shapes.
            print(f'[lightweight] decoded={(sequence.decoded or "")!r}')
    return responses


async def rollout_to_data_plane(sampler: vLLMSampler,
                                data_plane: DataPlaneClient,
                                prompt_token_ids: list[int],
                                num_generations: int = 4):
    """RL-rollout path: returns a DataRef for ``model.forward_backward_from_data_plane``; caller releases it."""
    ref = await sampler.asample_to_data_plane(
        [InputFeature(input_ids=list(prompt_token_ids))],
        sampling_params={
            'max_tokens': 512,
            'temperature': 1.0,
            'logprobs': 1
        },
        num_samples=num_generations,
        group_ids=['group-0'],
    )
    rows = await data_plane.aget(ref, fields=['decoded'])
    print(f'[data-plane] generated {len(rows)} sequences server-side')
    for index, row in enumerate(rows):
        print(f'[data-plane] candidate {index} decoded={(row.get("decoded") or "")!r}')
    # Score on the client (your reward fn), then append the per-sequence training targets back onto the
    # same ref; the trainer reads them via kwarg_fields={'advantages': 'advantage', ...}.
    rewards = [1.0 if (row.get('decoded') or '').strip() else 0.0 for row in rows]
    mean = sum(rewards) / len(rewards) if rewards else 0.0
    return await data_plane.aappend(ref, [{'reward': float(r), 'advantage': float(r - mean)} for r in rewards])


def connect_sampler(model: str, timeout: float = 600.0) -> vLLMSampler:
    """Create the server-side sampler, retrying until its replica registers its HTTP routes."""
    deadline = time.time() + timeout
    last_error: Exception | None = None
    while time.time() < deadline:
        try:
            return vLLMSampler(model)
        except Exception as error:  # 404/503 until the sampler replica is up
            last_error = error
            print(f'[client] sampler not ready yet ({error}); retrying in 5s...')
            time.sleep(5.0)
    raise RuntimeError(f'sampler {model!r} did not become ready within {timeout}s') from last_error


async def main() -> None:
    client = init_twinkle_client(base_url=BASE_URL, api_key=API_KEY)
    try:
        sampler = connect_sampler(MODEL)
        sample_token_in_token_out(sampler, PROMPT_TOKEN_IDS)
        if ENABLE_DATA_PLANE:
            data_plane = DataPlaneClient()
            ref = await rollout_to_data_plane(sampler, data_plane, PROMPT_TOKEN_IDS)
            # A real loop trains via model.forward_backward_from_data_plane([ref], ...) +
            # clip_grad_and_step, then releases the ref.
            await data_plane.arelease(ref)
            print('[data-plane] released the rollout ref')
        else:
            print('[data-plane] skipped: start the server with --enable_data_plane to exercise this path')
    finally:
        client.close()


if __name__ == '__main__':
    asyncio.run(main())
