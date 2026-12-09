# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest


def _tiny_template(model_path, model_type='qwen2'):
    """Build the dev Template for a tiny checkpoint (real tokenizer).

    ``model_type`` must be passed explicitly: the shrunk ``tiny_qwen2_5`` config matches BOTH
    ``qwen2`` and ``qwen2_gte``, so ``get_model_processor`` refuses to auto-pick.
    """
    from swift.dev.builder import build_template
    from swift.dev.config import TemplateConfig
    from swift.model import get_model_processor
    _, proc = get_model_processor(model_path, model_type=model_type, load_model=False)
    return build_template(TemplateConfig(template='qwen2_5', max_length=256), proc)


@pytest.mark.slow
@pytest.mark.accel(1)
def test_vllm_greedy_deterministic_and_temperature_reaches_engine(tiny_qwen2_5):
    """Greedy vLLM rollout is token-for-token deterministic; a hot rollout is not.

    Greedy (``temperature=0``) called twice must return the same tokens; hot (``temperature=1.5``,
    ``num_samples=4``) must return four non-identical draws. Greedy uses two ``num_samples=1`` calls,
    NOT ``n=4`` in one: vLLM rejects ``n > 1`` under greedy sampling.
    """
    from twinkle.data_format.sampling import SamplingParams
    from twinkle.sampler.vllm_sampler.vllm_sampler import vLLMSampler

    sampler = vLLMSampler(
        model_id=tiny_qwen2_5,
        engine_args={
            'tensor_parallel_size': 1,
            'gpu_memory_utilization': 0.3,
            'max_model_len': 512,
            'enforce_eager': True
        })
    # Use the dev qwen2_5 template (as the recipe's build_sampler does): it resolves the shrunk
    # checkpoint's qwen2/qwen2_gte ambiguity and encodes the prompt the way the online rollout does.
    sampler.set_template(_tiny_template(tiny_qwen2_5))
    try:
        traj = [{'messages': [{'role': 'user', 'content': 'Count to three.'}]}]

        def _draw(params):
            # Flatten every sequence's tokens (num_samples expansion is shape-agnostic); cast to plain
            # ints: numpy scalars make list == list element-wise ambiguous.
            return [[int(t) for t in seq.tokens] for resp in sampler.sample(traj, sampling_params=params)
                    for seq in resp.sequences]

        greedy = SamplingParams(max_tokens=16, temperature=0.0)
        first = _draw(greedy)
        assert len(first) == 1 and len(first[0]) > 0, f'greedy generation degenerated to empty: {first}'
        second = _draw(greedy)
        assert second == first, (
            f'greedy (temperature=0) rollout not reproducible across two calls -- the engine is not decoding '
            f'greedily (a swallowed temperature would sample stochastically): {second} != {first}')

        hot = _draw(SamplingParams(max_tokens=16, temperature=1.5, top_p=1.0, num_samples=4))
        assert len(hot) == 4, f'hot num_samples=4 returned {len(hot)} sequences, expected one per draw'
        assert not all(t == hot[0] for t in hot), \
            f'hot (temperature=1.5) draws are all identical -- temperature never reached the engine: {hot}'
    finally:
        sampler.shutdown()


@pytest.mark.slow
@pytest.mark.accel(1)
def test_transformers_in_process_generate_runs(tiny_qwen2_5):
    """``TransformersModel.generate`` produces completions in process (the one backend-only verb).

    A transformers model generates on the weights it already holds, with no second model copy and no
    weight sync. This is NOT the RL rollout main path -- an in-process TransformersSampler cannot be
    weight-synced and is refused as an online sampler; here only the verb itself is pinned.
    """
    import torch

    from swift.dev.model import TransformersModel
    from swift.dev.processor import InputProcessor

    model = TransformersModel(model_id=tiny_qwen2_5, mixed_precision='no', strategy='accelerate', dtype=torch.float32)
    model.set_processor(InputProcessor())
    model.set_template(_tiny_template(tiny_qwen2_5))
    trajectories = [
        {
            'messages': [{
                'role': 'user',
                'content': 'Say hello.'
            }]
        },
        {
            'messages': [{
                'role': 'user',
                'content': 'Count to three.'
            }]
        },
    ]
    responses = model.generate(trajectories, sampling_params={'max_tokens': 8, 'temperature': 0.0})
    assert len(responses) == len(trajectories), \
        f'in-process generate returned {len(responses)} responses for {len(trajectories)} inputs'
    for i, resp in enumerate(responses):
        assert resp.sequences, f'input {i}: no sequence generated in process'
        assert len(resp.sequences[0].tokens) > 0, f'input {i}: generated an empty token sequence'


@pytest.mark.slow
@pytest.mark.accel(1)
def test_sglang_greedy_deterministic_and_temperature_reaches_engine(tiny_qwen2_5):
    """The sglang sampler is the vLLM sampler's peer -- skipped while sglang is absent.

    ``SGLangSampler.__init__`` calls ``requires('sglang')``, so ``importorskip`` turns the missing
    dependency into a SKIP. Where installed, the same two-oracle contract runs: greedy twice ->
    identical tokens; hot ``num_samples=4`` -> four non-identical draws.
    """
    pytest.importorskip('sglang')

    from twinkle.data_format.sampling import SamplingParams
    from twinkle.sampler.sglang_sampler import SGLangSampler

    sampler = SGLangSampler(
        model_id=tiny_qwen2_5,
        engine_args={
            'tensor_parallel_size': 1,
            'mem_fraction_static': 0.3,
            'context_length': 512
        })
    sampler.set_template(_tiny_template(tiny_qwen2_5))
    try:
        traj = [{'messages': [{'role': 'user', 'content': 'Count to three.'}]}]

        def _draw(params):
            return [[int(t) for t in seq.tokens] for resp in sampler.sample(traj, sampling_params=params)
                    for seq in resp.sequences]

        greedy = SamplingParams(max_tokens=16, temperature=0.0)
        first = _draw(greedy)
        assert len(first) == 1 and len(first[0]) > 0, f'greedy generation degenerated to empty: {first}'
        second = _draw(greedy)
        assert second == first, (
            f'greedy (temperature=0) sglang rollout not reproducible across two calls -- the engine is not '
            f'decoding greedily (a swallowed temperature would sample stochastically): {second} != {first}')

        hot = _draw(SamplingParams(max_tokens=16, temperature=1.5, top_p=1.0, num_samples=4))
        assert len(hot) == 4, f'hot num_samples=4 returned {len(hot)} sequences, expected one per draw'
        assert not all(t == hot[0] for t in hot), \
            f'hot (temperature=1.5) sglang draws are all identical -- temperature never reached the engine: {hot}'
    finally:
        sampler.shutdown()
