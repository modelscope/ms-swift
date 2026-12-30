# Copyright (c) ModelScope Contributors. All rights reserved.
"""T1 consistency gates for the SGLang rollout backend (same probe/gates as the vLLM T1 suite).

Opt-in: requires an environment with SGLang installed (see ``sglang_env.sh`` in the test notes);
the module skips cleanly elsewhere. Run with the SGLang interpreter, e.g.::

    . .qoder/v5_consistency/sglang_env.sh
    "$SGLANG_PYTHON" -m pytest tests/v5/feature/rl/test_train_infer_consistency_sglang.py -q
"""
import pytest

from tests.v5.feature.rl.test_train_infer_consistency import (DENSE_P1_BUDGET, QWEN3_5_P1_BUDGET, _assert_same_weight,
                                                              _run_probe)

pytestmark = pytest.mark.requires_sglang

SGLANG_EXTRA = ('--rollout-backend', 'sglang')


@pytest.mark.slow
@pytest.mark.accel(1)
def test_sglang_same_weight_logprobs_match_transformers(request, tmp_path):
    result = _run_probe(
        request, tmp_path, 'tiny_qwen2_5', 'qwen2', 'qwen2_5', 'text_dense', 'same_weight', extra=SGLANG_EXTRA)
    assert result['rollout_backend'] == 'sglang'
    stage = result['stages']['baseline']
    _assert_same_weight(stage, 'text_dense', DENSE_P1_BUDGET, has_media=False)
    assert stage['drift'] == 0


@pytest.mark.slow
@pytest.mark.accel(1)
def test_sglang_qwen3_5_same_weight_matches_transformers(request, tmp_path):
    result = _run_probe(
        request,
        tmp_path,
        'tiny_qwen3_5_sglang',
        'qwen3_5',
        'qwen3_5',
        'text_dense',
        'same_weight',
        extra=(*SGLANG_EXTRA, '--gdn-prefill-backend', 'triton'),
        limit_specs=2)
    assert result['rollout_backend'] == 'sglang'
    stage = result['stages']['baseline']
    _assert_same_weight(stage, 'text_dense', QWEN3_5_P1_BUDGET, has_media=False)
    assert stage['drift'] == 0


@pytest.mark.slow
@pytest.mark.accel(1)
def test_sglang_same_weight_cuda_graph_matches_transformers(request, tmp_path):
    result = _run_probe(
        request,
        tmp_path,
        'tiny_qwen2_5',
        'qwen2',
        'qwen2_5',
        'text_dense',
        'same_weight',
        extra=(*SGLANG_EXTRA, '--vllm-cuda-graph'),
        limit_specs=2)
    assert result['rollout_backend'] == 'sglang' and result['vllm_cuda_graph'] is True
    stage = result['stages']['baseline']
    _assert_same_weight(stage, 'text_dense', DENSE_P1_BUDGET, has_media=False)
    assert stage['drift'] == 0


@pytest.mark.slow
@pytest.mark.accel(1)
def test_sglang_refit_round_trip_restores_consistency(request, tmp_path):
    result = _run_probe(
        request, tmp_path, 'tiny_qwen2_5', 'qwen2', 'qwen2_5', 'text_dense', 'refit', extra=SGLANG_EXTRA)
    stages = result['stages']
    baseline = stages['baseline']['p1_mean_abs_avg']
    _assert_same_weight(stages['baseline'], 'text_dense', DENSE_P1_BUDGET, has_media=False)
    for tag in ('lora_presync_1', 'lora_presync_2'):
        stage = stages[tag]
        assert stage['p1_mean_abs_avg'] >= max(
            5 * baseline,
            0.05), (f'{tag} did not show the adapter drift: {stage["p1_mean_abs_avg"]} vs baseline {baseline}')
        assert stage['p1_mismatch_gt_0.1_tokens'] > 0
    for tag in ('post_sync_1', 'post_sync_2'):
        _assert_same_weight(stages[tag], 'text_dense', DENSE_P1_BUDGET, has_media=False)
        assert stages[tag]['drift'] == 0
    assert [s['version'] for s in result['syncs']] == [1, 2]
    assert all(s['base_sync_done'] for s in result['syncs'])
    assert result['lora_fill_1']['num_tensors'] > 0 and result['lora_fill_2']['num_tensors'] > 0


@pytest.mark.slow
@pytest.mark.accel(2)
def test_sglang_engine_tp2_matches_transformers(request, tmp_path):
    result = _run_probe(
        request,
        tmp_path,
        'tiny_qwen2_5',
        'qwen2',
        'qwen2_5',
        'text_dense',
        'same_weight',
        extra=(*SGLANG_EXTRA, '--vllm-tp', '2', '--gpu-mem-util', '0.08'),
        limit_specs=2)
    assert result['rollout_backend'] == 'sglang' and result['vllm_tp'] == 2
    stage = result['stages']['baseline']
    _assert_same_weight(stage, 'text_dense', DENSE_P1_BUDGET, has_media=False)
    assert stage['drift'] == 0
