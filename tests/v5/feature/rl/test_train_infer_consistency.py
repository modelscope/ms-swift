# Copyright (c) ModelScope Contributors. All rights reserved.
"""T1 gate: same-weight trainer vs vLLM logprob consistency (P1 prefill / P2 greedy decode) and
LoRA refit round-trips on the tiny structural families.

Each case spawns ``tests/v5/_runners/rl_same_weight_probe.py`` on the tiny checkpoint (own process,
own GPU); the assertions read the stage summaries from the JSON artifact. Plan:

  case | input | expected | failure it kills
  dense | tiny_qwen2_5, 4 specs | P1 mean<=3e-3; no |d|>0.1; ids; P2 med<=5e-2 | logprob drift (EOS/lm_head/graph)
  Qwen3.5 | tiny_qwen3_5 (GDN triton), 4 specs | P1 mean<=2e-2; no |d|>0.1; ids; P2 med | linear-attention/triton drift
  cuda graph | tiny_qwen2_5, graph capture | P1 mean<=3e-3; ids; P2 med | CUDA-graph capture drift
  engine TP=2 | tiny_qwen2_5, 2 GPUs | P1 mean<=3e-3; ids; P2 med | vLLM TP shard logprob drift
  MoE | tiny_qwen3_moe, 4 specs | P1 mean<=1.5e-2; no |d|>0.1; ids match | MoE routing/dispatch divergence
  VL | tiny_vl, 2 img + 2 text | as MoE + media sensitivity changed | image dropped / processor geometry drift
  Omni | tiny_omni, 2 aud + 2 text | as MoE + media sensitivity changed | audio dropped / feature mismatch
  refit merged | LoRA(nonzero B) -> sync x2 | presync>=max(5x base,0.05); post<=1.5e-2 (3e-3 dense/Qwen3.5); ver 2 | sync misses / merge loss
  refit lora_only | enable_lora, adapter sync | presync drift; post<=3e-3; ver 1->2 | skip_base_sync/enable_lora broken
"""
import json
import os
import pytest
import subprocess
import sys
from pathlib import Path

os.environ.setdefault('SWIFT_AUDIO_LOAD_BACKEND', 'soundfile_pyav')

RUNNER = Path(__file__).resolve().parents[2] / '_runners' / 'rl_same_weight_probe.py'
P1_BUDGET = 1.5e-2
P2_MEDIAN_BUDGET = 5e-2
# ~2x the 10-cycle observed dense baseline/post max (0.65e-3..1.43e-3 / 1.42e-3).
DENSE_P1_BUDGET = 3e-3
LORA_ONLY_P1_BUDGET = 3e-3
# ~2x the observed tiny Qwen3.5 GDN triton baseline (0.67e-3..1.21e-2).
QWEN3_5_P1_BUDGET = 2e-2

#: (fixture, model_type, template, family, p1 budget, has media)
FAMILIES = [
    ('tiny_qwen2_5', 'qwen2', 'qwen2_5', 'text_dense', DENSE_P1_BUDGET, False),
    ('tiny_qwen3_moe', 'qwen3_moe', 'qwen3', 'text_moe', P1_BUDGET, False),
    ('tiny_vl', 'qwen2_5_vl', 'qwen2_5_vl', 'vl', P1_BUDGET, True),
    ('tiny_omni', 'qwen2_5_omni', 'qwen2_5_omni', 'omni', P1_BUDGET, True),
    ('tiny_qwen3_5', 'qwen3_5', 'qwen3_5', 'text_dense', QWEN3_5_P1_BUDGET, False),
]


def _run_probe(request, tmp_path, fixture_name, model_type, template, family, mode, extra=(), limit_specs=4):
    model = request.getfixturevalue(fixture_name)
    out = tmp_path / f'{fixture_name}_{mode}.json'
    cmd = [
        sys.executable,
        str(RUNNER),
        '--model-path',
        model,
        '--model-type',
        model_type,
        '--template',
        template,
        '--family',
        family,
        '--mode',
        mode,
        '--out',
        str(out),
        '--limit-specs',
        str(limit_specs),
        '--max-new-tokens',
        '16',
        *extra,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, env=os.environ.copy(), check=False)
    assert out.exists(), f'probe wrote no artifact\nstdout:\n{proc.stdout[-4000:]}\nstderr:\n{proc.stderr[-4000:]}'
    result = json.loads(out.read_text())
    assert proc.returncode == 0 and 'error' not in result, (
        f'probe failed: {result.get("error")}\n{result.get("traceback", "")}\n'
        f'stdout:\n{proc.stdout[-4000:]}\nstderr:\n{proc.stderr[-4000:]}')
    return result


def _assert_same_weight(stage, family, p1_budget, has_media):
    assert stage['ids_all_match'], f'{family}: prompt/decode token ids diverged'
    assert stage['ok'] == stage['cases'] and stage['cases'] > 0, f'{family}: not all cases ran: {stage}'
    assert stage['p1_tokens_expected'] > 0 and stage['p1_tokens'] >= stage['p1_tokens_expected'], (
        f'{family}: P1 token coverage {stage["p1_tokens"]}/{stage["p1_tokens_expected"]}: {stage}')
    assert stage['p1_mismatch_gt_0.1_tokens'] == 0, f'{family}: token logprob gap > 0.1: {stage}'
    assert stage['p1_mean_abs_avg'] <= p1_budget, f'{family}: P1 mean {stage["p1_mean_abs_avg"]} > {p1_budget}'
    assert stage['p2_tokens'] > 0 and stage['p2_mean_abs_median'] is not None, (
        f'{family}: P2 produced no comparable tokens (all-EOS?): {stage}')
    assert stage['p2_mean_abs_median'] <= P2_MEDIAN_BUDGET, f'{family}: P2 median {stage["p2_mean_abs_median"]}'
    if has_media:
        assert stage['media_checked'] > 0 and stage['media_changed'] == stage['media_checked'], (
            f'{family}: media did not change logprobs on both sides: {stage}')


@pytest.mark.slow
@pytest.mark.accel(1)
@pytest.mark.parametrize(
    'fixture_name, model_type, template, family, p1_budget, has_media',
    FAMILIES,
    ids=[f[0] for f in FAMILIES],
)
def test_same_weight_logprobs_within_tiny_family_budget(request, tmp_path, fixture_name, model_type, template, family,
                                                        p1_budget, has_media):
    extra = ('--gdn-prefill-backend', 'triton') if model_type == 'qwen3_5' else ()
    result = _run_probe(request, tmp_path, fixture_name, model_type, template, family, 'same_weight', extra=extra)
    stage = result['stages']['baseline']
    _assert_same_weight(stage, family, p1_budget, has_media)
    assert stage['drift'] == 0


@pytest.mark.slow
@pytest.mark.accel(1)
def test_same_weight_with_cuda_graph_matches_transformers(request, tmp_path):
    result = _run_probe(
        request,
        tmp_path,
        'tiny_qwen2_5',
        'qwen2',
        'qwen2_5',
        'text_dense',
        'same_weight',
        extra=('--vllm-cuda-graph', ))
    assert result['vllm_cuda_graph'] is True
    stage = result['stages']['baseline']
    _assert_same_weight(stage, 'text_dense', DENSE_P1_BUDGET, has_media=False)
    assert stage['drift'] == 0


@pytest.mark.slow
@pytest.mark.accel(2)
def test_same_weight_with_engine_tp2_matches_transformers(request, tmp_path):
    result = _run_probe(
        request,
        tmp_path,
        'tiny_qwen2_5',
        'qwen2',
        'qwen2_5',
        'text_dense',
        'same_weight',
        extra=('--vllm-tp', '2', '--gpu-mem-util', '0.08'),
        limit_specs=2)
    assert result['vllm_tp'] == 2
    stage = result['stages']['baseline']
    _assert_same_weight(stage, 'text_dense', DENSE_P1_BUDGET, has_media=False)
    assert stage['drift'] == 0


@pytest.mark.slow
@pytest.mark.accel(1)
@pytest.mark.parametrize(
    'fixture_name, model_type, template, family, p1_budget',
    [
        ('tiny_qwen2_5', 'qwen2', 'qwen2_5', 'text_dense', DENSE_P1_BUDGET),
        ('tiny_qwen3_moe', 'qwen3_moe', 'qwen3', 'text_moe', P1_BUDGET),
        ('tiny_qwen3_5', 'qwen3_5', 'qwen3_5', 'text_dense', QWEN3_5_P1_BUDGET),
    ],
    ids=['dense', 'moe', 'qwen3_5'],
)
def test_refit_merged_round_trip_restores_consistency(request, tmp_path, fixture_name, model_type, template, family,
                                                      p1_budget):
    extra = ('--gdn-prefill-backend', 'triton') if model_type == 'qwen3_5' else ()
    result = _run_probe(request, tmp_path, fixture_name, model_type, template, family, 'refit', extra=extra)
    stages = result['stages']
    baseline = stages['baseline']['p1_mean_abs_avg']
    _assert_same_weight(stages['baseline'], family, p1_budget, has_media=False)
    for tag in ('lora_presync_1', 'lora_presync_2'):
        stage = stages[tag]
        assert stage['p1_mean_abs_avg'] >= max(5 * baseline, 0.05), (
            f'{family}: {tag} did not show the adapter drift: {stage["p1_mean_abs_avg"]} vs baseline {baseline}')
        assert stage['p1_mismatch_gt_0.1_tokens'] > 0
    for tag in ('post_sync_1', 'post_sync_2'):
        _assert_same_weight(stages[tag], family, p1_budget, has_media=False)
        assert stages[tag]['drift'] == 0
    assert [s['version'] for s in result['syncs']] == [1, 2]
    assert all(s['seconds'] > 0 for s in result['syncs'])
    assert result['lora_fill_1']['num_tensors'] > 0 and result['lora_fill_2']['num_tensors'] > 0


@pytest.mark.slow
@pytest.mark.accel(1)
def test_refit_lora_only_round_trip_restores_consistency(request, tmp_path):
    result = _run_probe(request, tmp_path, 'tiny_qwen2_5', 'qwen2', 'qwen2_5', 'text_dense', 'lora_only')
    stages = result['stages']
    baseline = stages['baseline']['p1_mean_abs_avg']
    _assert_same_weight(stages['baseline'], 'text_dense', DENSE_P1_BUDGET, has_media=False)
    for tag in ('lora_presync_1', 'lora_presync_2'):
        assert stages[tag]['p1_mean_abs_avg'] >= max(
            5 * baseline,
            0.05), (f'{tag} did not show the adapter drift: {stages[tag]["p1_mean_abs_avg"]} vs baseline {baseline}')
    for tag in ('post_sync_1', 'post_sync_2'):
        _assert_same_weight(stages[tag], 'text_dense', LORA_ONLY_P1_BUDGET, has_media=False)
        assert stages[tag]['drift'] == 0
    assert [s['version'] for s in result['syncs']] == [1, 2]
    assert all(s['base_sync_done'] for s in result['syncs'])
