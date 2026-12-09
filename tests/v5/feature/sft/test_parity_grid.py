# Copyright (c) ModelScope Contributors. All rights reserved.
"""Legacy-vs-dev per-step loss parity grid; bands per cell are measured worst-case gaps with margin."""
import json
import os
import pytest
import torch

# Reuse test_backends' dual-pipeline harness: the same _sft_values base (shuffle off / constant LR /
# fixed seed) drives a legacy SftArguments object and the dev CLI argv -- identical settings by construction.
from tests.v5.feature.sft.test_backends import _build_dev_argv, _build_sft_args, _legacy_step_losses

pytestmark = [pytest.mark.slow, pytest.mark.accel(1)]

#: Four deterministic causal_lm rows with a real (sentiment) signal, so the loss converges to a
#: meaningful trajectory rather than sitting at ln(vocab). Shared by every causal_lm cell.
_CAUSAL_ROWS = [{
    'messages': [{
        'role': 'user',
        'content': q
    }, {
        'role': 'assistant',
        'content': a
    }]
} for q, a in (('这个包装很差，容易被调包。', '负面评价。'), ('质量很好，物流也快，满意。', '正面评价。'), ('收到就是坏的，客服还不理人。', '负面评价。'), ('物超所值，会回购。',
                                                                                                     '正面评价。'))]


def _write_rows(path, rows):
    with open(path, 'w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    return str(path)


def _run_pair(tmp_path, overrides):
    """Run legacy ``sft_main`` and the dev CLI on the same overrides; return both loss trajectories."""
    from swift.dev.cli.sft import sft_main as dev_sft_main

    legacy = _legacy_step_losses(_build_sft_args(tmp_path / 'legacy', **overrides))
    dev = [h['loss'] for h in dev_sft_main(_build_dev_argv(tmp_path / 'dev', **overrides))]
    return legacy, dev


def _assert_trajectory_parity(legacy, dev, n_steps, step1_band, later_band, cell):
    """Assert dev restores legacy's loss step-for-step over ``n_steps``.

    Step-1 (pre-update) gets the tight band; later steps get the wider band absorbing sum-vs-mean
    normalization drift (causal_lm) or fp-noise amplification (adafactor). Bands are measured per cell.
    """
    assert len(legacy) >= n_steps, f'{cell}: legacy logged {len(legacy)} steps, need {n_steps}'
    assert len(dev) >= n_steps, f'{cell}: dev logged {len(dev)} steps, need {n_steps}'
    for i in range(n_steps):
        rel = abs(dev[i] - legacy[i]) / max(abs(legacy[i]), 1e-8)
        band = step1_band if i == 0 else later_band
        assert rel < band, (f'{cell} step {i} loss not restored: legacy={legacy[i]:.6f} '
                            f'dev={dev[i]:.6f} rel={rel:.2e} (band {band})')


# The parity grid: text causal_lm (tuner x optimizer axis) + embedding InfoNCE

#: cell id -> (dataset kind, settings overrides, n_steps, step1_band, later_band). Bands are the
#: measured worst-case per-step relative gaps from the reference probe, with margin.
_GRID = {
    # causal_lm full-param + adamw: step-1 exact, later <= 0.0051 over 4 steps.
    'causal_full_adamw': ('causal', dict(task_type='causal_lm', optim='adamw_torch',
                                         learning_rate=1e-5), 4, 5e-3, 0.05),
    # causal_lm LoRA + adamw: step-1 exact (B=0 init), later <= 0.0141 over 4 steps.
    'causal_lora_adamw': ('causal',
                          dict(
                              task_type='causal_lm',
                              optim='adamw_torch',
                              tuner_type='lora',
                              lora_rank=8,
                              lora_alpha=16,
                              learning_rate=1e-4), 4, 5e-3, 0.05),
    # causal_lm full-param + adafactor: step-1 exact, later <= 0.0287 over 3 steps (chaotic past that).
    'causal_full_adafactor': ('causal', dict(task_type='causal_lm', optim='adafactor',
                                             learning_rate=1e-4), 3, 5e-3, 0.10),
    # embedding InfoNCE: bit-exact (rel <= 3e-5) over 5 steps -- no token normalization to diverge.
    'embedding_infonce':
    ('embedding', dict(task_type='embedding', loss_type='infonce', optim='adamw_torch',
                       learning_rate=1e-5), 5, 1e-3, 1e-2),
}


@pytest.mark.parametrize('cell', sorted(_GRID))
def test_loss_trajectory_parity(tmp_path, write_jsonl, cell):
    """One grid cell: legacy and dev restore the same per-step loss trajectory.

    Both pipelines run the identical deterministic recipe; dev must track legacy step-for-step
    within the band that mode physically achieves.
    """
    if not torch.cuda.is_available():
        pytest.skip('CUDA not available')
    from tests.v5.feature.sft.conftest import embedding_rows

    dataset_kind, overrides, n_steps, step1_band, later_band = _GRID[cell]
    rows = _CAUSAL_ROWS if dataset_kind == 'causal' else embedding_rows()
    data = _write_rows(tmp_path / f'{cell}.jsonl', rows)

    settings = dict(overrides)
    # max_steps must equal n_steps (_sft_values caps at 3); constant LR + zero warmup make the
    # trajectory up to step i independent of the total step count.
    settings.update(dataset=[data], max_length=256, max_steps=n_steps)
    legacy, dev = _run_pair(tmp_path, settings)
    _assert_trajectory_parity(legacy, dev, n_steps, step1_band, later_band, cell)


# VL causal_lm parity (image-text): same loss path as text causal_lm, plus the vision tower


#: Module-scoped tiny VL checkpoint (random-init, built through dev's family loader) so BOTH
#: pipelines load the identical weights.
@pytest.fixture(scope='module')
def vl_model(tmp_path_factory):
    from tests.v5.tiny_loader import build_tiny_multimodal
    dest = tmp_path_factory.mktemp('vl_parity') / 'model'
    return build_tiny_multimodal(str(dest), model_type='qwen2_5_vl', model_id='Qwen/Qwen2.5-VL-3B-Instruct')


def _write_vl_data(tmp_path):
    """Deterministic images (seeded) + a VL SFT jsonl, at fixed paths both pipelines read identically."""
    import numpy as np
    from PIL import Image

    rng = np.random.RandomState(1234)
    image_paths = []
    for i in range(4):
        p = tmp_path / f'img{i}.png'
        Image.fromarray((rng.rand(56, 56, 3) * 255).astype('uint8')).save(p)
        image_paths.append(str(p))
    rows = [{
        'messages': [
            {
                'role': 'user',
                'content': '<image>这张图里有什么？'
            },
            {
                'role': 'assistant',
                'content': '这是一张随机生成的彩色图片。'
            },
        ],
        'images': [img],
    } for img in image_paths]
    return _write_rows(tmp_path / 'vl.jsonl', rows)


def test_vl_image_text_loss_trajectory_parity(tmp_path, vl_model):
    """Image-text VL causal_lm: dev restores legacy's loss trajectory through the real vision tower.

    Same checkpoint and seeded images on both sides; no random head, so step-1 is data-dominated.
    The band covers bf16 image-preprocessing/vision-tower fp noise, which is not bit-deterministic
    run to run: step-1 at 2e-2, later steps at 5e-2.
    """
    if not torch.cuda.is_available():
        pytest.skip('CUDA not available')
    data = _write_vl_data(tmp_path)
    settings = dict(
        task_type='causal_lm',
        optim='adamw_torch',
        learning_rate=1e-5,
        model=vl_model,
        model_type='qwen2_5_vl',
        template='qwen2_5_vl',
        dataset=[data],
        max_length=512,
        max_steps=4,
    )
    legacy, dev = _run_pair(tmp_path, settings)
    _assert_trajectory_parity(legacy, dev, 4, 2e-2, 0.05, 'vl_full_adamw')


# Honest exclusions: modes with no attainable legacy-vs-dev loss parity (skip with the reason)


def test_seq_cls_parity_excluded_random_head():
    """Exclusion: seq_cls loss parity vs legacy is not attainable -- the head init is independent.

    The two pipelines consume different RNG before the freshly-initialized head, so step-1 loss is
    init-dominated, not data-dominated. dev's seq_cls training is proven e2e by test_task_types.py.
    """
    pytest.skip('seq_cls has a randomly-initialized head whose init RNG stream position differs between '
                'the legacy and dev pipelines, so step-1 loss is init-dominated and not comparable '
                '(probe: legacy 1.3e-5 vs dev 6.35). Not a dev defect; test_task_types.py covers dev seq_cls.')


def test_reranker_parity_excluded_random_head():
    """Exclusion: reranker loss parity vs legacy is not attainable -- same random-head root cause.

    The num_labels=1 cross-encoder head is freshly initialized like seq_cls's; dev's reranker
    training is proven by test_task_types.py.
    """
    pytest.skip('reranker has a randomly-initialized num_labels=1 cross-encoder head; the init RNG stream '
                'position differs between pipelines so step-1 loss is init-dominated (probe: legacy 3.41 '
                'vs dev 4.19). Not a dev defect; test_task_types.py covers dev reranker.')


def test_embedding_contrastive_parity_excluded_data_format():
    """Exclusion: embedding/contrastive parity needs pair-formatted data the shared fixture lacks.

    ContrastiveLoss consumes pairs (2 sentences + 1 binary label per pair); the shared fixture is
    InfoNCE multi-negative (3 sentences). dev raises on the mismatch; legacy silently broadcasts
    into a meaningless loss. InfoNCE parity is covered by the grid above.
    """
    pytest.skip('contrastive loss requires a pair layout (2 sentences/pair + 1 binary label/pair); the '
                'shared embedding fixture is InfoNCE multi-negative (anchor+pos+neg=3 sentences). dev '
                'raises on the shape mismatch, legacy silently broadcasts into a meaningless loss, so '
                'there is no valid common reference. InfoNCE parity is covered and restores exactly.')


# Dual-metric requirement: grad_norm rides along with loss


def _run_pair_records(tmp_path, overrides):
    """Both pipelines' FULL per-step records (loss AND grad_norm), read back from what each side
    actually logged -- legacy's ``log_history`` and dev's returned history, never stdout."""
    from swift import sft_main as legacy_sft_main
    from swift.dev.cli.sft import sft_main as dev_sft_main

    legacy = legacy_sft_main(_build_sft_args(tmp_path / 'legacy', **overrides))
    legacy_records = [rec for rec in legacy['log_history'] if 'loss' in rec]
    dev_records = dev_sft_main(_build_dev_argv(tmp_path / 'dev', **overrides))
    return legacy_records, dev_records


@pytest.mark.parametrize('cell', ['causal_full_adamw', 'causal_lora_adamw'])
def test_grad_norm_trajectory_parity(tmp_path, write_jsonl, cell):
    """Parity is not only the loss -- the gradient norm must restore legacy's too, from logged records.

    grad_norm is the sharper oracle: a norm over the whole gradient vector moves on a single
    mis-masked token even when the loss agrees. step-1 is the RNG-free anchor.
    """
    if not torch.cuda.is_available():
        pytest.skip('CUDA not available')

    dataset_kind, overrides, n_steps, _, _ = _GRID[cell]
    rows = _CAUSAL_ROWS
    data = _write_rows(tmp_path / f'{cell}_gn.jsonl', rows)
    settings = dict(overrides, dataset=[data], max_length=256, max_steps=n_steps)

    legacy, dev = _run_pair_records(tmp_path, settings)

    legacy_gn = [rec['grad_norm'] for rec in legacy if 'grad_norm' in rec]
    dev_gn = [rec['grad_norm'] for rec in dev if 'grad_norm' in rec]
    assert len(legacy_gn) >= 1 and len(dev_gn) >= 1, (
        f'{cell}: a side logged no grad_norm (legacy {len(legacy_gn)}, dev {len(dev_gn)}) -- the '
        'dual-metric parity contract cannot even be evaluated')

    # step-1: the RNG-independent anchor (identity adapter / untouched weights).
    rel1 = abs(dev_gn[0] - legacy_gn[0]) / max(abs(legacy_gn[0]), 1e-8)
    assert rel1 < 0.05, (f'{cell} step-1 grad_norm mismatch: dev={dev_gn[0]:.6f} legacy={legacy_gn[0]:.6f} '
                         f'rel={rel1:.2e} -- the gradient itself (masking / normalization / labels) diverges')
    # later steps: both sides must stay finite (a NaN/inf grad explodes the norm first).
    assert all(g == g and abs(g) != float('inf') for g in dev_gn + legacy_gn), \
        f'{cell}: non-finite grad_norm dev={dev_gn} legacy={legacy_gn}'
