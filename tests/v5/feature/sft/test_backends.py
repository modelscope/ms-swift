# Copyright (c) ModelScope Contributors. All rights reserved.
import os
import pytest

MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'
DATASET = 'AI-ModelScope/alpaca-gpt4-data-zh#20'

requires_gpu = pytest.mark.skipif(
    'CUDA_VISIBLE_DEVICES' not in os.environ and not os.environ.get('_FORCE_GPU'),
    reason='set CUDA_VISIBLE_DEVICES to run the e2e SFT tests')


def _sft_values(tmp_out, **overrides):
    """Minimal deterministic SFT settings shared by the legacy object and dev argv."""
    base = {
        'model': MODEL,
        'dataset': [DATASET],
        'max_length': 512,
        'max_steps': 3,
        'per_device_train_batch_size': 1,
        'gradient_accumulation_steps': 1,
        'learning_rate': 1e-4,
        'lr_scheduler_type': 'constant',
        'warmup_ratio': 0.0,
        'split_dataset_ratio': 0.0,
        'save_steps': 100,
        'logging_steps': 1,
        'seed': 42,
        'data_seed': 42,
        # Disable BOTH shuffle knobs so legacy and dev iterate the same natural order (legacy's HF
        # loader shuffles via train_dataloader_shuffle by default; dev's via dataset_shuffle).
        'dataset_shuffle': False,
        'train_dataloader_shuffle': False,
        'tuner_type': 'full',
        'add_version': False,
        'output_dir': str(tmp_out),
        'report_to': ['none'],
    }
    base.update(overrides)
    return base


def _build_sft_args(tmp_out, **overrides):
    """Build the object accepted by the legacy entry point."""
    from swift import SftArguments
    return SftArguments(**_sft_values(tmp_out, **overrides))


def _build_dev_argv(tmp_out, **overrides):
    """Build argv for the self-parsing dev entry point from the same settings."""
    values = _sft_values(tmp_out, **overrides)
    # Tracker setup is still fail-loud; logging_steps itself is consumed by the dev training loop.
    values.pop('report_to')
    # Pin parallel_spec='dp1': the ray default sizes the 'model' group by visible devices, while the
    # legacy entry runs in-process as ONE rank; both must take the same global batch.
    values.setdefault('parallel_spec', 'dp1')
    argv = []
    for name, value in values.items():
        argv.append(f'--{name}')
        items = value if isinstance(value, list) else [value]
        argv.extend(str(item).lower() if isinstance(item, bool) else str(item) for item in items)
    return argv


# Dev happy path (CLI -> run_sft -> checkpoint) runs to completion


@pytest.mark.slow
@requires_gpu
def test_dev_sft_happy_path_via_cli(tmp_path):
    """The full dev SFT assembly runs end-to-end and produces a self-describing checkpoint.

    Drives the CLI mapping (sft_main -> direct Config parsing -> run_sft) so this also guards the
    argv surface, not just run_sft's Python signature.
    """
    import json

    from swift.dev.cli.sft import sft_main

    out = tmp_path / 'dev_out'
    history = sft_main(_build_dev_argv(out, max_steps=3))

    # loss history: one record per optimizer step, readable (normalized) magnitude
    assert len(history) == 3, f'expected 3 optimizer steps, got {len(history)}'
    losses = [h['loss'] for h in history]
    # loss == loss is the NaN test (NaN != itself); not a typo.
    assert all(loss == loss for loss in losses), f'NaN in loss history: {losses}'
    assert all(0.0 < loss < 20.0 for loss in losses), f'loss not in normalized range: {losses}'
    assert all('grad_norm' in h for h in history), 'grad_norm missing from history'

    # final checkpoint + self-describing args.json (so `swift infer <ckpt>` needs no flags)
    ckpt = out / 'checkpoint-final'
    assert ckpt.is_dir(), f'no final checkpoint at {ckpt}'
    args_json = ckpt / 'args.json'
    assert args_json.is_file(), 'args.json not written'
    meta = json.loads(args_json.read_text())
    assert meta.get('model') == MODEL
    assert meta.get('template') == 'qwen2_5'
    assert meta.get('model_type'), 'model_type missing from args.json'


@pytest.mark.slow
@pytest.mark.skipif(os.getenv('SWIFT_NPU_CI') != '1', reason='requires a dedicated single-NPU runner')
@pytest.mark.parametrize('tuner', ['full', 'lora'])
def test_dev_sft_single_npu(tmp_path, tuner, assert_trained):
    """Verify that the V5 local optimizer actually applies gradients on the assigned NPU."""
    import math
    import torch
    from pathlib import Path
    from torch.optim.optimizer import register_optimizer_step_post_hook

    from swift.dev.cli import sft
    from tests.v5.tiny import TinyData, TinyModel

    root = Path(__file__).resolve().parents[4]
    assert Path(sft.__file__).resolve() == root / 'swift/dev/cli/sft.py'
    assert torch.npu.is_available() and torch.npu.device_count() == 1
    print(f'V5 source={sft.__file__}, NPU={torch.npu.get_device_name(0)}')
    model = TinyModel.build(tmp_path / 'model', num_hidden_layers=1)
    dataset = TinyData.sft(tmp_path / 'train.jsonl')
    out = tmp_path / 'out'
    argv = _build_dev_argv(
        out,
        model=model,
        tuner_type=tuner,
        task_type='causal_lm',
        model_type=TinyModel.MODEL_TYPE,
        template=TinyModel.TEMPLATE,
        dataset=[dataset],
        max_length=128,
        max_steps=1,
        dataloader_num_workers=0,
        mode='local',
        attn_impl='eager')
    steps = []

    def record_devices(optimizer, args, kwargs):
        steps.append(
            {p.grad.device.type
             for group in optimizer.param_groups
             for p in group['params'] if p.grad is not None})

    with register_optimizer_step_post_hook(record_devices):
        history = sft.sft_main(argv)
    torch.npu.synchronize()
    assert steps == [{'npu'}], steps
    assert len(history) == 1
    for key in ('loss', 'grad_norm'):
        assert math.isfinite(history[0][key]) and history[0][key] > 0, history
    assert_trained(history, out, 'causal_lm', max_loss=20.0)
    checkpoint = out / 'checkpoint-final'
    optimizer = torch.load(checkpoint / 'optimizer.pt', map_location='cpu', weights_only=True)
    assert optimizer['state']
    assert all(state['step'] == 1 for state in optimizer['state'].values())
    rng = torch.load(checkpoint / 'rng_state_rank_0.pt', map_location='cpu', weights_only=True)
    assert rng['device_type'] == 'npu'
    assert rng['device_rng_state'].numel() > 0
    print(f'tuner={tuner}, optimizer devices={steps}, history={history}')


# Legacy-vs-dev comparison (same argv)


def _legacy_step_losses(sft_args):
    """Run legacy sft_main and return the per-logging-step train losses in order."""
    from swift import sft_main as legacy_sft_main
    msg = legacy_sft_main(sft_args)
    losses = [rec['loss'] for rec in msg['log_history'] if 'loss' in rec]
    return losses


@pytest.mark.slow
@requires_gpu
def test_legacy_vs_dev_step1_loss_bit_close(tmp_path):
    """step-1 loss agrees between legacy Seq2SeqTrainer and the dev offline loop under bs=1/ga=1.

    At the first update GA/scheduler differences are not yet in play, so the two pipelines'
    first-step losses must match closely (allowing only fp/backend + sum-vs-mean-normalization
    noise on a single sequence). This is the strong "dev == legacy" evidence.
    """
    from swift.dev.cli.sft import sft_main as dev_sft_main

    common = {
        'max_steps': 1,
        'per_device_train_batch_size': 1,
        'gradient_accumulation_steps': 1,
        'lr_scheduler_type': 'constant',
        'warmup_ratio': 0.0
    }

    legacy_losses = _legacy_step_losses(_build_sft_args(tmp_path / 'legacy', **common))
    dev_history = dev_sft_main(_build_dev_argv(tmp_path / 'dev', **common))
    dev_losses = [h['loss'] for h in dev_history]

    assert legacy_losses, 'legacy produced no loss log'
    assert dev_losses, 'dev produced no loss'
    l0, d0 = legacy_losses[0], dev_losses[0]
    rel = abs(l0 - d0) / max(abs(l0), 1e-8)
    assert rel < 5e-3, f'step-1 loss mismatch: legacy={l0:.6f} dev={d0:.6f} rel={rel:.2e}'


@pytest.mark.slow
@requires_gpu
def test_legacy_vs_dev_multistep_trend(tmp_path):
    """Over several steps dev loss tracks legacy step-for-step (same natural-order samples).

    Absolute equality is NOT expected past step 1 (normalization/scheduler differences compound),
    so each step must stay close in relative terms; no monotone trend is demanded.
    """
    from swift.dev.cli.sft import sft_main as dev_sft_main

    common = {
        'max_steps': 5,
        'per_device_train_batch_size': 1,
        'gradient_accumulation_steps': 1,
        'lr_scheduler_type': 'constant',
        'warmup_ratio': 0.0,
        'learning_rate': 1e-4
    }

    legacy_losses = _legacy_step_losses(_build_sft_args(tmp_path / 'legacy', **common))
    dev_losses = [h['loss'] for h in dev_sft_main(_build_dev_argv(tmp_path / 'dev', **common))]

    assert len(legacy_losses) >= 3 and len(dev_losses) >= 3
    n = min(len(legacy_losses), len(dev_losses))
    # Per-step tracking within a relative band: step 1 (no update yet) must be tight; later steps
    # widen slightly as weight updates diverge but must not drift far.
    for i in range(n):
        rel = abs(dev_losses[i] - legacy_losses[i]) / max(abs(legacy_losses[i]), 1e-8)
        limit = 5e-3 if i == 0 else 0.15
        assert rel < limit, (f'step {i} loss drift: legacy={legacy_losses[i]:.4f} '
                             f'dev={dev_losses[i]:.4f} rel={rel:.2e} (limit {limit})')
