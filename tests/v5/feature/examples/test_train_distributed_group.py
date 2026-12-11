# Copyright (c) ModelScope Contributors. All rights reserved.
import os
import pytest
import signal
import subprocess
import sys

from tests.v5.feature.examples.conftest import MODEL_INSTRUCT, assert_smoke

pytestmark = [pytest.mark.slow, pytest.mark.accel(2)]


def _launch(cmd, env, *, timeout=1200):
    """Bounded subprocess launch with the caller's env; kills the process group on timeout because
    torchrun's worker grandchildren inherit the pipes, so a plain timeout never fires."""
    proc = subprocess.Popen(
        cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as expired:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        out, err = proc.communicate()
        raise AssertionError(f'subprocess exceeded {timeout}s and was killed. '
                             f'stderr tail:\n{err[-3000:]}') from expired
    return proc.returncode, out, err


@pytest.mark.multi_device
def test_multi_gpu_torchrun_example_smokes(tmp_path, sft_rows):
    """``swift sft`` with NPROC_PER_NODE=2 relaunches under torchrun with ``--parallel_spec dp2``;
    the exit code and landed checkpoint cover routing, rendezvous, both ranks and the final save."""
    out_dir = str(tmp_path / 'mg_torchrun_out')
    argv = [
        '--mode',
        'local',
        '--model',
        MODEL_INSTRUCT,
        '--task_type',
        'causal_lm',
        '--torch_dtype',
        'bfloat16',
        '--attn_impl',
        'flash_attention_2',
        '--dataset',
        sft_rows,
        '--tuner',
        'lora',
        '--lora_rank',
        '8',
        '--lora_alpha',
        '32',
        '--target_modules',
        'all-linear',
        '--parallel_spec',
        'dp2',
        '--max_steps',
        '3',
        '--per_device_train_batch_size',
        '2',
        '--gradient_accumulation_steps',
        '4',
        '--learning_rate',
        '1e-4',
        '--lr_scheduler',
        'cosine',
        '--warmup_ratio',
        '0.05',
        '--max_length',
        '2048',
        '--logging_steps',
        '1',
        '--save_steps',
        '100',
        '--output_dir',
        out_dir,
        '--report_to',
        'none',
    ]
    env = dict(os.environ)
    env.update({
        'USE_SWIFT_V5': '1',
        'NPROC_PER_NODE': '2',
        'CUDA_VISIBLE_DEVICES': os.environ.get('CUDA_VISIBLE_DEVICES', '0,1'),
    })
    returncode, out, err = _launch([sys.executable, '-m', 'swift.cli.main', 'sft', *argv], env)
    assert returncode == 0, f'swift sft relaunch failed. stdout tail:\n{out[-2000:]}\nstderr tail:\n{err[-3000:]}'
    # The relaunch really happened (the printed run-sh line is torch.distributed.run), and the
    # final checkpoint landed with weights.
    assert 'torch.distributed.run' in out, f'no torchrun relaunch in output: {out[-500:]}'
    import glob as _glob
    finals = sorted(_glob.glob(os.path.join(out_dir, 'v*', 'checkpoint-final')))
    assert finals, f'no final checkpoint under {out_dir}'


@pytest.mark.multi_device
def test_multi_gpu_ray_example_smokes(tmp_path, sft_rows):
    """``--mode ray --parallel_spec dp2`` in-process Ray driver, argv verbatim
    (per_device_train_batch_size 2 >= dp 2, as the script pins)."""
    out_dir = str(tmp_path / 'mg_ray_out')
    from swift.dev.cli.sft import sft_main
    history = sft_main([
        '--model',
        MODEL_INSTRUCT,
        '--task_type',
        'causal_lm',
        '--torch_dtype',
        'bfloat16',
        '--attn_impl',
        'flash_attention_2',
        '--dataset',
        sft_rows,
        '--tuner',
        'lora',
        '--lora_rank',
        '8',
        '--lora_alpha',
        '32',
        '--target_modules',
        'all-linear',
        '--mode',
        'ray',
        '--parallel_spec',
        'dp2',
        '--max_steps',
        '3',
        '--per_device_train_batch_size',
        '2',
        '--gradient_accumulation_steps',
        '4',
        '--learning_rate',
        '1e-4',
        '--lr_scheduler',
        'cosine',
        '--warmup_ratio',
        '0.05',
        '--max_length',
        '2048',
        '--logging_steps',
        '1',
        '--save_steps',
        '100',
        '--output_dir',
        out_dir,
        '--report_to',
        'none',
    ])
    assert_smoke(history, out_dir, 'causal_lm')
    # Tear the ray session down so later modules in the same pytest process start clean.
    try:
        import ray
        ray.shutdown()
    except Exception:  # noqa: BLE001 -- best-effort cleanup only
        pass
