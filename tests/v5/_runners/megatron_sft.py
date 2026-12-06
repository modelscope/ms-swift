# Copyright (c) ModelScope Contributors. All rights reserved.

"""Standalone torchrun entry: runs ONE Megatron SFT backend (dev|dev_cli|legacy) and writes
{"backend", "losses"} to --out on rank 0. Each backend needs its own process: leftover
Megatron/TransformerEngine global state NaN-poisons a second run in the same process.
"""
import argparse
import json
import os

MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'


def _model_path():
    from modelscope import snapshot_download
    return snapshot_download(MODEL)


def _run_dev(data_path, out_dir, steps, lr):
    """dev-Megatron via run_sft(mode='local'), no checkpoint (_save_final=False)."""
    from modelscope import snapshot_download

    from swift.dev.config import (CheckpointConfig, DatasetConfig, DistributedConfig, ModelConfig, TemplateConfig,
                                   TrainConfig)
    from swift.dev.recipe.sft.run_sft import run_sft

    model_path = snapshot_download(MODEL)
    history = run_sft(
        # bf16 matches legacy's production dtype; model_type is explicit because the loader's
        # reverse lookup is ambiguous for a local Qwen2.5 dense dir without a hub id.
        ModelConfig(model=model_path, model_type='qwen2', torch_dtype='bfloat16'),
        TemplateConfig(template='qwen2_5', max_length=512),
        DatasetConfig(dataset=[data_path], dataset_shuffle=False),
        # bs=1/ga=1 makes the first-step loss directly comparable across pipelines. No optim=:
        # it is HF-only and validate_configs rejects non-default values on the Megatron backend.
        TrainConfig(
            learning_rate=lr,
            lr_scheduler='constant',
            warmup_ratio=0.0,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=1,
            max_steps=steps,
            max_grad_norm=1.0),
        DistributedConfig(
            backend='megatron',
            bridge_backend='mcore-bridge',
            mode='local',
            nproc_per_node=int(os.environ.get('WORLD_SIZE', '2'))),
        CheckpointConfig(),
        output_dir=out_dir,
        _save_final=False)
    return [r['loss'] for r in history]


def _dev_cli_argv(data_path, out_dir, steps, lr):
    """Megatron CLI argv shared by the dev CLI and legacy so both parse identical flags.

    global_batch_size=WORLD_SIZE with micro_batch_size=1 derives GA=1. --tuner_type full must be
    pinned on both sides: legacy defaults to full while the dev CLI defaults to LoRA.
    """
    world_size = os.environ.get('WORLD_SIZE', '2')
    return [
        '--model',
        _model_path(),
        '--model_type',
        'qwen2',
        '--tuner_type',
        'full',
        '--dataset',
        data_path,
        '--template',
        'qwen2_5',
        '--max_length',
        '512',
        '--train_iters',
        str(steps),
        '--micro_batch_size',
        '1',
        '--global_batch_size',
        str(int(world_size)),
        '--lr',
        str(lr),
        '--lr_decay_style',
        'constant',
        '--min_lr',
        str(lr),
        '--tensor_model_parallel_size',
        '1',
        '--pipeline_model_parallel_size',
        '1',
        '--no_save_optim',
        'true',
        '--no_save_rng',
        'true',
        '--finetune',
        'true',
        '--dataset_shuffle',
        'false',
        '--train_dataloader_shuffle',
        'false',
        '--output_dir',
        out_dir,
        '--add_version',
        'false',
        '--save_steps',
        '100000',
        '--logging_steps',
        '1',
    ]


def _run_dev_cli(data_path, out_dir, steps, lr):
    """dev-Megatron driven through the CLI, exercising the argv -> Config mapping on the real
    parser; kept separate from _run_dev so mapping bugs and Megatron-path bugs stay distinguishable.
    """
    from swift.dev.cli.sft import sft_main as dev_megatron_sft_main

    # --mode local is dev-only, appended here (legacy also parses _dev_cli_argv); backends default
    # to mode=ray, which refuses a torchrun start.
    history = dev_megatron_sft_main([*_dev_cli_argv(data_path, out_dir, steps, lr),
                                     '--backend', 'megatron', '--mode', 'local'])
    return [r['loss'] for r in history]


def _run_legacy(data_path, out_dir, steps, lr):
    """legacy megatron_sft_main; per-step loss captured by patching BaseMegatronTrainer.on_log
    (legacy exposes no returnable log_history). loss is logged as [sum, count] -> divide."""
    captured = []
    from swift.megatron.trainers.base import BaseMegatronTrainer
    orig_on_log = BaseMegatronTrainer.on_log

    def patched_on_log(self, logs, prefix=''):
        v = logs.get('loss')
        if v is not None:
            captured.append(float(v[0] / v[1]) if hasattr(v, '__len__') and len(v) == 2 else float(v))
        return orig_on_log(self, logs, prefix)

    BaseMegatronTrainer.on_log = patched_on_log
    try:
        from modelscope import snapshot_download

        from swift.megatron import megatron_sft_main
        model_path = snapshot_download(MODEL)
        megatron_sft_main([
            '--model',
            model_path,
            '--model_type',
            'qwen2',
            # Same explicit full-parameter pin as _dev_cli_argv (legacy's own default is 'full';
            # pinned so both sides parse the identical flag rather than relying on defaults).
            '--tuner_type',
            'full',
            '--dataset',
            data_path,
            '--template',
            'qwen2_5',
            '--max_length',
            '512',
            '--train_iters',
            str(steps),
            '--micro_batch_size',
            '1',
            '--global_batch_size',
            str(int(os.environ.get('WORLD_SIZE', '2'))),
            '--lr',
            str(lr),
            '--lr_decay_style',
            'constant',
            '--min_lr',
            str(lr),
            '--tensor_model_parallel_size',
            '1',
            '--pipeline_model_parallel_size',
            '1',
            # bf16 is megatron's production dtype (Qwen2.5 default): legacy auto-picks it without a
            # precision flag, so this compares the production path.
            '--no_save_optim',
            'true',
            '--no_save_rng',
            'true',
            # finetune=True: load the pretrained HF weights (converted to mcore) instead of random init.
            '--finetune',
            'true',
            # Disable both shuffle knobs so legacy iterates in the same natural order as dev;
            # otherwise the step-1 loss mismatch would be a test-setup artifact.
            '--dataset_shuffle',
            'false',
            '--train_dataloader_shuffle',
            'false',
            '--output_dir',
            out_dir,
            '--add_version',
            'false',
            '--save_steps',
            '100000',
            '--logging_steps',
            '1',
        ])
    finally:
        BaseMegatronTrainer.on_log = orig_on_log
    return captured


def _cleanup_output_dir(out_dir: str) -> None:
    """Best-effort removal of a finished run's GB-scale output tree (avoids filling /tmp).

    Runs after the result json and never raises, so a cleanup failure cannot cost a measurement.
    """
    import shutil

    if not out_dir or not os.path.isdir(out_dir):
        return
    try:
        shutil.rmtree(out_dir)
        print(f'  cleaned up {out_dir}', flush=True)
    except OSError as e:
        print(f'  WARNING: could not clean up {out_dir}: {e}', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--backend', choices=['dev', 'dev_cli', 'legacy'], required=True)
    parser.add_argument('--data', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--out_dir', required=True)
    parser.add_argument('--steps', type=int, default=3)
    parser.add_argument('--lr', type=float, default=1e-5)
    args = parser.parse_args()

    if args.backend == 'dev':
        losses = _run_dev(args.data, args.out_dir, args.steps, args.lr)
    elif args.backend == 'dev_cli':
        losses = _run_dev_cli(args.data, args.out_dir, args.steps, args.lr)
    else:
        losses = _run_legacy(args.data, args.out_dir, args.steps, args.lr)

    if int(os.environ.get('RANK', '0')) == 0:
        with open(args.out, 'w') as f:
            json.dump({'backend': args.backend, 'losses': losses}, f)
        print(f'RUNNER_DONE backend={args.backend} losses={losses}', flush=True)
        _cleanup_output_dir(args.out_dir)


if __name__ == '__main__':
    main()
