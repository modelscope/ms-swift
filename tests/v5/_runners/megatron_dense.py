# Copyright (c) ModelScope Contributors. All rights reserved.
"""Standalone torchrun entry: run ONE backend on a dense.sh-shaped Megatron LoRA config and dump
its per-step loss AND learning-rate trajectory.

Mirrors examples/megatron/lora/dense.sh (tp=2+SP, micro/global=16, warmup fraction, cosine+min_lr,
full/uniform/1 recompute, LoRA). Step-0 loss and the per-step lr curve are bit-level comparable;
the per-step loss trajectory is compared as an envelope (bf16 round-off diverges with depth).

Usage (under torchrun --nproc_per_node=2):
    python megatron_dense.py --backend {dev_cli|legacy} --out RESULT.json \
        --out_dir DIR --steps 50 [--model ID] [--dataset SPEC ...]

Writes {"backend", "losses", "lrs"} to --out on rank 0.
"""
import argparse
import json
import os

# 0.5B by default: the judgement criteria are about the argv->Config mapping, not model scale, so
# the cheap model is used to validate them; --model swaps in the 7B dense.sh uses for confirmation.
DEFAULT_MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'
# Named so the comparison test computes the epoch boundary from the SAME numbers; where the
# epoch ends decides where a step-for-step comparison stops being meaningful.
DEFAULT_DATASET_SIZE = 500
GLOBAL_BATCH_SIZE = 16
DEFAULT_DATASET = [f'AI-ModelScope/alpaca-gpt4-data-zh#{DEFAULT_DATASET_SIZE}']


def _dense_argv(model, datasets, out_dir, steps):
    """dense.sh's flags, with only the run-length knobs replaced.

    train_iters replaces dense.sh's num_train_epochs so both backends stop at exactly --steps
    (an epoch count would make the step budget depend on dataset size / packing and the two
    trajectories would have different lengths). Everything else is dense.sh verbatim.
    """
    argv = ['--model', model]
    argv += ['--dataset'] + list(datasets)
    argv += [
        '--save_safetensors',
        'true',
        # dense.sh's `--merge_lora false` is dropped: the dev CLI classifies it unsupported and
        # legacy's default is already False, so omitting it is a no-op for both.
        '--tuner_type',
        'lora',
        '--lora_rank',
        '8',
        '--lora_alpha',
        '32',
        '--target_modules',
        'all-linear',
        '--tensor_model_parallel_size',
        '2',
        '--sequence_parallel',
        'true',
        '--micro_batch_size',
        '16',
        '--global_batch_size',
        str(GLOBAL_BATCH_SIZE),
        '--recompute_granularity',
        'full',
        '--recompute_method',
        'uniform',
        '--recompute_num_layers',
        '1',
        '--finetune',
        'true',
        '--cross_entropy_loss_fusion',
        'true',
        '--lr',
        '1e-4',
        '--lr_warmup_fraction',
        '0.05',
        '--min_lr',
        '1e-5',
        '--train_iters',
        str(steps),
        '--output_dir',
        out_dir,
        '--add_version',
        'false',
        '--save_steps',
        '100000',
        '--logging_steps',
        '1',
        '--max_length',
        '2048',
        '--system',
        'You are a helpful assistant.',
        '--dataloader_num_workers',
        '4',
        '--no_save_optim',
        'true',
        '--no_save_rng',
        'true',
        '--dataset_num_proc',
        '4',
        '--model_author',
        'swift',
        '--model_name',
        'swift-robot',
        # Both sides iterate in the same order, so step-k sees the same samples on both.
        '--dataset_shuffle',
        'false',
        '--train_dataloader_shuffle',
        'false',
    ]
    return argv


def _run_dev_cli(model, datasets, out_dir, steps):
    """dev via swift.dev.cli.sft.sft_main --backend megatron (the argv -> Config mapping under test).

    lr is read off the Megatron optimizer after each step by patching StepState.record (dev's
    history carries no lr). DENSE_RUNNER_TRACE_SCHED=1 also dumps the scheduler's own state
    (num_steps / decay / warmup / min_lr) next to each sampled lr.
    """
    from swift.dev.cli.sft import sft_main as dev_megatron_sft_main
    from swift.dev.recipe.utils import StepState

    trace = os.environ.get('DENSE_RUNNER_TRACE_SCHED') == '1'
    lrs, sched_states = [], []
    orig_record = StepState.record

    def patched_record(self):
        orig_record(self)
        lrs.append(_read_lr_from_model(self.model))
        if trace:
            sched_states.append(_read_sched_state(self.model))

    StepState.record = patched_record
    try:
        history = dev_megatron_sft_main([
            *_dense_argv(model, datasets, out_dir, steps),
            '--backend',
            'megatron',
            # Launched under torchrun above: the training mode is local, not the ray default.
            '--mode',
            'local'
        ])
    finally:
        StepState.record = orig_record
    if trace and int(os.environ.get('RANK', '0')) == 0:
        print(f'SCHED_STATES(first3)={sched_states[:3]}', flush=True)
        print(f'SCHED_STATES(last2)={sched_states[-2:]}', flush=True)
    return [r['loss'] for r in history], lrs


def _read_sched_state(model):
    """The scheduler's counters plus every candidate lr read point, for attributing an lr mismatch.

    Megatron's distributed optimizer is a ChainedOptimizer: the scheduler writes lr into the param
    groups it was constructed over, not necessarily the outer wrapper's.
    """
    try:
        group = model.optimizer_group[model._get_default_group()]
        s, opt = group.lr_scheduler, group.optimizer
        if s is None:
            return None
        state = {
            'num_steps': s.num_steps,
            'decay': s.lr_decay_steps,
            'warmup': s.lr_warmup_steps,
            'min_lr': s.min_lr,
            'max_lr': s.max_lr
        }
        if opt is not None:
            state['sched_get_lr'] = round(float(s.get_lr(opt.param_groups[0])), 12)
            state['outer'] = sorted({round(float(pg['lr']), 12) for pg in opt.param_groups})
            # get_lr reads max_lr/min_lr off the PARAM GROUP first, so a group carrying its own
            # bounds overrides the scheduler's -- the difference between decaying to min_lr and to 0.
            state['pg_bounds'] = [(pg.get('max_lr'), pg.get('min_lr'), pg.get('lr_mult'), pg.get('is_decoupled_lr'))
                                  for pg in opt.param_groups]
            chained = getattr(opt, 'chained_optimizers', None)
            if chained:
                inner = {round(float(pg['lr']), 12) for co in chained for pg in co.param_groups}
                state['inner'] = sorted(inner)
        return state
    except Exception as e:
        return f'ERR:{e}'


def _read_lr_from_model(model):
    """Current lr as the SCHEDULER sees it, computed from its own state.

    NOT read off the outer optimizer.param_groups: a ChainedOptimizer wrapper lags/differs from
    what the scheduler wrote into the inner optimizers. get_lr(param_group) samples exactly the
    quantity legacy logs.
    """
    try:
        group = model.optimizer_group[model._get_default_group()]
        scheduler = group.lr_scheduler
        optimizer = group.optimizer
        if scheduler is None or optimizer is None:
            return None
        # get_lr takes the param_group (for its lr_mult / is_decoupled_lr handling).
        return float(scheduler.get_lr(optimizer.param_groups[0]))
    except Exception:
        return None


def _run_legacy(model, datasets, out_dir, steps):
    """legacy megatron_sft_main; loss/lr captured by patching BaseMegatronTrainer.on_log.

    legacy logs loss as [sum, count] (divide) and lr under 'learning_rate' (base.py:696, taken from
    param_group['lr']) -- the same quantity _read_lr_from_model pulls on the dev side.
    """
    losses, lrs = [], []
    from swift.megatron.trainers.base import BaseMegatronTrainer
    orig_on_log = BaseMegatronTrainer.on_log

    def patched_on_log(self, logs, prefix=''):
        v = logs.get('loss')
        if v is not None:
            losses.append(float(v[0] / v[1]) if hasattr(v, '__len__') and len(v) == 2 else float(v))
            lr = logs.get('learning_rate')
            lrs.append(float(lr) if lr is not None else None)
        return orig_on_log(self, logs, prefix)

    BaseMegatronTrainer.on_log = patched_on_log
    try:
        from swift.megatron import megatron_sft_main
        megatron_sft_main(_dense_argv(model, datasets, out_dir, steps))
    finally:
        BaseMegatronTrainer.on_log = orig_on_log
    return losses, lrs


def _cleanup_output_dir(out_dir: str) -> None:
    """Remove a finished run's output tree, best-effort.

    Only removes the directory this runner was told to write to; errors are swallowed so a
    cleanup failure never costs a succeeded measurement.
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
    parser.add_argument('--backend', choices=['dev_cli', 'legacy'], required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--out_dir', required=True)
    parser.add_argument('--steps', type=int, default=50)
    parser.add_argument('--model', default=DEFAULT_MODEL)
    parser.add_argument('--dataset', nargs='+', default=DEFAULT_DATASET)
    args = parser.parse_args()

    from modelscope import snapshot_download
    model_path = snapshot_download(args.model)

    if args.backend == 'dev_cli':
        losses, lrs = _run_dev_cli(model_path, args.dataset, args.out_dir, args.steps)
    else:
        losses, lrs = _run_legacy(model_path, args.dataset, args.out_dir, args.steps)

    if int(os.environ.get('RANK', '0')) == 0:
        with open(args.out, 'w') as f:
            json.dump({'backend': args.backend, 'losses': losses, 'lrs': lrs}, f)
        print(f'RUNNER_DONE backend={args.backend} n_loss={len(losses)} n_lr={len(lrs)}', flush=True)
        print(f'  losses[:5]={losses[:5]}', flush=True)
        print(f'  lrs[:5]={lrs[:5]}', flush=True)
        # Drop the multi-GB checkpoint now that the numbers are on disk (back-to-back runs can fill
        # /tmp); deleting here keeps the save path under test. Ordered after the json dump on purpose.
        _cleanup_output_dir(args.out_dir)


if __name__ == '__main__':
    main()
