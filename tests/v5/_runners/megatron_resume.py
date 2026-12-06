# Copyright (c) ModelScope Contributors. All rights reserved.

"""Torchrun entry for one phase (A/B/cont/resume_cont) of the Megatron save/resume test.

Writes {"phase", "losses", "weights_path", "optim_dir"} to --out on rank 0.
"""
import argparse
import json
import os
import torch

MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'

# Fixed single-sample microbatch list (GA == len(inputs)); identical every step so the run is
# deterministic and the interrupt-vs-continuous comparison is apples-to-apples.
_IDS = list(range(10, 26))
_LABELS = ([-100] * 8 + _IDS[8:])[1:] + [-100]
_POS = list(range(len(_IDS)))
_MICRO = [{
    'input_ids': _IDS,
    'labels': _LABELS,
    'position_ids': _POS
}, {
    'input_ids': _IDS,
    'labels': _LABELS,
    'position_ids': _POS
}]


def _build(seed):
    import twinkle
    from modelscope import snapshot_download
    from twinkle import DeviceMesh

    from twinkle.model.megatron import MegatronModel

    twinkle.initialize(mode='local')
    ws = int(os.environ.get('WORLD_SIZE', '2'))
    mesh = DeviceMesh.from_sizes(world_size=ws, dp_size=ws)
    model_path = snapshot_download(MODEL)
    torch.manual_seed(seed)
    # fp32 (mixed_precision='no'): the bit-exact 0-diff weight gate needs full precision; bf16 save
    # rounding would blur the complete-vs-incomplete-restore signal.
    m = MegatronModel(
        model_id=model_path,
        device_mesh=mesh,
        mixed_precision='no',
        bridge_backend='mcore-bridge',
        use_distributed_optimizer=True)
    # lr=1e-6 keeps the toy single-sample loss smooth; a larger lr oscillates and amplifies fp32
    # last-bit noise, making the interrupt-vs-continuous diff unattributable.
    m.set_optimizer('Adam', lr=1e-6)
    return m


def _train(m, n_steps):
    losses = []
    for _ in range(n_steps):
        m.forward_backward(inputs=_MICRO, micro_batch_size=1)
        m.clip_grad_and_step(max_grad_norm=1.0)
        metrics = m.calculate_metric(is_training=True)
        losses.append(float(metrics['loss']) if metrics.get('loss') is not None else float('nan'))
    return losses


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=['A', 'B', 'cont', 'resume_cont'], required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--out_dir', required=True)
    parser.add_argument('--resume_from', default=None)
    parser.add_argument('--steps', type=int, default=2)
    args = parser.parse_args()

    if args.phase == 'A':
        m = _build(seed=0)
        losses = _train(m, args.steps)
    elif args.phase == 'B':
        m = _build(seed=999)  # different init: a complete resume must overwrite it entirely
        m.resume_from_checkpoint(args.resume_from)
        losses = _train(m, 0)  # 0 steps: weights are a pure restore-copy -> must be bit-exact to A
    elif args.phase == 'cont':
        m = _build(seed=0)
        losses = _train(m, 2 * args.steps)  # continuous reference trajectory
    else:  # resume_cont
        m = _build(seed=0)
        m.resume_from_checkpoint(args.resume_from)
        losses = _train(m, args.steps)  # resume A (already steps) then steps more -> interrupt path

    name = f'ckpt-{args.phase}'
    m.save(name=name, output_dir=args.out_dir, save_optimizer=True)
    ckpt_dir = os.path.join(args.out_dir, name)

    if int(os.environ.get('RANK', '0')) == 0:
        # locate the optimizer dist-ckpt iter dir (iter_XXXXXXX/) written by _save_mcore_optimizer.
        optim_dir = None
        for d in sorted(os.listdir(ckpt_dir)):
            if d.startswith('iter_') and os.path.isdir(os.path.join(ckpt_dir, d)):
                optim_dir = os.path.join(ckpt_dir, d)
        weights_path = os.path.join(ckpt_dir, 'model.safetensors')
        with open(args.out, 'w') as f:
            json.dump({'phase': args.phase, 'losses': losses, 'weights_path': weights_path, 'optim_dir': optim_dir}, f)
        print(f'RESUME_RUNNER_DONE phase={args.phase} losses={losses}', flush=True)


if __name__ == '__main__':
    main()
