# Copyright (c) ModelScope Contributors. All rights reserved.
"""Standalone entry that runs ONE dev transformers-backend SFT shape and reports what it measured.

Run twice over the same two samples: --shape dp2 under torchrun (one sample per rank) and
--shape single in one process; a correct dp2 run reports the single-process global token-weighted
mean. Each rank writes ``{out}.rank{RANK}.json`` with its loss trajectory and dp plumbing facts.

Usage:
    python hf_dp.py --shape {dp2|single} --data DATA.jsonl --out RESULT.json --out_dir DIR
"""
import argparse
import json
import os
from contextlib import contextmanager, nullcontext
from unittest.mock import patch

MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'


def _run(shape, data_path, out_dir, npu_tuner):
    """run_sft on the transformers backend, returning the trajectory + the model's dp plumbing.

    build_model is wrapped (module attribute, imported at call time) to capture the model run_sft
    builds -- the only place the mesh/dp-group facts can be read.
    """
    from modelscope import snapshot_download

    import swift.dev.builder as builders
    from swift.dev.config import (CheckpointConfig, DatasetConfig, DistributedConfig, ModelConfig, TemplateConfig,
                                  TrainConfig, TunerConfig)
    from swift.dev.recipe.sft.run_sft import run_sft

    captured = {}
    orig_build_model = builders.build_model

    def capturing_build_model(*args, **kwargs):
        model = orig_build_model(*args, **kwargs)
        captured['model'] = model
        return model

    probe = _check_npu_update(captured, shape, npu_tuner) if npu_tuner else nullcontext()
    with patch.object(builders, 'build_model', capturing_build_model), probe:
        history = run_sft(
            ModelConfig(model=snapshot_download(MODEL), torch_dtype='bfloat16'),
            TemplateConfig(template='qwen2_5', max_length=512),
            DatasetConfig(dataset=[data_path], dataset_shuffle=False),
            # One optimizer step on untouched initial weights; dp2 puts one sample per rank (bs=1
            # x 2 ranks), single puts both in one batch (bs=2) -- the same two samples either way.
            TrainConfig(
                learning_rate=1e-5,
                lr_scheduler='constant',
                warmup_ratio=0.0,
                per_device_train_batch_size=(1 if shape == 'dp2' else 2),
                gradient_accumulation_steps=1,
                max_steps=1),
            DistributedConfig(mode='local'),
            CheckpointConfig(),
            tuner_config=TunerConfig(tuner=npu_tuner or 'lora'),
            output_dir=out_dir,
            _save_final=False)

    model = captured['model']
    mesh = model.device_mesh
    group = model.optimizer_group[model.active_group]
    return {
        'shape': shape,
        'device': captured.get('device'),
        'rank': int(os.environ.get('RANK', '0')),
        'grad_norms': [r['grad_norm'] for r in history],
        'losses': [r['loss'] for r in history],
        'device_mesh_present': mesh is not None,
        'dp_world_size': mesh._get_dp_fsdp_world_size() if mesh is not None else None,
        'dp_group_present': group._dp_group is not None,
    }


@contextmanager
def _check_npu_update(captured, shape, tuner):
    """Verify the training process group and the first query projection's optimizer update."""
    import torch
    import torch.distributed as dist
    from torch.optim.optimizer import register_optimizer_step_post_hook, register_optimizer_step_pre_hook

    rank = int(os.environ.get('LOCAL_RANK', '0'))
    device = torch.device('npu', rank)
    steps = []
    target = 'q_proj.lora_B.' if tuner == 'lora' else 'q_proj.weight'

    def before_step(optimizer, args, kwargs):
        grads = [p.grad for g in optimizer.param_groups for p in g['params'] if p.grad is not None]
        assert {g.device for g in grads} == {device}
        if shape == 'dp2':
            assert dist.get_backend() == 'hccl' and dist.get_world_size() == 2
            total = torch.tensor([rank + 1], device=device, dtype=torch.int32)
            dist.all_reduce(total)
            assert total.item() == 3
        # LoRA B starts at zero and receives a gradient on step one, unlike LoRA A.
        model = captured['model'].model
        param = next(p for name, p in model.named_parameters() if target in name and p.requires_grad)
        assert param.grad is not None and param.device == device
        steps.append((param, param.detach().clone()))

    def after_step(optimizer, args, kwargs):
        param, before = steps[-1]
        assert not torch.equal(param, before), f'{target} did not change'
        if shape == 'dp2':
            reference = param.detach().clone()
            dist.broadcast(reference, src=0)
            assert torch.equal(param, reference), f'{target} differs across ranks'

    with register_optimizer_step_pre_hook(before_step), register_optimizer_step_post_hook(after_step):
        yield
    assert len(steps) == 1
    captured['device'] = str(device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--shape', choices=['dp2', 'single'], required=True)
    parser.add_argument('--data', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--out_dir', required=True)
    parser.add_argument('--npu_tuner', choices=['full', 'lora'])
    args = parser.parse_args()

    result = _run(args.shape, args.data, args.out_dir, args.npu_tuner)
    # EVERY rank writes: the dp2 ranks must be compared against each other (equal values are what
    # proves the gather happened), not just read off rank 0.
    with open(f'{args.out}.rank{result["rank"]}.json', 'w') as f:
        json.dump(result, f)
    print(f'RUNNER_DONE {result}', flush=True)


if __name__ == '__main__':
    main()
