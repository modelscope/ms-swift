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

MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'


def _run(shape, data_path, out_dir):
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

    builders.build_model = capturing_build_model
    try:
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
            # LoRA on purpose: it needs ddp_find_unused_parameters and exercises the adapter's own
            # OptimizerGroup (a second group, built after __init__).
            tuner_config=TunerConfig(tuner='lora'),
            output_dir=out_dir,
            _save_final=False)
    finally:
        builders.build_model = orig_build_model

    model = captured['model']
    mesh = model.device_mesh
    group = model.optimizer_group[model.active_group]
    return {
        'shape': shape,
        'rank': int(os.environ.get('RANK', '0')),
        'losses': [r['loss'] for r in history],
        'device_mesh_present': mesh is not None,
        'dp_world_size': mesh._get_dp_fsdp_world_size() if mesh is not None else None,
        'dp_group_present': group._dp_group is not None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--shape', choices=['dp2', 'single'], required=True)
    parser.add_argument('--data', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--out_dir', required=True)
    args = parser.parse_args()

    result = _run(args.shape, args.data, args.out_dir)
    # EVERY rank writes: the dp2 ranks must be compared against each other (equal values are what
    # proves the gather happened), not just read off rank 0.
    with open(f'{args.out}.rank{result["rank"]}.json', 'w') as f:
        json.dump(result, f)
    print(f'RUNNER_DONE {result}', flush=True)


if __name__ == '__main__':
    main()
