# Copyright (c) ModelScope Contributors. All rights reserved.
import os

import json
import pytest
import torch

MODEL_TEXT = 'Qwen/Qwen2.5-0.5B-Instruct'

#: causal_lm rows, distinct enough to be a real (non-degenerate) batch but short so a 0.5B run over
#: two Ray workers stays light. Four rows == two optimizer steps at per_device_train_batch_size=2.
_TOY_ROWS = [
    ('What is 2+2?', '2 + 2 equals 4.'),
    ('Say hello.', 'Hello! How can I help you today?'),
    ('Capital of France?', 'The capital of France is Paris.'),
    ('Name a color.', 'Blue is a color.'),
]


def _write_toy_dataset(path):
    with open(path, 'w') as f:
        for user, assistant in _TOY_ROWS:
            f.write(
                json.dumps({
                    'messages': [{
                        'role': 'user',
                        'content': user
                    }, {
                        'role': 'assistant',
                        'content': assistant
                    }]
                }) + '\n')


@pytest.mark.slow
@pytest.mark.accel(2)
def test_run_sft_hf_ray_launch_end_to_end(tmp_path):
    """transformers-backend SFT launched through Ray (mode='ray', nproc_per_node=2) must train.

    The driver scatters each batch across the DP workers via ``forward_backward(dispatch='slice_dp')``.
    per_device_train_batch_size must be >= the DP size (2): slice_dp splits each driver batch across
    the workers, so a batch of 1 would starve one. LoRA also exercises the adapter's OptimizerGroup
    under the Ray DP mesh.
    """
    if not torch.cuda.is_available():
        pytest.skip('CUDA not available')

    from modelscope import snapshot_download

    from swift.dev.config import (
        CheckpointConfig,
        DatasetConfig,
        DistributedConfig,
        ModelConfig,
        TemplateConfig,
        TrainConfig,
        TunerConfig,
    )
    from swift.dev.recipe.sft.run_sft import run_sft

    model_path = snapshot_download(MODEL_TEXT)
    data_path = str(tmp_path / 'toy_sft.jsonl')
    out_dir = str(tmp_path / 'out')
    _write_toy_dataset(data_path)

    history = run_sft(
        ModelConfig(model=model_path, torch_dtype='bfloat16'),
        TemplateConfig(template='qwen2_5', max_length=256),
        DatasetConfig(dataset=[data_path], dataset_shuffle=False),
        TrainConfig(
            learning_rate=1e-4,
            lr_scheduler='constant',
            warmup_ratio=0.0,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=1,
            max_steps=2,
            max_grad_norm=1.0),
        # mode='ray' + nproc_per_node: initialize_twinkle builds the 'model' DeviceGroup the two
        # workers join; there is no torchrun, the driver orchestrates in-process.
        DistributedConfig(mode='ray', nproc_per_node=2),
        CheckpointConfig(),
        tuner_config=TunerConfig(tuner='lora'),
        output_dir=out_dir,
    )

    assert history, 'run_sft (hf/ray) produced no optimizer steps -- the driver never stepped the workers'
    losses = [r['loss'] for r in history]
    assert all(loss == loss and abs(loss) != float('inf') for loss in losses), f'non-finite loss: {losses}'
    assert losses[0] < 20, f'first loss {losses[0]:.2f} too large -> not normalized (raw sum?)'

    ckpt = os.path.join(out_dir, 'checkpoint-final')
    assert os.path.isdir(ckpt), f'no checkpoint dir at {ckpt}'
    files = set(os.listdir(ckpt))
    assert any(f.endswith('.safetensors') for f in files), f'no model weights in checkpoint: {sorted(files)}'
    assert 'args.json' in files, f'no args.json (checkpoint not self-describing): {sorted(files)}'
    print(f'\nrun_sft hf/ray: steps={len(history)} losses={losses}')
