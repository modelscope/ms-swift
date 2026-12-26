# Copyright (c) ModelScope Contributors. All rights reserved.

import json
import math
import os
import pytest
import torch

from tests.v5._runners import Runners
from tests.v5._twinkle_runtime import reset_twinkle_runtime

MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'
#: The hybrid linear-attention family (gdn + full attention): the new-structure training smoke.
LINEAR_MODEL = 'Qwen/Qwen3.5-4B'

# Rendezvous ports unique to THIS pytest process (offsets hand-assigned per launch below so a
# lingering rendezvous cannot be joined); kept out of the ephemeral range (32768+).
_PORT_BASE = 20000 + (os.getpid() % 500) * 20


def _master_port(offset: int) -> int:
    return _PORT_BASE + offset


class _FakeMeta:

    def __init__(self, model_type):
        self.model_type = model_type


class _FakeProcessor:

    def __init__(self, model_type='qwen2_5'):
        self.model_meta = _FakeMeta(model_type)


def test_write_ckpt_args_json_includes_force_load_keys(tmp_path):
    """args.json must carry the force_load keys infer applies unconditionally (task_type,
    tuner_type) so seq_cls / LoRA checkpoints are not silently downgraded to causal_lm/full."""
    from swift.dev.config import ModelConfig, TemplateConfig, TunerConfig
    from swift.dev.recipe.utils import write_ckpt_args_json

    ckpt = str(tmp_path)
    write_ckpt_args_json(
        ckpt,
        _FakeProcessor('qwen2_5'),
        ModelConfig(model='/m', task_type='seq_cls', torch_dtype='bfloat16', attn_impl='flash_attn'),
        TemplateConfig(template='qwen2_5', system='sys', truncation_strategy='left'),
        TunerConfig(tuner='lora'),
    )
    with open(os.path.join(ckpt, 'args.json')) as f:
        args = json.load(f)
    # force_load keys present (would otherwise silently degrade infer)
    assert args['task_type'] == 'seq_cls'
    assert args['tuner_type'] == 'lora'
    # load_keys dev knows are carried too
    assert args['model_type'] == 'qwen2_5'
    assert args['attn_impl'] == 'flash_attn'
    assert args['truncation_strategy'] == 'left'


def test_write_ckpt_args_json_omits_none_full_param(tmp_path):
    """Full-param causal_lm run: a None task_type is filtered out (infer's own default stands),
    while tuner_type is ALWAYS written -- it is a force_load key, so 'full' must reach infer
    explicitly rather than be inferred from absence."""
    from swift.dev.config import ModelConfig, TemplateConfig
    from swift.dev.recipe.utils import write_ckpt_args_json

    ckpt = str(tmp_path)
    write_ckpt_args_json(
        ckpt,
        _FakeProcessor('qwen2_5'),
        ModelConfig(model='/m', torch_dtype='bfloat16'),
        TemplateConfig(template='qwen2_5'),
        None,
    )
    with open(os.path.join(ckpt, 'args.json')) as f:
        args = json.load(f)
    assert 'task_type' not in args
    assert args['tuner_type'] == 'full'
    assert args['model_type'] == 'qwen2_5'


def test_initialize_twinkle_sets_a_device_group_on_every_backend():
    """A device group must exist before any model is built -- it is what keeps a DeviceMesh alive.

    remote_class filters every DeviceMesh out of a model's kwargs while twinkle holds no device
    group; without it calculate_loss divides its token count by 1 instead of the dp world size
    (avg-of-avg instead of global token weighting) and no metric is gathered. The Ray branch is
    left to the slow tests: asserting it here would boot a Ray cluster.
    """
    import twinkle.infra as infra

    from swift.dev.config import DistributedConfig
    from swift.dev.recipe.utils import initialize_supervised_twinkle

    saved = (infra._mode, infra._device_group, infra._device_mesh)
    try:
        # The default mode 'ray' sizes the Ray 'model' DeviceGroup by every visible device;
        # callers that mean one process must name mode='local'. Both local rows must still init.
        for dist_config in (DistributedConfig(mode='local'),
                            DistributedConfig(backend='megatron', mode='local', parallel_spec='dp1')):
            infra._mode, infra._device_group, infra._device_mesh = None, None, None
            initialize_supervised_twinkle(dist_config, seed=42, full_determinism=False, tf32=None)
            assert infra._device_group is not None, f'no device group for {dist_config}'
            assert infra._device_mesh is not None, f'no device mesh for {dist_config}'
            assert infra._mode == 'local', f'unexpected mode {infra._mode} for {dist_config}'
    finally:
        infra._mode, infra._device_group, infra._device_mesh = saved


@pytest.mark.accel(2)  # the device-plan guard reads visible accelerators even though initialize is captured
def test_initialize_twinkle_forwards_seed_and_full_determinism(monkeypatch):
    """TrainConfig.seed / full_determinism must reach twinkle.initialize on BOTH the local and ray branch.

    twinkle.initialize seeds the driver and re-seeds each Ray worker from these values; dropping
    them reverts to twinkle's default seed and overwrites the user's. initialize is CAPTURED, not
    executed: full_determinism=True would flip process-global torch state that leaks into every
    later test in the session.
    """
    import twinkle

    from swift.dev.config import DistributedConfig
    from swift.dev.recipe.utils import initialize_supervised_twinkle

    captured = {}

    def _fake_initialize(**kwargs):
        captured.clear()
        captured.update(kwargs)

    monkeypatch.setattr(twinkle, 'initialize', _fake_initialize)

    initialize_supervised_twinkle(DistributedConfig(mode='local'), seed=1234, full_determinism=True, tf32=None)
    assert captured['mode'] == 'local'
    assert captured['extra_torch_kwargs']['seed'] == 1234, 'local branch dropped the user seed'
    assert captured['extra_torch_kwargs']['full_determinism'] is True, 'local branch dropped full_determinism'

    initialize_supervised_twinkle(
        DistributedConfig(mode='ray', parallel_spec='dp2'), seed=7, full_determinism=False, tf32=None)
    assert captured['mode'] == 'ray'
    assert captured['extra_torch_kwargs']['seed'] == 7, 'ray branch dropped the user seed'
    assert captured['extra_torch_kwargs']['full_determinism'] is False, 'ray branch dropped full_determinism'


def _write_toy_dataset(path):
    rows = [
        {
            'messages': [{
                'role': 'user',
                'content': 'What is 2+2?'
            }, {
                'role': 'assistant',
                'content': '2 + 2 equals 4.'
            }]
        },
        {
            'messages': [{
                'role': 'user',
                'content': 'Say hello.'
            }, {
                'role': 'assistant',
                'content': 'Hello! How can I help you today?'
            }]
        },
        {
            'messages': [{
                'role': 'user',
                'content': 'Capital of France?'
            }, {
                'role': 'assistant',
                'content': 'The capital of France is Paris.'
            }]
        },
        {
            'messages': [{
                'role': 'user',
                'content': 'Name a color.'
            }, {
                'role': 'assistant',
                'content': 'Blue is a color.'
            }]
        },
    ]
    with open(path, 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')


def _write_identical_dataset(path, n=4):
    """Write n IDENTICAL rows so every DP rank is fed the same sequence (isolates construction
    correctness from the two backends' differing dataloader sharding)."""
    row = {
        'messages': [{
            'role': 'user',
            'content': 'What is 2+2?'
        }, {
            'role': 'assistant',
            'content': '2 + 2 equals 4.'
        }]
    }
    with open(path, 'w') as f:
        for _ in range(n):
            f.write(json.dumps(row) + '\n')


@pytest.mark.slow
def test_run_sft_end_to_end_happy_path(tmp_path):
    """Full run_sft green-path: 4 atomic Configs -> trained checkpoint, from a real 0.5B model."""
    if not torch.cuda.is_available():
        pytest.skip('CUDA not available')

    from modelscope import snapshot_download

    from swift.dev.config import (CheckpointConfig, DatasetConfig, DistributedConfig, ModelConfig, TemplateConfig,
                                  TrainConfig)
    from swift.dev.recipe.sft.run_sft import run_sft

    model_path = snapshot_download(MODEL)
    data_path = str(tmp_path / 'toy_sft.jsonl')
    out_dir = str(tmp_path / 'out')
    _write_toy_dataset(data_path)

    history = run_sft(
        ModelConfig(model=model_path, torch_dtype='bfloat16'),
        TemplateConfig(template='qwen2_5', max_length=512),
        DatasetConfig(dataset=[data_path], dataset_shuffle=True, data_seed=42),
        TrainConfig(
            learning_rate=1e-4,
            optim='adamw',
            lr_scheduler='cosine',
            warmup_ratio=0.0,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=1,
            max_steps=4,
            max_grad_norm=1.0),
        DistributedConfig(mode='local'),
        CheckpointConfig(),
        output_dir=out_dir,
    )

    assert history, 'run_sft produced no optimizer steps'
    losses = [r['loss'] for r in history]
    assert all(loss == loss and abs(loss) != float('inf') for loss in losses), \
        f'non-finite loss: {losses}'
    assert losses[0] < 20, f'first loss {losses[0]:.2f} too large -> not normalized (raw sum?)'

    ckpt = os.path.join(out_dir, 'checkpoint-final')
    assert os.path.isdir(ckpt), f'no checkpoint dir at {ckpt}'
    files = set(os.listdir(ckpt))
    assert any(f.endswith('.safetensors') or f == 'model.safetensors' for f in files), \
        f'no model weights in checkpoint: {sorted(files)}'
    assert 'args.json' in files, f'no args.json (checkpoint not self-describing): {sorted(files)}'
    with open(os.path.join(ckpt, 'args.json')) as f:
        args = json.load(f)
    for k in ('model_type', 'template', 'swift_version'):
        assert k in args, f'args.json missing {k!r} (swift infer would be ambiguous): {sorted(args)}'


@pytest.mark.slow
def test_run_sft_short_ga_window_updates(tmp_path):
    """An epoch shorter than GA still performs one backend-owned optimizer update."""
    from modelscope import snapshot_download

    from swift.dev.config import (CheckpointConfig, DatasetConfig, DistributedConfig, ModelConfig, TemplateConfig,
                                  TrainConfig)
    from swift.dev.recipe.sft.run_sft import run_sft

    model_path = snapshot_download(MODEL)
    data_path = str(tmp_path / 'tiny_sft.jsonl')
    # One micro-batch, fewer than the configured two micro-batches per update.
    with open(data_path, 'w') as f:
        for _ in range(2):
            f.write(
                json.dumps({
                    'messages': [
                        {
                            'role': 'user',
                            'content': 'What is 2+2?'
                        },
                        {
                            'role': 'assistant',
                            'content': '2 + 2 equals 4.'
                        },
                    ]
                }) + '\n')

    history = run_sft(
        ModelConfig(model=model_path, torch_dtype='bfloat16'),
        TemplateConfig(template='qwen2_5', max_length=512),
        DatasetConfig(dataset=[data_path], dataset_shuffle=False, data_seed=42),
        TrainConfig(per_device_train_batch_size=2, gradient_accumulation_steps=2, num_train_epochs=1.0, max_steps=None),
        DistributedConfig(mode='local'),
        CheckpointConfig(),
        output_dir=str(tmp_path / 'out'),
        _save_final=False,
    )
    assert len(history) == 1 and history[0]['step'] == 1
    assert math.isfinite(history[0]['loss'])


@pytest.mark.slow
@pytest.mark.parametrize('bridge_backend', ['mcore-bridge', 'megatron-bridge'])
def test_run_sft_megatron_end_to_end(tmp_path, bridge_backend):
    """Full run_sft on the Megatron backend (DP=2, Ray), for BOTH bridge backends.

    Smoke-level e2e: loss finite/normalized + a loadable HF checkpoint written, for each bridge.
    Cross-bridge numeric equality is gated by test_run_sft_megatron_two_bridges_bit_identical; the
    dev-vs-legacy numeric gate is test_run_sft_megatron_vs_legacy_loss.

    Scope: gradient_accumulation_steps=1 (larger GA is gated by test_run_sft_megatron_ga_equivalence).
    """
    if torch.cuda.device_count() < 2:
        pytest.skip('needs >=2 GPUs (twinkle MegatronModel requires world_size>=2)')
    # Only the megatron-bridge parametrization needs the megatron.bridge package; the mcore-bridge
    # instance must NOT be skipped just because megatron.bridge is absent in this env.
    try:
        if bridge_backend == 'megatron-bridge':
            from megatron.bridge.models.conversion.auto_bridge import AutoBridge  # noqa: F401
    except Exception:
        pytest.skip('megatron.bridge (Megatron-Bridge) not importable in this env')

    data_path = str(tmp_path / 'toy_sft.jsonl')
    _write_toy_dataset(data_path)
    history = _run_megatron_sft(bridge_backend, data_path, str(tmp_path / f'out_{bridge_backend}'))

    assert history, f'run_sft (megatron/{bridge_backend}) produced no optimizer steps'
    losses = [r['loss'] for r in history]
    assert all(loss == loss and abs(loss) != float('inf') for loss in losses), \
        f'non-finite loss: {losses}'
    assert losses[0] < 20, f'first loss {losses[0]:.2f} too large -> not normalized (raw sum?)'

    ckpt = os.path.join(str(tmp_path / f'out_{bridge_backend}'), 'checkpoint-final')
    assert os.path.isdir(ckpt), f'no checkpoint dir at {ckpt}'
    files = set(os.listdir(ckpt))
    assert any(f.endswith('.safetensors') for f in files), \
        f'no model weights in checkpoint: {sorted(files)}'
    print(f'\nrun_sft megatron/{bridge_backend}: steps={len(history)} losses={losses}')


@pytest.mark.slow
def test_run_sft_megatron_two_bridges_bit_identical(tmp_path):
    """The two bridge backends, driven through the SAME run_sft assembly on the SAME
    model/data/dtype/hparams, must produce a bit-identical loss trajectory.

    Both build the same mcore GPTModel, so any divergence is a construction/normalization mismatch.
    Each backend runs in its OWN twinkle Ray session (the runtime is reset between the two).
    """
    if torch.cuda.device_count() < 2:
        pytest.skip('needs >=2 GPUs (twinkle MegatronModel requires world_size>=2)')
    try:
        from megatron.bridge.models.conversion.auto_bridge import AutoBridge  # noqa: F401
    except Exception:
        pytest.skip('megatron.bridge (Megatron-Bridge) not importable in this env')

    data_path = str(tmp_path / 'toy_sft.jsonl')
    _write_toy_dataset(data_path)

    mcore = _run_megatron_sft('mcore-bridge', data_path, str(tmp_path / 'out_mcore'))
    # Each run_sft(mode='ray') is its own Ray session; tear the first down here or the second
    # collides on twinkle's deterministic worker-actor name (see reset_twinkle_runtime).
    reset_twinkle_runtime()
    mbridge = _run_megatron_sft('megatron-bridge', data_path, str(tmp_path / 'out_mbridge'))

    mcore_losses = [r['loss'] for r in mcore]
    mbridge_losses = [r['loss'] for r in mbridge]
    print(f'\ntwo-bridge SFT: mcore={mcore_losses} megatron-bridge={mbridge_losses}')
    assert len(mcore_losses) == len(mbridge_losses) and mcore_losses, \
        f'step count mismatch: mcore={mcore_losses} mbridge={mbridge_losses}'
    assert mcore_losses == mbridge_losses, (f'two bridges diverged (construction/normalization mismatch): '
                                            f'mcore={mcore_losses} megatron-bridge={mbridge_losses}')


@pytest.mark.slow
def test_run_sft_megatron_ga_equivalence(tmp_path):
    """GA>1 gate: Megatron ga=2/bs=2 must match ga=1/bs=2 at IDENTICAL micro-batch shape.

    With identical rows the per-token-mean gradient is independent of how many microbatches a step
    aggregates; grad_norm equality is the accumulation check. SHAPE CONTROL is load-bearing: the
    ga=1 arm must keep the same 2 rows/rank -- a larger bs changes the GEMM shapes and measures
    cuBLAS/TE reduction-order rounding (above the 1e-4 band), not accumulation. 8 identical rows
    form complete groups under drop_last for both arms; mcore-bridge only, max_steps=1.
    """
    if torch.cuda.device_count() < 2:
        pytest.skip('needs >=2 GPUs (twinkle MegatronModel requires world_size>=2)')

    data_path = str(tmp_path / 'toy_sft.jsonl')
    _write_identical_dataset(data_path, n=8)  # >= one optimizer step at effective batch 8

    ga_hist = _run_megatron_sft(
        'mcore-bridge', data_path, str(tmp_path / 'out_ga2'), per_device_batch=2, ga=2, max_steps=1)
    # Two run_sft(mode='ray') sessions in one test: reset the first before the second initializes,
    # or it collides on twinkle's deterministic worker-actor name (see reset_twinkle_runtime).
    reset_twinkle_runtime()
    big_hist = _run_megatron_sft(
        'mcore-bridge', data_path, str(tmp_path / 'out_ga1'), per_device_batch=2, ga=1, max_steps=1)

    ga_loss = [r['loss'] for r in ga_hist]
    big_loss = [r['loss'] for r in big_hist]
    ga_gn = [r.get('grad_norm') for r in ga_hist]
    big_gn = [r.get('grad_norm') for r in big_hist]
    print(f'\nGA equiv: ga2xbs2 loss={ga_loss} gn={ga_gn} | ga1xbs2 loss={big_loss} gn={big_gn}')
    assert ga_loss and big_loss and len(ga_loss) == len(big_loss) == 1, \
        f'expected 1 optimizer step each: ga2={ga_loss} ga1={big_loss}'
    assert ga_loss == big_loss, (f'GA>1 diverged from equivalent single-window loss: ga2xbs2={ga_loss} '
                                 f'ga1xbs2={big_loss}')
    if ga_gn[0] is not None and big_gn[0] is not None:
        assert abs(ga_gn[0] - big_gn[0]) < 1e-4, (
            f'GA>1 grad_norm diverged (accumulation mismatch): ga2xbs2={ga_gn} ga1xbs2={big_gn}')


def _run_megatron_sft(bridge_backend: str,
                      data_path: str,
                      out_dir: str,
                      *,
                      per_device_batch: int = 2,
                      ga: int = 1,
                      max_steps: int = 2,
                      eval_steps: int = 0,
                      split_dataset_ratio: float = 0.0,
                      context_parallel_size: int = 1,
                      pipeline_model_parallel_size: int = 1,
                      model_overrides: dict = None,
                      model_id: str = MODEL,
                      model_type: str = 'qwen2',
                      template: str = 'qwen2_5',
                      torch_dtype: str = 'float32'):
    """Run one Megatron run_sft (DP=2, fp32) and return its loss/grad_norm history.

    per_device_batch/ga are parametrized for GA-equivalence comparisons. eval_steps>0 (with
    split_dataset_ratio>0) exercises the offline Evaluator's forward_only +
    calculate_loss(NotImplementedError) fallback. context_parallel_size>1 spends the world on CP
    instead of DP (world=2 -> cp=2, dp=1).
    """
    from modelscope import snapshot_download

    from swift.dev.config import (CheckpointConfig, DatasetConfig, DistributedConfig, ModelConfig, TemplateConfig,
                                  TrainConfig)
    from swift.dev.recipe.sft.run_sft import run_sft

    model_path = snapshot_download(model_id)
    return run_sft(
        # fp32 for cross-bridge comparability; model_type explicit: the snapshot dir's basename
        # matches no family and the architectures reverse lookup is ambiguous (qwen2 vs qwen2_gte).
        ModelConfig(model=model_path, model_type=model_type, torch_dtype=torch_dtype, **(model_overrides or {})),
        TemplateConfig(template=template, max_length=512),
        DatasetConfig(dataset=[data_path], dataset_shuffle=False, split_dataset_ratio=split_dataset_ratio),
        # per_device batch must be >= dp_size (2): slice_dp splits each driver batch across the DP
        # ranks. optim unset: a transformers-only knob rejected by Megatron's _HF_ONLY guard.
        TrainConfig(
            learning_rate=1e-5,
            lr_scheduler='constant',
            warmup_ratio=0.0,
            per_device_train_batch_size=per_device_batch,
            per_device_eval_batch_size=2,
            eval_steps=(eval_steps or None),
            gradient_accumulation_steps=ga,
            max_steps=max_steps,
            max_grad_norm=1.0),
        # mode='ray' explicit: the test relies on the Ray driver scatter (slice_dp); under the
        # 'local' default slice_dp no-ops and the dataloader shards instead.
        DistributedConfig(
            backend='megatron',
            bridge_backend=bridge_backend,
            # 2 cards: the context/pipeline sizes spend them on CP/PP, the rest is data parallel.
            parallel_spec=f'dp{2 // (context_parallel_size * pipeline_model_parallel_size)}' +
            (f'cp{context_parallel_size}' if context_parallel_size > 1 else '') +
            (f'pp{pipeline_model_parallel_size}' if pipeline_model_parallel_size > 1 else ''),
            context_parallel_size=context_parallel_size,
            pipeline_model_parallel_size=pipeline_model_parallel_size,
            mode='ray'),
        CheckpointConfig(),
        output_dir=out_dir,
    )


@pytest.mark.slow
def test_run_sft_megatron_evaluate_returns_metrics(tmp_path):
    """Evaluator.evaluate() must work on the Megatron backend: eval goes through forward_only, and
    Megatron's calculate_loss raises NotImplementedError (the pipeline scheduler fuses loss into
    forward), which evaluate() must swallow because the loss is already populated. A run_sft with
    eval_steps>0 + a val split drives that fallback end to end."""
    if torch.cuda.device_count() < 2:
        pytest.skip('needs >=2 GPUs (twinkle MegatronModel requires world_size>=2)')

    # 8 rows so a 0.25 val split yields a non-empty eval set (>=2 for DP=2 eval batch).
    data_path = str(tmp_path / 'toy_sft.jsonl')
    _write_identical_dataset(data_path, n=8)
    # eval_steps=1 -> evaluate() runs every optimizer step (and a final eval), exercising the
    # Megatron forward_only + calculate_loss-NotImplementedError fallback repeatedly.
    history = _run_megatron_sft(
        'mcore-bridge',
        data_path,
        str(tmp_path / 'out'),
        per_device_batch=2,
        max_steps=2,
        eval_steps=1,
        split_dataset_ratio=0.25)
    # A green run means evaluate() completed (no uncaught NotImplementedError from calculate_loss).
    assert history, 'run_sft (megatron eval) produced no optimizer steps'
    losses = [r['loss'] for r in history]
    assert all(loss == loss and abs(loss) != float('inf') for loss in losses), \
        f'non-finite loss: {losses}'


@pytest.mark.slow
def test_run_sft_megatron_context_parallel_end_to_end(tmp_path):
    """Megatron SFT with context parallelism (cp=2) must train end-to-end.

    CP splits every sequence across the CP ranks: twinkle pads to a multiple of 2*cp_size and runs
    ring attention, and the strategy normalizes the gradient token-count by cp_size so the loss
    stays per-token. world=2 -> cp=2, dp=1.
    """
    if torch.cuda.device_count() < 2:
        pytest.skip('needs >=2 GPUs (twinkle MegatronModel requires world_size>=2)')

    data_path = str(tmp_path / 'toy_sft.jsonl')
    _write_toy_dataset(data_path)
    # bf16 + auto: TE 2.16 has no fp32 backend under CP (flash/fused die on the fp32 dtype
    # filter, unfused does not support CP); auto lets TE pick the fused CP-capable kernel.
    history = _run_megatron_sft(
        'mcore-bridge',
        data_path,
        str(tmp_path / 'out_cp'),
        context_parallel_size=2,
        torch_dtype='bfloat16',
        model_overrides={'attn_impl': 'auto'})

    assert history, 'run_sft (megatron cp=2) produced no optimizer steps'
    losses = [r['loss'] for r in history]
    assert all(loss == loss and abs(loss) != float('inf') for loss in losses), \
        f'non-finite loss: {losses}'
    assert losses[0] < 20, f'first loss {losses[0]:.2f} too large -> not normalized (raw sum?)'

    ckpt = os.path.join(str(tmp_path / 'out_cp'), 'checkpoint-final')
    assert os.path.isdir(ckpt), f'no checkpoint dir at {ckpt}'
    files = set(os.listdir(ckpt))
    assert any(f.endswith('.safetensors') for f in files), \
        f'no model weights in checkpoint: {sorted(files)}'
    print(f'\nrun_sft megatron cp=2: steps={len(history)} losses={losses}')


def _write_linear_dataset(path):
    """Eight short rows: enough that a global batch of 4 never wraps or drops."""
    rows = []
    for i in range(8):
        rows.append({
            'messages': [
                {
                    'role': 'user',
                    'content': f'What is {i}+{i}?'
                },
                {
                    'role': 'assistant',
                    'content': f'{i} + {i} equals {2 * i}.'
                },
            ]
        })
    with open(path, 'w') as f:
        for row in rows:
            f.write(json.dumps(row) + '\n')


def _linear_sft(tmp_path, name, **kwargs):
    data_path = str(tmp_path / 'linear_sft.jsonl')
    _write_linear_dataset(data_path)
    # fp32 has no fused TE backend (unfused attention); under CP there is NO fp32 backend at all --
    # CP callers must override to bf16 + attn_impl='auto' so TE picks the fused CP-capable kernel.
    overrides = {'attn_impl': 'unfused', **(kwargs.pop('model_overrides', None) or {})}
    return _run_megatron_sft(
        'mcore-bridge',
        data_path,
        str(tmp_path / name),
        model_id=LINEAR_MODEL,
        model_type='qwen3_5',
        template='qwen3_5',
        model_overrides=overrides,
        **kwargs)


@pytest.mark.slow
@pytest.mark.accel(2)
def test_run_sft_megatron_linear_attention_cp2_end_to_end(tmp_path):
    """The hybrid linear-attention family (Qwen3.5, gdn + full attention) must train under CP.

    bf16 + attn_impl=auto (TE has no fp32 CP backend), world=2 cp=2: exercises the dev-side gdn CP
    chain (pad_cp to 2*cp, ring attention, gdn state split) end to end.
    """
    history = _linear_sft(
        tmp_path, 'out_lin_cp', context_parallel_size=2, torch_dtype='bfloat16', model_overrides={'attn_impl': 'auto'})
    assert history, 'run_sft (megatron linear-attn cp=2) produced no optimizer steps'
    losses = [r['loss'] for r in history]
    assert all(loss == loss and abs(loss) != float('inf') for loss in losses), f'non-finite loss: {losses}'
    assert losses[0] < 20, f'first loss {losses[0]:.2f} too large -> not normalized (raw sum?)'
    ckpt = os.path.join(str(tmp_path / 'out_lin_cp'), 'checkpoint-final')
    assert any(f.endswith('.safetensors') for f in os.listdir(ckpt)), f'no weights in {ckpt}'


@pytest.mark.slow
@pytest.mark.accel(2)
def test_run_sft_megatron_linear_attention_pp2_end_to_end(tmp_path):
    """The hybrid family must also train under pipeline parallelism.

    fp32, world=2 pp=2: guards hybrid layer placement across PP stages (gdn vs full-attention
    layers split at a stage boundary), which a dense-only pp smoke cannot see.
    """
    history = _linear_sft(tmp_path, 'out_lin_pp', pipeline_model_parallel_size=2)
    assert history, 'run_sft (megatron linear-attn pp=2) produced no optimizer steps'
    losses = [r['loss'] for r in history]
    assert all(loss == loss and abs(loss) != float('inf') for loss in losses), f'non-finite loss: {losses}'
    assert losses[0] < 20, f'first loss {losses[0]:.2f} too large -> not normalized (raw sum?)'
    ckpt = os.path.join(str(tmp_path / 'out_lin_pp'), 'checkpoint-final')
    assert any(f.endswith('.safetensors') for f in os.listdir(ckpt)), f'no weights in {ckpt}'


@pytest.mark.slow
@pytest.mark.accel(2)
def test_run_sft_megatron_linear_attention_cp2_vs_dp2_step1_in_band(tmp_path):
    """CP must not change the objective: step-1 loss agrees with plain DP in a bf16 band.

    Same first-4-sample batch (shuffle off), bf16: cp=2/dp=1 per_device=4 vs cp=1/dp=2
    per_device=2. Bands: loss rel < 2e-2 AND grad_norm rel < 1e-1. The grad_norm leg is
    load-bearing: reduce_loss returns a pre-scaling loss clone for reporting, so a missing
    /cp_size token-count division leaves the reported loss untouched and only the gradient
    (hence grad_norm) reveals it.
    """
    cp = _linear_sft(
        tmp_path,
        'out_lin_cp_cmp',
        context_parallel_size=2,
        per_device_batch=4,
        max_steps=1,
        torch_dtype='bfloat16',
        model_overrides={'attn_impl': 'auto'})
    # Two runs in one test: release the first run's Ray session or the second collides on
    # twinkle's deterministic worker-actor name (same pattern as the pp2-step1 differential).
    reset_twinkle_runtime()
    dp = _linear_sft(
        tmp_path,
        'out_lin_dp_cmp',
        per_device_batch=2,
        max_steps=1,
        torch_dtype='bfloat16',
        model_overrides={'attn_impl': 'auto'})
    assert cp and dp, f'missing step record: cp={cp} dp={dp}'
    a, b = cp[0]['loss'], dp[0]['loss']
    rel = abs(a - b) / max(abs(b), 1e-8)
    assert rel < 2e-2, f'cp2 step-1 loss {a:.6f} vs dp2 {b:.6f} (rel {rel:.2e}): CP changed the objective'
    ga, gb = cp[0].get('grad_norm'), dp[0].get('grad_norm')
    assert ga is not None and gb is not None, f'missing grad_norm record: cp={cp[0]} dp={dp[0]}'
    rel_gn = abs(ga - gb) / max(abs(gb), 1e-8)
    assert rel_gn < 1e-1, (f'cp2 step-1 grad_norm {ga:.4f} vs dp2 {gb:.4f} (rel {rel_gn:.2e}): '
                           'CP changed the gradient scale (token-count normalization drift)')


def _run_torchrun(cmd, *, timeout=1800):
    """(stdout, stderr) from a bounded torchrun launch (see ``Runners.launch``)."""
    proc = Runners.launch(cmd, timeout=timeout)
    return proc.stdout, proc.stderr


def _run_backend_subprocess(backend, data_path, out_dir, result_path, steps, lr):
    """Launch _megatron_sft_runner.py for ONE backend as a fresh torchrun subprocess.

    A legacy MegatronTrainer and dev-Megatron cannot coexist in one process (the first leaves
    Megatron/TE global state that NaN-poisons the second). Returns the per-step loss list from
    result_path.
    """
    import sys

    runner = Runners.path('megatron_sft')
    # Distinct port per backend so a lingering rendezvous from a previous backend cannot be joined.
    port_offset = {'dev': 0, 'legacy': 1, 'dev_cli': 2}[backend]
    cmd = [
        sys.executable,
        '-m',
        'torch.distributed.run',
        '--nproc_per_node=2',
        f'--master_port={_master_port(port_offset)}',
        runner,
        '--backend',
        backend,
        '--data',
        data_path,
        '--out',
        result_path,
        '--out_dir',
        out_dir,
        '--steps',
        str(steps),
        '--lr',
        str(lr),
    ]
    out, err = _run_torchrun(cmd)
    if not os.path.exists(result_path):
        raise AssertionError(f'{backend} runner produced no result file. stdout tail:\n{out[-2000:]}\n'
                             f'stderr tail:\n{err[-3000:]}')
    with open(result_path) as f:
        return json.load(f)['losses']


@pytest.mark.slow
def test_run_sft_megatron_vs_legacy_loss(tmp_path):
    """dev-Megatron SFT must track legacy megatron_sft_main step-for-step (same model/data/hparams).

    Both sides build the same mcore GPTModel (bf16, bs=1/ga=1), each in its OWN torchrun subprocess.
    IDENTICAL rows are load-bearing: dev logs an avg-of-avg across DP while legacy logs a
    token-weighted global mean; the two coincide only when every DP rank has the same token count.
    Precision: step-0 rel < 1e-2 (pure forward agreement); later steps assert strictly decreasing
    trajectories + a small ABSOLUTE gap, because identical repeated data overfits toward zero loss
    where a relative tolerance is meaningless.
    """
    if torch.cuda.device_count() < 2:
        pytest.skip('needs >=2 GPUs (twinkle MegatronModel requires world_size>=2)')

    data_path = str(tmp_path / 'toy_sft.jsonl')
    _write_identical_dataset(data_path, n=4)
    steps, lr = 3, 1e-5

    dev_losses = _run_backend_subprocess('dev', data_path, str(tmp_path / 'dev_out'), str(tmp_path / 'dev.json'), steps,
                                         lr)
    legacy_losses = _run_backend_subprocess('legacy', data_path, str(tmp_path / 'legacy_out'),
                                            str(tmp_path / 'legacy.json'), steps, lr)

    print(f'\nmegatron dev-vs-legacy: dev={dev_losses} legacy={legacy_losses}')
    assert dev_losses and legacy_losses, f'empty losses: dev={dev_losses} legacy={legacy_losses}'
    assert all(loss == loss for loss in dev_losses + legacy_losses), \
        f'NaN loss: dev={dev_losses} legacy={legacy_losses}'
    n = min(len(dev_losses), len(legacy_losses))
    assert n >= 1, f'no comparable steps: dev={dev_losses} legacy={legacy_losses}'

    rel0 = abs(dev_losses[0] - legacy_losses[0]) / max(abs(legacy_losses[0]), 1e-8)
    assert rel0 < 1e-2, (f'step-0 dev-vs-legacy construction mismatch: dev={dev_losses[0]:.6f} '
                         f'legacy={legacy_losses[0]:.6f} rel={rel0:.2e} (limit 1e-2)')

    for i in range(1, n):
        assert dev_losses[i] < dev_losses[i - 1], f'dev loss not decreasing: {dev_losses}'
        assert legacy_losses[i] < legacy_losses[i - 1], f'legacy loss not decreasing: {legacy_losses}'
        gap = abs(dev_losses[i] - legacy_losses[i])
        assert gap < 0.05, (f'step {i} dev-vs-legacy absolute loss gap too large: dev={dev_losses[i]:.6f} '
                            f'legacy={legacy_losses[i]:.6f} gap={gap:.4f} (limit 0.05)')


@pytest.mark.slow
def test_megatron_cli_vs_legacy_loss(tmp_path):
    """The dev Megatron CLI must train identically to legacy given the SAME argv.

    Drives dev through ``megatron_sft_main`` on legacy's own argument parser, validating the
    argv -> Config mapping (renames, GA derivation from global_batch_size, dev-only defaults): a
    missed rename silently trains at a dev default and shows up as a step-0 loss divergence.
    Data/precision policy inherited from the sibling test: identical rows, step-0 rel < 1e-2,
    later steps by trajectory + absolute gap.
    """
    if torch.cuda.device_count() < 2:
        pytest.skip('needs >=2 GPUs (twinkle MegatronModel requires world_size>=2)')

    data_path = str(tmp_path / 'toy_sft.jsonl')
    _write_identical_dataset(data_path, n=4)
    steps, lr = 3, 1e-5

    cli_losses = _run_backend_subprocess('dev_cli', data_path, str(tmp_path / 'cli_out'), str(tmp_path / 'cli.json'),
                                         steps, lr)
    legacy_losses = _run_backend_subprocess('legacy', data_path, str(tmp_path / 'legacy_out'),
                                            str(tmp_path / 'legacy.json'), steps, lr)

    print(f'\nmegatron CLI-vs-legacy: cli={cli_losses} legacy={legacy_losses}')
    assert cli_losses and legacy_losses, f'empty losses: cli={cli_losses} legacy={legacy_losses}'
    assert all(loss == loss for loss in cli_losses + legacy_losses), \
        f'NaN loss: cli={cli_losses} legacy={legacy_losses}'
    n = min(len(cli_losses), len(legacy_losses))
    assert n >= 1, f'no comparable steps: cli={cli_losses} legacy={legacy_losses}'

    rel0 = abs(cli_losses[0] - legacy_losses[0]) / max(abs(legacy_losses[0]), 1e-8)
    assert rel0 < 1e-2, (f'step-0 CLI-vs-legacy mismatch (argv mapped to different hyperparameters?): '
                         f'cli={cli_losses[0]:.6f} legacy={legacy_losses[0]:.6f} rel={rel0:.2e} (limit 1e-2)')

    for i in range(1, n):
        assert cli_losses[i] < cli_losses[i - 1], f'cli loss not decreasing: {cli_losses}'
        assert legacy_losses[i] < legacy_losses[i - 1], \
            f'legacy loss not decreasing: {legacy_losses}'
        gap = abs(cli_losses[i] - legacy_losses[i])
        assert gap < 0.05, (f'step {i} CLI-vs-legacy absolute loss gap too large: cli={cli_losses[i]:.6f} '
                            f'legacy={legacy_losses[i]:.6f} gap={gap:.4f} (limit 0.05)')


def _run_dense_backend(backend, out_dir, result_path, steps, *, model=None, dataset=None):
    """Launch _megatron_dense_runner.py for ONE backend (dense.sh-shaped config) via torchrun.

    Different flag set than _run_backend_subprocess and also returns an lr trajectory; same
    process-isolation reason. Returns (losses, lrs).
    """
    import sys

    runner = Runners.path('megatron_dense')
    port = _master_port(3 + (1 if backend == 'legacy' else 0))
    cmd = [
        sys.executable,
        '-m',
        'torch.distributed.run',
        '--nproc_per_node=2',
        f'--master_port={port}',
        runner,
        '--backend',
        backend,
        '--out',
        result_path,
        '--out_dir',
        out_dir,
        '--steps',
        str(steps),
    ]
    if model:
        cmd += ['--model', model]
    if dataset:
        cmd += ['--dataset'] + list(dataset)
    out, err = _run_torchrun(cmd, timeout=3600)
    if not os.path.exists(result_path):
        raise AssertionError(f'{backend} dense runner produced no result file. stdout tail:\n{out[-2000:]}\n'
                             f'stderr tail:\n{err[-3000:]}')
    with open(result_path) as f:
        data = json.load(f)
    return data['losses'], data['lrs']


@pytest.mark.slow
def test_megatron_dense_cli_vs_legacy_50_steps(tmp_path):
    """dense.sh-shaped 50-step run: lr must match legacy BIT-FOR-BIT, loss within an observed band.

    Config mirrors examples/megatron/lora/dense.sh (tp=2 + sequence_parallel, micro=global=16, LoRA,
    warmup_fraction + cosine + min_lr, recompute full/uniform/1); both sides parse the SAME argv.
    lr is a closed-form function of the schedule (no bf16 noise) -> exact equality at all 50 steps.
    Loss is compared step-for-step with ABSOLUTE bands (front-loaded bf16 forward-accumulation
    noise, wider at step 0). A shifted-comparison guard ensures a partial-batch step offset
    (drop_last mismatch) cannot hide inside the bands.
    """
    if torch.cuda.device_count() < 2:
        pytest.skip('needs >=2 GPUs (tp=2 in the dense.sh config)')

    steps = 50
    cli_losses, cli_lrs = _run_dense_backend('dev_cli', str(tmp_path / 'cli_out'), str(tmp_path / 'cli.json'), steps)
    legacy_losses, legacy_lrs = _run_dense_backend('legacy', str(tmp_path / 'legacy_out'),
                                                   str(tmp_path / 'legacy.json'), steps)

    print(f'\ndense cli  lr[:3]={cli_lrs[:3]} loss[:3]={cli_losses[:3]}')
    print(f'dense leg  lr[:3]={legacy_lrs[:3]} loss[:3]={legacy_losses[:3]}')

    # --- lr: bit-level ---
    assert len(cli_lrs) == len(legacy_lrs) == steps, \
        f'step count mismatch: cli={len(cli_lrs)} legacy={len(legacy_lrs)}'
    lr_mismatch = [(i, cli_lrs[i], legacy_lrs[i]) for i in range(steps) if cli_lrs[i] != legacy_lrs[i]]
    assert not lr_mismatch, (f'lr differs from legacy at {len(lr_mismatch)}/{steps} steps (the schedule mapping is '
                             f'wrong, not a precision issue); first 3: {lr_mismatch[:3]}')

    # --- loss: absolute gaps, not relative (loss dips near ~0.1, where a tiny gap reads as huge %) ---
    n = min(len(cli_losses), len(legacy_losses))
    assert all(x == x for x in cli_losses + legacy_losses), \
        f'NaN loss: cli={cli_losses} legacy={legacy_losses}'

    gaps = [abs(cli_losses[i] - legacy_losses[i]) for i in range(n)]
    for i in range(min(4, n)):
        assert gaps[i] < 0.30, (f'step {i} (forward-dominated) absolute loss gap {gaps[i]:.4f} exceeds 0.30 '
                                f'(cli={cli_losses[i]:.6f} legacy={legacy_losses[i]:.6f})')
    for i in range(4, n):
        assert gaps[i] < 0.08, (f'step {i} absolute loss gap {gaps[i]:.4f} exceeds 0.08 '
                                f'(cli={cli_losses[i]:.6f} legacy={legacy_losses[i]:.6f})')

    mean_gap = sum(gaps) / n
    assert mean_gap < 0.02, (
        f'mean absolute loss gap over {n} steps is {mean_gap:.4f} (limit 0.02) -- the trajectories '
        f'are drifting apart, not just jittering')

    # A step offset would make the shifted comparison the better one; assert it is NOT, so a
    # reintroduced partial-batch mismatch cannot hide inside the bands above.
    if n > 5:
        shifted = [abs(cli_losses[i] - legacy_losses[i - 1]) for i in range(1, n)]
        assert sum(shifted) / len(shifted) > mean_gap, (
            'the one-step-shifted comparison fits better than the aligned one -- dev and legacy are '
            'off by a step again (check drop_last / partial-batch handling)')

    assert max(cli_losses) < 20 and max(legacy_losses) < 20, 'a side diverged'


def _run_resume_phase(phase, out_dir, result_path, *, resume_from=None, steps=3):
    """Launch _megatron_resume_runner.py for ONE phase as a fresh torchrun subprocess (mode='local').

    Each phase runs in its own clean process (no shared Megatron/TE global state). Returns the
    result dict {phase, losses, weights_path, optim_dir} read back from result_path.
    """
    import sys

    runner = Runners.path('megatron_resume')
    ports = {'A': _master_port(5), 'B': _master_port(6), 'cont': _master_port(7), 'resume_cont': _master_port(8)}
    cmd = [
        sys.executable,
        '-m',
        'torch.distributed.run',
        '--nproc_per_node=2',
        f'--master_port={ports[phase]}',
        runner,
        '--phase',
        phase,
        '--out',
        result_path,
        '--out_dir',
        out_dir,
        '--steps',
        str(steps),
    ]
    if resume_from is not None:
        cmd += ['--resume_from', resume_from]
    out, err = _run_torchrun(cmd)
    if not os.path.exists(result_path):
        raise AssertionError(f'resume phase {phase} produced no result file. stdout tail:\n{out[-2000:]}\n'
                             f'stderr tail:\n{err[-3000:]}')
    with open(result_path) as f:
        return json.load(f)


@pytest.mark.slow
def test_run_sft_megatron_local_save_resume(tmp_path):
    """Megatron mode='local' (torchrun) save + resume closed loop, 3-layer criteria.

    Guards the RESTORE: load_state_dict(strict=False) silently tolerates missing/misplaced shards.
      1. weights bit-exact: phase B inits from a DIFFERENT seed (999), resumes A, trains 0 steps --
         a complete resume overwrites the init entirely, so max|diff| must be 0.
      2. optimizer dist-ckpt file sets equal (both DP shards + metadata); numeric momentum fidelity
         is covered by layer 3 instead.
      3. trajectory: interrupt-resume vs continuous training must overlap-match (the only signal
         that momentum was restored, not zeroed). lr=1e-6 keeps the trajectory smooth; bands:
         resume-immediate step abs < 1e-3, later overlapping steps abs < 1e-2.
    """
    if torch.cuda.device_count() < 2:
        pytest.skip('needs >=2 GPUs (twinkle MegatronModel requires world_size>=2)')

    from safetensors.torch import load_file
    steps = 3
    out = str(tmp_path / 'rz')

    # --- layers 1+2: seed-differentiated weight bit-exact + optimizer existence ---
    a = _run_resume_phase('A', out, str(tmp_path / 'A.json'), steps=steps)
    b = _run_resume_phase('B', out, str(tmp_path / 'B.json'), resume_from=os.path.join(out, 'ckpt-A'), steps=steps)

    wa, wb = load_file(a['weights_path']), load_file(b['weights_path'])
    common = [k for k in wa if k in wb]
    assert common and not [k for k in wa if k not in wb], \
        f'weight key mismatch: A-only={[k for k in wa if k not in wb][:4]}'
    max_diff = max((wa[k].float() - wb[k].float()).abs().max().item() for k in common)
    print(f'\nresume MAIN: weights max|diff|={max_diff:.3e} over {len(common)} params')
    assert max_diff == 0.0, (f'resume did NOT fully restore weights (strict=False silently dropped a shard?): '
                             f'seed-999 phase B != seed-0 phase A, max|diff|={max_diff:.3e} over {len(common)} params')

    a_optim = set(os.listdir(a['optim_dir']))
    b_optim = set(os.listdir(b['optim_dir']))
    print(f'resume SECONDARY: optim files A={sorted(a_optim)} B={sorted(b_optim)}')
    assert a_optim == b_optim and any(f.endswith('.distcp') for f in a_optim), \
        f'optimizer dist-ckpt file set differs / no shards: A={sorted(a_optim)} B={sorted(b_optim)}'

    # --- layer 3 (must): interrupt-resume vs continuous trajectory ---
    cont = _run_resume_phase('cont', out, str(tmp_path / 'cont.json'), steps=steps)['losses']
    # free cont's ckpt before resume_cont writes its own (each fp32+optim ckpt is ~7GB; /tmp is 30GB)
    import shutil
    shutil.rmtree(os.path.join(out, 'ckpt-cont'), ignore_errors=True)
    rc = _run_resume_phase(
        'resume_cont', out, str(tmp_path / 'rc.json'), resume_from=os.path.join(out, 'ckpt-A'), steps=steps)['losses']

    # cont = [s1..s2N]; resume_cont = [s(N+1)..s2N]. Overlap starts at cont[steps].
    overlap = [(cont[steps + i], rc[i]) for i in range(len(rc)) if steps + i < len(cont)]
    print(f'\nresume TRAJECTORY: cont={cont} resume_cont={rc} overlap={overlap}')
    assert overlap, f'no overlapping steps: cont={cont} resume_cont={rc}'
    for i, (c, r) in enumerate(overlap):
        diff = abs(c - r)
        limit = 1e-3 if i == 0 else 1e-2  # i==0 is the resume-immediate step (momentum-most-sensitive)
        assert diff < limit, (f'resume trajectory step {i} (cont={c:.6f} vs resume_cont={r:.6f}) diff={diff:.3e} '
                              f'>= {limit} -> optimizer momentum not restored to saved values (loaded as zero?)')

    # Cleanup after the assertions: ckpt-A is a later phase's INPUT so it must survive until every
    # phase has run; on failure the checkpoints are kept as evidence.
    shutil.rmtree(out, ignore_errors=True)


def _write_imbalanced_dataset(path):
    """Two samples differing in BOTH token count and per-token loss -- both differences are needed:
    a token-weighted global mean and an avg-of-avg coincide when per-rank token counts match OR
    per-token losses match, so only this combination separates them beyond bf16 noise."""
    rows = [
        {
            'messages': [{
                'role': 'user',
                'content': 'What is 2+2?'
            }, {
                'role': 'assistant',
                'content': '4.'
            }]
        },
        {
            'messages': [{
                'role': 'user',
                'content': 'Repeat this code exactly.'
            }, {
                'role': 'assistant',
                'content': ' '.join(['qx7', 'zzp', '44b', 'kkv', 'w9q'] * 12)
            }]
        },
    ]
    with open(path, 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')


def _run_hf_shape(shape, data_path, out_dir, result_prefix, npu_tuner=None):
    """Launch _hf_dp_runner.py for ONE shape; returns one result dict per rank.

    dp2 goes through torchrun; single is a plain process (WORLD_SIZE unset -> twinkle default dp=1
    mesh). Both use _run_torchrun for its process-group kill on timeout.
    """
    import sys

    runner = Runners.path('hf_dp')
    cmd = [sys.executable]
    if shape == 'dp2':
        cmd += ['-m', 'torch.distributed.run', '--nproc_per_node=2', f'--master_port={_master_port(9)}']
    cmd += [runner, '--shape', shape, '--data', data_path, '--out', result_prefix, '--out_dir', out_dir]
    if npu_tuner:
        cmd += ['--npu_tuner', npu_tuner]
    proc = Runners.launch(cmd)
    out, err = proc.stdout, proc.stderr
    assert proc.returncode == 0, f'{shape} failed ({proc.returncode}): {out[-2000:]}\n{err[-5000:]}'

    results = []
    for rank in range(2 if shape == 'dp2' else 1):
        path = f'{result_prefix}.rank{rank}.json'
        if not os.path.exists(path):
            raise AssertionError(f'{shape} runner produced no result for rank {rank}. stdout tail:\n{out[-2000:]}\n'
                                 f'stderr tail:\n{err[-3000:]}')
        with open(path) as f:
            results.append(json.load(f))
    return results


@pytest.mark.slow
def test_run_sft_hf_dp_loss_is_globally_token_weighted(tmp_path):
    """2-GPU transformers SFT must train on (and report) the GLOBAL token-weighted loss.

    With device_mesh=None every rank normalises by its OWN token count (avg-of-avg instead of
    global_sum_grad / global_num_tokens) -- invisible on one GPU. Reference: the same two samples
    in one process (bs=2), which reports sum_loss/total_tokens; the deliberately imbalanced rows
    put a broken aggregation tens of percent away. Three assertions: mesh plumbing (dp world size
    2, dp group built -- the gradient divisor), cross-rank identity (the gather happened), and
    value equality with the single-process mean (rel < 2e-2 bf16 band).
    """
    if torch.cuda.device_count() < 2:
        pytest.skip('needs >=2 GPUs')

    _check_hf_dp(tmp_path)


@pytest.mark.slow
@pytest.mark.skipif(os.environ.get('SWIFT_NPU_CI') != '1', reason='requires a dedicated two-NPU runner')
@pytest.mark.parametrize('tuner', ['full', 'lora'])
def test_hccl_sft_matches_single_npu(tmp_path, tuner):
    """Run the same global batch on one and two NPUs and verify the optimizer update on both ranks."""
    assert torch.npu.is_available() and torch.npu.device_count() == 2
    dp2, single = _check_hf_dp(tmp_path, tuner)
    assert [r['rank'] for r in dp2] == [0, 1]
    assert [r['device'] for r in dp2] == ['npu:0', 'npu:1']
    assert single['device'] == 'npu:0' and single['dp_world_size'] == 1
    for result in [*dp2, single]:
        loss, = result['losses']
        norm, = result['grad_norms']
        assert math.isfinite(loss) and loss > 0
        assert math.isfinite(norm) and norm > 0
    assert dp2[0]['grad_norms'] == dp2[1]['grad_norms']
    assert dp2[0]['grad_norms'][0] == pytest.approx(single['grad_norms'][0], rel=0.1)
    print(f'{tuner} HCCL all-reduce and update verified: {dp2}, single={single}')


def _check_hf_dp(tmp_path, npu_tuner=None):
    data_path = str(tmp_path / 'imbalanced.jsonl')
    _write_imbalanced_dataset(data_path)

    dp2 = _run_hf_shape('dp2', data_path, str(tmp_path / 'dp2_out'), str(tmp_path / 'dp2'), npu_tuner)
    single = _run_hf_shape('single', data_path, str(tmp_path / 'single_out'), str(tmp_path / 'single'), npu_tuner)

    print(f'\nHF dp aggregation: dp2={[r["losses"] for r in dp2]} single={single[0]["losses"]}')
    for r in dp2:
        assert r['device_mesh_present'], (
            f'rank {r["rank"]}: device_mesh is None -- remote_class dropped it, so the gradient '
            'divisor is 1 instead of the dp world size (call twinkle.initialize before build_model)')
        assert r['dp_world_size'] == 2, (
            f'rank {r["rank"]}: mesh reports dp world size {r["dp_world_size"]}, not 2 -- the token '
            'count would be normalised by the wrong divisor')
        assert r['dp_group_present'], (
            f'rank {r["rank"]}: dp process group not built, so LossMetric skips its gather and this '
            "rank only ever reports its own loss (see set_optimizer's _ensure_optimizer_dp_groups)")

    assert dp2[0]['losses'] == dp2[1]['losses'], (
        f'ranks disagree: rank0={dp2[0]["losses"]} rank1={dp2[1]["losses"]} -- each is reporting its '
        'own loss instead of the dp-wide aggregate')

    ref, got = single[0]['losses'][0], dp2[0]['losses'][0]
    rel = abs(got - ref) / max(abs(ref), 1e-8)
    assert rel < 0.02, (f'dp2 loss {got:.6f} is not the global token-weighted mean {ref:.6f} (rel={rel:.2e}, limit '
                        '2e-2): the two shapes trained on the same two samples, so this gap is an aggregation '
                        'convention difference, not noise')
    return dp2, single[0]


def _accel_device_count() -> int:
    """Accelerator count, CUDA or NPU -- the cuda-only gates above all skip on an Ascend machine."""
    if torch.cuda.is_available():
        return torch.cuda.device_count()
    try:
        import torch_npu  # noqa: F401
        return torch.npu.device_count() if torch.npu.is_available() else 0
    except ImportError:
        return 0


def _flash_attn_available() -> bool:
    """Flash attention per twinkle's SP gate (transformers' is_flash_attn_available, which counts
    torch_npu/torch_xpu as flash-capable -- is_flash_attn_2_available alone would skip on Ascend)."""
    try:
        from transformers.modeling_flash_attention_utils import is_flash_attn_available
        return is_flash_attn_available()
    except Exception:
        return False


def _run_hf_sp_shape(shape, data_path, out_dir, result_prefix, padding_free, port_offset, nproc=None, sp_size=2):
    """Launch the hf_sp runner for ONE shape; returns one result dict per rank. Sibling of
    _run_hf_shape -- sp2 goes through torchrun (2 ranks, half a sequence each), single is a plain
    process. nproc overrides the rank count (torchrun x4 + sp_size=2 is the hybrid dp+sp layout)."""
    import sys

    if nproc is None:
        nproc = 2 if shape == 'sp2' else 1
    runner = Runners.path('hf_sp')
    cmd = [sys.executable]
    if nproc > 1:
        cmd += [
            '-m', 'torch.distributed.run', f'--nproc_per_node={nproc}', f'--master_port={_master_port(port_offset)}'
        ]
    cmd += [runner, '--shape', shape, '--data', data_path, '--out', result_prefix, '--out_dir', out_dir]
    if padding_free:
        cmd += ['--padding_free']
    if sp_size != 2:
        cmd += ['--sp_size', str(sp_size)]
    out, err = _run_torchrun(cmd)

    results = []
    for rank in range(nproc):
        path = f'{result_prefix}.rank{rank}.json'
        if not os.path.exists(path):
            raise AssertionError(f'{shape} runner produced no result for rank {rank}. stdout tail:\n{out[-2000:]}\n'
                                 f'stderr tail:\n{err[-3000:]}')
        with open(path) as f:
            results.append(json.load(f))
    return results


@pytest.mark.slow
@pytest.mark.parametrize('padding_free', [False, True])
def test_run_sft_hf_sp_matches_single(tmp_path, padding_free):
    """sp=2 transformers SFT must report the SAME loss as a single-process run on the same batch.

    Ulysses SP is a pure re-partition: each rank computes half of every sequence and
    gather_loss_tensors reassembles the global token-weighted loss. padding_free=True runs the
    variable-length path, gated on a flash attention kernel (skips where unavailable). Asserts
    mesh plumbing (ulysses=2, data_world=1, sp_strategy), cross-rank identity, and value equality
    (rel < 2e-2).
    """
    if _accel_device_count() < 2:
        pytest.skip('needs >=2 accelerators')
    if padding_free and not _flash_attn_available():
        pytest.skip('padding_free + SP requires flash attention (flash_attn/torch_npu), not available')

    data_path = str(tmp_path / 'toy_sft.jsonl')
    _write_toy_dataset(data_path)
    port_offset = 12 if padding_free else 11
    tag = 'pf' if padding_free else 'pad'

    sp2 = _run_hf_sp_shape('sp2', data_path, str(tmp_path / f'sp2_{tag}_out'), str(tmp_path / f'sp2_{tag}'),
                           padding_free, port_offset)
    single = _run_hf_sp_shape('single', data_path, str(tmp_path / f'single_{tag}_out'), str(tmp_path / f'single_{tag}'),
                              padding_free, port_offset + 2)

    print(f'\nHF sp (padding_free={padding_free}): sp2={[r["losses"] for r in sp2]} single={single[0]["losses"]}')
    for r in sp2:
        assert r['ulysses_size'] == 2, (
            f'rank {r["rank"]}: mesh ulysses_size={r["ulysses_size"]}, not 2 -- the SP mesh did not '
            'reach TransformersModel (build_dp_mesh / device_mesh kwarg broken)')
        assert r['data_world_size'] == 1, (
            f'rank {r["rank"]}: data_world_size={r["data_world_size"]}, not world/ulysses=1 -- the '
            'loader would hand SP peers different samples')
        assert r['enable_sp'], f'rank {r["rank"]}: model._enable_sp is False -- SP did not activate'
        assert r['sp_strategy_present'], (
            f'rank {r["rank"]}: sp_strategy never constructed -- the first-forward lazy init did not run')

    assert sp2[0]['losses'] == sp2[1]['losses'], (
        f'SP ranks disagree: rank0={sp2[0]["losses"]} rank1={sp2[1]["losses"]} -- gather_loss_tensors '
        'did not replicate the loss across the SP group')

    ref, got = single[0]['losses'][0], sp2[0]['losses'][0]
    rel = abs(got - ref) / max(abs(ref), 1e-8)
    assert rel < 0.02, (f'sp2 loss {got:.6f} != single-process loss {ref:.6f} (rel={rel:.2e}, limit 2e-2): SP is '
                        'a pure re-partition over the same global batch, so this gap is a real split/gather '
                        'bug, not noise')


@pytest.mark.slow
@pytest.mark.parametrize('padding_free', [False, True])
def test_run_sft_hf_sp_hybrid_dp(tmp_path, padding_free):
    """Hybrid layout: torchrun x4 with sp=2 -- data_world_size=2, the two SP groups train on
    DIFFERENT data slices (data_rank = rank // ulysses_size). Baseline: torchrun x2 with sp=1.

    With shuffle off, hybrid rank 2d must report the baseline rank d loss (rel < 2e-2), each SP
    pair must agree exactly, and the mesh plumbing (ulysses=2, data_world=2, data_rank==rank//2,
    sp_strategy) must hold.
    """
    if _accel_device_count() < 4:
        pytest.skip('needs >=4 accelerators for the world=4 / sp=2 hybrid layout')
    if padding_free and not _flash_attn_available():
        pytest.skip('padding_free + SP requires flash attention (flash_attn/torch_npu), not available')

    data_path = str(tmp_path / 'toy_sft.jsonl')
    _write_toy_dataset(data_path)
    port_offset = 14 if padding_free else 13
    tag = 'pf' if padding_free else 'pad'

    hybrid = _run_hf_sp_shape(
        'sp2',
        data_path,
        str(tmp_path / f'hybrid_{tag}_out'),
        str(tmp_path / f'hybrid_{tag}'),
        padding_free,
        port_offset,
        nproc=4)
    dp2 = _run_hf_sp_shape(
        'single',
        data_path,
        str(tmp_path / f'dp2_{tag}_out'),
        str(tmp_path / f'dp2_{tag}'),
        padding_free,
        port_offset + 2,
        nproc=2)

    print(f'\nHF sp hybrid (padding_free={padding_free}): '
          f'hybrid={[r["losses"] for r in hybrid]} dp2={[r["losses"] for r in dp2]}')
    for r in hybrid:
        assert r['world_size'] == 4 and r['ulysses_size'] == 2, (
            f'rank {r["rank"]}: world={r["world_size"]} ulysses={r["ulysses_size"]} -- expected the '
            'world=4 / sp=2 hybrid mesh')
        assert r['data_world_size'] == 2, (
            f'rank {r["rank"]}: data_world_size={r["data_world_size"]}, not world/ulysses=2 -- the '
            'loader layout did not switch to the hybrid mesh')
        assert r['data_rank'] == r['rank'] // 2, (
            f'rank {r["rank"]}: data_rank={r["data_rank"]}, expected rank//2={r["rank"] // 2} -- '
            'data_rank = dp_rank // ulysses_size mapping broken; SP peers would see different samples')
        assert r['enable_sp'] and r['sp_strategy_present'], (
            f'rank {r["rank"]}: SP did not activate (enable_sp={r["enable_sp"]}, '
            f'sp_strategy={r["sp_strategy_present"]})')

    assert hybrid[0]['losses'] == hybrid[1]['losses'] and hybrid[2]['losses'] == hybrid[3]['losses'], (
        f'SP pairs disagree: {[r["losses"] for r in hybrid]} -- gather_loss_tensors did not replicate '
        'the loss within each SP group')

    for h_rank, d_rank in ((0, 0), (2, 1)):
        ref, got = dp2[d_rank]['losses'][0], hybrid[h_rank]['losses'][0]
        rel = abs(got - ref) / max(abs(ref), 1e-8)
        assert rel < 0.02, (f'hybrid rank{h_rank} loss {got:.6f} != dp2 rank{d_rank} loss {ref:.6f} (rel={rel:.2e}, '
                            'limit 2e-2): same data slice, SP a pure re-partition -- a real gap is a split/gather bug')


@pytest.mark.slow
def test_run_sft_megatron_mtp_end_to_end(tmp_path):
    """Joint MTP training on the megatron backend (mcore-bridge, DP=2, fp32).

    mtp_num_layers=1 builds and trains one MTP head and drains the per-depth mtp_loss into the step
    record; heads built but never trained fail quietly, so the record keys and a finite non-zero
    mtp loss are the assertion. No enable flag: the depth IS the switch.
    """
    if torch.cuda.device_count() < 2:
        pytest.skip('needs >=2 GPUs (twinkle MegatronModel requires world_size>=2)')

    data_path = str(tmp_path / 'toy_sft.jsonl')
    _write_toy_dataset(data_path)
    history = _run_megatron_sft(
        'mcore-bridge',
        data_path,
        str(tmp_path / 'out_mtp'),
        # 'unfused': this box's driver disables TE's flash/fused kernels. mtp_allow_random_init:
        # the checkpoint ships NO MTP weights and the load fail-louds without this documented opt-in.
        model_overrides={
            'mtp_num_layers': 1,
            'mtp_loss_scaling_factor': 0.2,
            'mtp_allow_random_init': True,
            'attn_impl': 'unfused'
        })

    assert history, 'run_sft (megatron mtp) produced no optimizer steps'
    for record in history:
        assert record['loss'] == record['loss'] and abs(record['loss']) != float('inf'), record
        mtp = record.get('mtp_loss')
        assert mtp is not None, f'step {record.get("step")} carries no mtp_loss: the heads were built but never fed'
        assert mtp == mtp and 0.0 < mtp < 20.0, f'mtp_loss not a sane finite loss: {mtp}'
        assert 'mtp_1_loss' in record, 'per-depth mtp_1_loss missing from the step record'


@pytest.mark.slow
def test_run_sft_megatron_pp2_step1_loss_matches_dp1(tmp_path):
    """Splitting the world into a PP=2 pipeline must not change the math.

    PP=2 with world=2 means DP=1: each rank holds half the layers. Same model/data/hparams as the
    DP=2 run, fp32, so the step-1 loss must agree to reduction-order noise.
    """
    if torch.cuda.device_count() < 2:
        pytest.skip('needs >=2 GPUs (twinkle MegatronModel requires world_size>=2)')

    data_path = str(tmp_path / 'toy_sft.jsonl')
    _write_toy_dataset(data_path)
    # Same 4 samples per optimizer step on both layouts: DP=2 x per-device 2 == PP=2 (DP=1) x 4
    # (the global batch is per_device * data_world_size, and drop_last keeps whole groups only).
    dp2 = _run_megatron_sft(
        'mcore-bridge',
        data_path,
        str(tmp_path / 'out_dp2'),
        per_device_batch=2,
        model_overrides={'attn_impl': 'unfused'})
    reset_twinkle_runtime()
    pp2 = _run_megatron_sft(
        'mcore-bridge',
        data_path,
        str(tmp_path / 'out_pp2'),
        per_device_batch=4,
        pipeline_model_parallel_size=2,
        model_overrides={'attn_impl': 'unfused'})

    dp2_losses = [r['loss'] for r in dp2]
    pp2_losses = [r['loss'] for r in pp2]
    print(f'\npp split: dp2={dp2_losses} pp2={pp2_losses}')
    assert dp2_losses and pp2_losses, f'empty history: dp2={dp2_losses} pp2={pp2_losses}'
    diff = abs(dp2_losses[0] - pp2_losses[0])
    assert diff < 1e-3, (f'PP=2 step-1 loss {pp2_losses[0]:.6f} vs DP=2 {dp2_losses[0]:.6f} '
                         f'diff {diff:.2e} -> the pipeline split changed the math, not just reduction order')
