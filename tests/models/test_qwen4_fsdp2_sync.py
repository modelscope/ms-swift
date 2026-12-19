# Copyright (c) ModelScope Contributors. All rights reserved.
import json
import pytest
from accelerate.utils import GradientAccumulationPlugin
from transformers.trainer_pt_utils import AcceleratorConfig

from swift.arguments import sft_args as sft_args_module
from swift.arguments.sft_args import SftArguments
from swift.trainers import Seq2SeqTrainingArguments


@pytest.fixture(autouse=True)
def _clean_fsdp_env(monkeypatch):
    for key in (
            'ACCELERATE_USE_FSDP',
            'FSDP_VERSION',
            'FSDP_CPU_RAM_EFFICIENT_LOADING',
            'TORCH_NCCL_AVOID_RECORD_STREAMS',
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(sft_args_module, 'is_mp', lambda: False)


def _make_args(
    *,
    model_type='qwen4_moe',
    fsdp=None,
    fsdp_config=None,
    deepspeed=None,
    gradient_accumulation_steps=4,
    accelerator_config=None,
    sequence_parallel_size=1,
    run_init_fsdp=False,
):
    args = SftArguments.__new__(SftArguments)
    args.model_type = model_type
    args.fsdp = fsdp
    args.fsdp_config = fsdp_config if fsdp_config is not None else {}
    args.deepspeed = deepspeed
    args.use_ray = False
    args.save_only_model = False
    args.gradient_checkpointing = False
    args.gradient_accumulation_steps = gradient_accumulation_steps
    args.accelerator_config = accelerator_config
    args.sequence_parallel_size = sequence_parallel_size
    if run_init_fsdp:
        args._init_fsdp()
    if getattr(args, 'accelerator_config', None) is None:
        args.accelerator_config = {'dispatch_batches': False}
    args._init_fsdp2_accelerator_config()
    return args


@pytest.mark.parametrize('model_type', ['qwen4', 'qwen4_moe', 'qwen4_exp'])
def test_qwen4_fsdp2_preset_enables_sync_each_batch(model_type):
    args = _make_args(model_type=model_type, fsdp='fsdp2', gradient_accumulation_steps=4, run_init_fsdp=True)
    assert args.accelerator_config == {
        'dispatch_batches': False,
        'gradient_accumulation_kwargs': {
            'sync_each_batch': True,
        },
    }


def test_qwen4_fsdp2_auto_grad_accum_none_enables_sync_each_batch():
    args = _make_args(model_type='qwen4_moe', fsdp='fsdp2', gradient_accumulation_steps=None, run_init_fsdp=True)
    assert args.accelerator_config['gradient_accumulation_kwargs']['sync_each_batch'] is True


def test_qwen4_fsdp2_via_accelerate_env_enables_sync_each_batch(monkeypatch):
    monkeypatch.setenv('ACCELERATE_USE_FSDP', 'true')
    monkeypatch.setenv('FSDP_VERSION', '2')
    args = _make_args(model_type='qwen4_moe', fsdp=None, gradient_accumulation_steps=4, run_init_fsdp=True)
    assert args.accelerator_config['gradient_accumulation_kwargs']['sync_each_batch'] is True


def test_qwen4_fsdp2_preserves_existing_accelerator_config_and_does_not_mutate_input(tmp_path):
    inner = {'num_steps': 4}
    user_dict = {'dispatch_batches': True, 'split_batches': False, 'gradient_accumulation_kwargs': inner}
    args = _make_args(
        model_type='qwen4_moe',
        fsdp='fsdp2',
        gradient_accumulation_steps=1,
        accelerator_config=user_dict,
        run_init_fsdp=True,
    )
    assert args.accelerator_config == {
        'dispatch_batches': True,
        'split_batches': False,
        'gradient_accumulation_kwargs': {
            'num_steps': 4,
            'sync_each_batch': True,
        },
    }
    assert 'sync_each_batch' not in inner

    # JSON string format with gradient_accumulation_kwargs=None
    args_str = _make_args(
        model_type='qwen4_moe',
        fsdp='fsdp2',
        gradient_accumulation_steps=4,
        accelerator_config='{"dispatch_batches": false, "gradient_accumulation_kwargs": null}',
        run_init_fsdp=True,
    )
    assert args_str.accelerator_config == {
        'dispatch_batches': False,
        'gradient_accumulation_kwargs': {
            'sync_each_batch': True,
        },
    }

    # JSON file path format
    cfg_path = tmp_path / 'acc.json'
    cfg_path.write_text(json.dumps({'dispatch_batches': False, 'non_blocking': True}), encoding='utf-8')
    args_file = _make_args(
        model_type='qwen4_moe',
        fsdp='fsdp2',
        gradient_accumulation_steps=4,
        accelerator_config=str(cfg_path),
        run_init_fsdp=True,
    )
    assert args_file.accelerator_config == {
        'dispatch_batches': False,
        'non_blocking': True,
        'gradient_accumulation_kwargs': {
            'sync_each_batch': True,
        },
    }

    # AcceleratorConfig dataclass instance
    acc_obj = AcceleratorConfig(dispatch_batches=False, non_blocking=True)
    args_obj = _make_args(
        model_type='qwen4_moe',
        fsdp='fsdp2',
        gradient_accumulation_steps=4,
        accelerator_config=acc_obj,
        run_init_fsdp=True,
    )
    assert args_obj.accelerator_config['non_blocking'] is True
    assert args_obj.accelerator_config['gradient_accumulation_kwargs'] == {'sync_each_batch': True}


@pytest.mark.parametrize('fmt', ['dict', 'json_str', 'json_file', 'dataclass'])
def test_qwen4_fsdp2_respects_explicit_sync_each_batch_false(tmp_path, caplog, fmt):
    payload = {'dispatch_batches': False, 'gradient_accumulation_kwargs': {'sync_each_batch': False}}
    if fmt == 'dict':
        acc_cfg = payload
    elif fmt == 'json_str':
        acc_cfg = json.dumps(payload)
    elif fmt == 'json_file':
        p = tmp_path / 'acc_override.json'
        p.write_text(json.dumps(payload), encoding='utf-8')
        acc_cfg = str(p)
    else:
        acc_cfg = AcceleratorConfig(**payload)

    with caplog.at_level('WARNING'):
        args = _make_args(
            model_type='qwen4_moe',
            fsdp='fsdp2',
            gradient_accumulation_steps=4,
            accelerator_config=acc_cfg,
            run_init_fsdp=True,
        )

    if fmt == 'dict':
        assert args.accelerator_config['gradient_accumulation_kwargs']['sync_each_batch'] is False
    elif fmt == 'dataclass':
        assert args.accelerator_config.gradient_accumulation_kwargs['sync_each_batch'] is False
    else:
        parsed = json.loads(args.accelerator_config) if fmt == 'json_str' else json.loads(
            (tmp_path / 'acc_override.json').read_text(encoding='utf-8'))
        assert parsed['gradient_accumulation_kwargs']['sync_each_batch'] is False
    assert 'sync_each_batch=False' in caplog.text


@pytest.mark.parametrize('model_type', ['qwen3', 'qwen2_5', 'llama', None])
def test_non_qwen4_fsdp2_leaves_accelerator_config_unchanged(model_type):
    args = _make_args(model_type=model_type, fsdp='fsdp2', gradient_accumulation_steps=4, run_init_fsdp=True)
    assert args.accelerator_config == {'dispatch_batches': False}


def test_non_fsdp2_backends_leave_accelerator_config_unchanged(monkeypatch):
    # Plain DDP
    args_ddp = _make_args(model_type='qwen4_moe', fsdp=None, gradient_accumulation_steps=4, run_init_fsdp=True)
    assert args_ddp.accelerator_config == {'dispatch_batches': False}

    # FSDP1 (fsdp_version=1)
    args_fsdp1 = _make_args(
        model_type='qwen4_moe',
        fsdp='full_shard auto_wrap',
        fsdp_config={'fsdp_version': 1},
        gradient_accumulation_steps=4,
    )
    assert args_fsdp1.accelerator_config == {'dispatch_batches': False}

    # DeepSpeed overrides even if stale FSDP env vars are present
    monkeypatch.setenv('ACCELERATE_USE_FSDP', 'true')
    monkeypatch.setenv('FSDP_VERSION', '2')
    args_ds = _make_args(
        model_type='qwen4_moe',
        fsdp=None,
        deepspeed={'zero_optimization': {
            'stage': 2
        }},
        gradient_accumulation_steps=4,
        run_init_fsdp=True,
    )
    assert args_ds.accelerator_config == {'dispatch_batches': False}


def test_grad_accum_one_and_sequence_parallel_behavior():
    args_ga1 = _make_args(
        model_type='qwen4_moe',
        fsdp='fsdp2',
        gradient_accumulation_steps=1,
        sequence_parallel_size=1,
        run_init_fsdp=True,
    )
    assert args_ga1.accelerator_config == {'dispatch_batches': False}

    args_sp = _make_args(
        model_type='qwen4_moe',
        fsdp='fsdp2',
        gradient_accumulation_steps=1,
        sequence_parallel_size=2,
        run_init_fsdp=True,
    )
    assert args_sp.accelerator_config['gradient_accumulation_kwargs']['sync_each_batch'] is True


def test_end_to_end_training_args_wires_gradient_accumulation_plugin(tmp_path):
    args = _make_args(model_type='qwen4_moe', fsdp='fsdp2', gradient_accumulation_steps=4, run_init_fsdp=True)
    training_args = Seq2SeqTrainingArguments(
        output_dir=str(tmp_path),
        gradient_accumulation_steps=4,
        accelerator_config=args.accelerator_config,
    )
    assert isinstance(training_args.accelerator_config, AcceleratorConfig)
    grad_acc_kwargs = dict(training_args.accelerator_config.gradient_accumulation_kwargs)
    assert grad_acc_kwargs == {'sync_each_batch': True}
    plugin = GradientAccumulationPlugin(num_steps=1, **grad_acc_kwargs)
    assert plugin.sync_each_batch is True


def test_sft_arguments_post_init_wires_sync_each_batch_before_training_args(monkeypatch, tmp_path):
    from types import SimpleNamespace

    captured = {}

    def fake_get_training_args(self_args):
        captured['accelerator_config'] = self_args.accelerator_config
        return SimpleNamespace(remove_unused_columns=True)

    monkeypatch.setattr(sft_args_module.BaseArguments, '__post_init__', lambda self: None)
    monkeypatch.setattr(sft_args_module.TunerArguments, '__post_init__', lambda self: None)
    monkeypatch.setattr(SftArguments, '_init_override', lambda self: None)
    monkeypatch.setattr(SftArguments, '_check_padding_free', lambda self: None)
    monkeypatch.setattr(SftArguments, '_init_device', lambda self: None)
    monkeypatch.setattr(SftArguments, '_add_version', lambda self: None)
    monkeypatch.setattr(sft_args_module.TrainerFactory, 'get_training_args', staticmethod(fake_get_training_args))

    args = SftArguments.__new__(SftArguments)
    args.resume_from_checkpoint = None
    args.task_type = 'causal_lm'
    args.vit_gradient_checkpointing = None
    args.gradient_checkpointing = False
    args.optimizer = 'adamw'
    args.dataset = ['dummy']
    args.cached_dataset = []
    args.deepspeed = None
    args.fsdp = 'fsdp2'
    args.fsdp_config = {}
    args.use_ray = False
    args.save_only_model = False
    args.model_type = 'qwen4_moe'
    args.gradient_accumulation_steps = 4
    args.accelerator_config = None
    args.eval_dataset = []
    args._val_dataset_exists = False
    args.report_to = []
    args.output_dir = str(tmp_path)

    SftArguments.__post_init__(args)

    assert captured['accelerator_config'] == {
        'dispatch_batches': False,
        'gradient_accumulation_kwargs': {
            'sync_each_batch': True,
        },
    }
    assert args.training_args.remove_unused_columns is False
