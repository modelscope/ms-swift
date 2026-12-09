# Copyright (c) ModelScope Contributors. All rights reserved.
import os
import pytest

from tests.v5.feature.examples.conftest import MODEL_INSTRUCT, MODEL_THINK, assert_smoke

pytestmark = [pytest.mark.slow, pytest.mark.accel(1)]


def _run(argv, out_dir, task_type='causal_lm'):
    from swift.dev.cli.sft import sft_main
    history = sft_main(argv)
    return assert_smoke(history, out_dir, task_type)


def _snapshot_kernel_targets():
    """Every attribute ``twinkle.kernel.kernelize`` may replace, module-level AND class-level.

    kernelize setattr's module functions and ``nn.Module`` subclass ``forward`` alike; both are
    process-global with no inverse, so both must be restored or a later CPU-only forward hits
    the installed Triton kernels.
    """
    import importlib
    import inspect

    from twinkle.kernel.config import DEFAULT_KERNEL_CONFIG

    saved = []
    for path in DEFAULT_KERNEL_CONFIG:
        parts = path.split('.')
        owner = None
        for i in range(len(parts) - 1, 0, -1):
            try:
                owner = importlib.import_module('.'.join(parts[:i]))
                rest = parts[i:]
                break
            except Exception:
                continue  # family absent in this transformers build -- kernelize skips it too
        if owner is None:
            continue
        for seg in rest[:-1]:
            if not hasattr(owner, seg):
                owner = None
                break
            owner = getattr(owner, seg)
        if owner is None or not hasattr(owner, rest[-1]):
            continue
        leaf = getattr(owner, rest[-1])
        saved.append((owner, rest[-1], leaf))
        if inspect.isclass(leaf) and hasattr(leaf, 'forward'):
            saved.append((leaf, 'forward', leaf.forward))
    return saved


def test_liger_example_smokes(tmp_path, sft_rows):
    """examples/train/liger/train.sh: ``--use_liger_kernel true`` + the fused-linear-CE config,
    verbatim (kernel substitution is exactly what a broken flag would break)."""
    out_dir = str(tmp_path / 'liger_out')
    # kernelize's setattr patches outlive this test and break later CPU-only HF generate() with
    # Triton pointer errors, so every patched target must be restored in the finally below.
    saved_kernel_targets = _snapshot_kernel_targets()
    try:
        _run([
            '--model',
            MODEL_INSTRUCT,
            '--task_type',
            'causal_lm',
            '--torch_dtype',
            'bfloat16',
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
            '--use_liger_kernel',
            'true',
            '--liger_kernel_config',
            '{"fused_linear_cross_entropy": true}',
            '--max_steps',
            '3',
            '--per_device_train_batch_size',
            '1',
            '--gradient_accumulation_steps',
            '8',
            '--learning_rate',
            '1e-4',
            '--lr_scheduler',
            'cosine',
            '--warmup_ratio',
            '0.05',
            '--max_length',
            '2048',
            '--logging_steps',
            '5',
            '--save_steps',
            '100',
            '--output_dir',
            out_dir,
            '--report_to',
            'none',
        ], out_dir)
    finally:
        for module, attr, original in saved_kernel_targets:
            setattr(module, attr, original)


def test_galore_example_smokes(tmp_path, sft_rows):
    """examples/train/galore/train.sh: full-param + adamw_torch with the GaLore rank/schedule
    knobs verbatim (the GaLore optimizer group split is the path under test)."""
    out_dir = str(tmp_path / 'galore_out')
    _run([
        '--model',
        MODEL_INSTRUCT,
        '--task_type',
        'causal_lm',
        '--torch_dtype',
        'bfloat16',
        '--dataset',
        sft_rows,
        '--tuner',
        'full',
        '--optim',
        'adamw_torch',
        '--use_galore',
        'true',
        '--galore_rank',
        '128',
        '--galore_update_proj_gap',
        '50',
        '--galore_scale',
        '1.0',
        '--max_steps',
        '3',
        '--per_device_train_batch_size',
        '1',
        '--gradient_accumulation_steps',
        '8',
        '--learning_rate',
        '1e-4',
        '--lr_scheduler',
        'cosine',
        '--warmup_ratio',
        '0.05',
        '--max_length',
        '2048',
        '--logging_steps',
        '5',
        '--save_steps',
        '100',
        '--output_dir',
        out_dir,
        '--report_to',
        'none',
    ], out_dir)


def test_muon_example_smokes(tmp_path, sft_rows):
    """examples/train/muon/train.sh: ``--optim muon`` full-param, verbatim."""
    out_dir = str(tmp_path / 'muon_out')
    _run([
        '--model',
        MODEL_INSTRUCT,
        '--task_type',
        'causal_lm',
        '--torch_dtype',
        'bfloat16',
        '--dataset',
        sft_rows,
        '--tuner',
        'full',
        '--optim',
        'muon',
        '--max_steps',
        '3',
        '--per_device_train_batch_size',
        '1',
        '--gradient_accumulation_steps',
        '8',
        '--learning_rate',
        '1e-4',
        '--lr_scheduler',
        'cosine',
        '--warmup_ratio',
        '0.05',
        '--max_length',
        '2048',
        '--logging_steps',
        '5',
        '--save_steps',
        '100',
        '--output_dir',
        out_dir,
        '--report_to',
        'none',
    ], out_dir)


def test_packing_example_smokes(tmp_path, sft_rows):
    """examples/train/packing/train.sh: ``--packing true`` binpack at 1024 on FA2, verbatim."""
    out_dir = str(tmp_path / 'packing_out')
    _run([
        '--model',
        MODEL_INSTRUCT,
        '--task_type',
        'causal_lm',
        '--torch_dtype',
        'bfloat16',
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
        '--packing',
        'true',
        '--packing_length',
        '1024',
        '--packing_strategy',
        'binpack',
        '--attn_impl',
        'flash_attention_2',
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
        '5',
        '--save_steps',
        '100',
        '--save_total_limit',
        '2',
        '--split_dataset_ratio',
        '0.01',
        '--output_dir',
        out_dir,
        '--report_to',
        'none',
    ], out_dir)


def test_padding_free_example_smokes(tmp_path, sft_rows):
    """examples/train/padding_free/train.sh: ``--padding_free true`` on FA2 with the script's
    wider batch (4 x 4), verbatim."""
    out_dir = str(tmp_path / 'pf_out')
    _run([
        '--model',
        MODEL_INSTRUCT,
        '--task_type',
        'causal_lm',
        '--torch_dtype',
        'bfloat16',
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
        '--padding_free',
        'true',
        '--attn_impl',
        'flash_attention_2',
        '--max_steps',
        '3',
        '--per_device_train_batch_size',
        '4',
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
        '5',
        '--save_steps',
        '100',
        '--save_total_limit',
        '2',
        '--split_dataset_ratio',
        '0.01',
        '--output_dir',
        out_dir,
        '--report_to',
        'none',
    ], out_dir)


def test_early_stop_example_smokes(tmp_path, sft_rows):
    """Eval + best-model tracking + early stop; cadence scales with the smoke volume and the split
    widens to 0.25 so the eval set is non-empty on 16 rows."""
    out_dir = str(tmp_path / 'es_out')
    _run([
        '--model',
        MODEL_INSTRUCT,
        '--task_type',
        'causal_lm',
        '--torch_dtype',
        'bfloat16',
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
        '--max_steps',
        '6',
        '--per_device_train_batch_size',
        '1',
        '--per_device_eval_batch_size',
        '1',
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
        '--eval_strategy',
        'steps',
        '--eval_steps',
        '2',
        '--metric_for_best_model',
        'eval_loss',
        '--greater_is_better',
        'false',
        '--load_best_model_at_end',
        'true',
        '--early_stop_interval',
        '2',
        '--logging_steps',
        '1',
        '--save_strategy',
        'steps',
        '--save_steps',
        '2',
        '--save_total_limit',
        '10',
        '--split_dataset_ratio',
        '0.25',
        '--output_dir',
        out_dir,
        '--report_to',
        'none',
    ], out_dir)


def test_think_model_example_smokes(tmp_path, sft_rows):
    """examples/train/think_model/train.sh: Qwen3-0.6B with ``--enable_thinking true`` (the
    thinking-block template contract), verbatim including the 4096 max_length."""
    out_dir = str(tmp_path / 'think_out')
    _run([
        '--model',
        MODEL_THINK,
        '--task_type',
        'causal_lm',
        '--enable_thinking',
        'true',
        '--torch_dtype',
        'bfloat16',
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
        '--max_steps',
        '3',
        '--per_device_train_batch_size',
        '1',
        '--gradient_accumulation_steps',
        '8',
        '--learning_rate',
        '1e-4',
        '--lr_scheduler',
        'cosine',
        '--warmup_ratio',
        '0.05',
        '--max_length',
        '4096',
        '--logging_steps',
        '5',
        '--save_steps',
        '100',
        '--save_total_limit',
        '2',
        '--split_dataset_ratio',
        '0.01',
        '--output_dir',
        out_dir,
        '--report_to',
        'none',
    ], out_dir)


def test_yaml_example_smokes(tmp_path, sft_rows):
    """Replay sft.yaml through the real ``parse_yaml_args`` expansion path (as ``cli_main`` does),
    with the smoke substitutions written into a copy of the yaml."""
    import shutil
    from pathlib import Path

    from swift.cli.main import parse_yaml_args

    src_yaml = Path(__file__).parents[4] / 'examples' / 'v5' / 'train' / 'yaml' / 'sft.yaml'
    out_dir = str(tmp_path / 'yaml_out')
    text = src_yaml.read_text(encoding='utf-8')
    text = text.replace("- 'swift/self-cognition#600'", f"- '{sft_rows}'")
    text = text.replace('num_train_epochs: 3', 'max_steps: 3')
    text = text.replace('output_dir: output', f'output_dir: {out_dir}')
    text = text.replace('report_to: tensorboard', "report_to:\n  - 'none'")
    smoke_yaml = tmp_path / 'sft.yaml'
    smoke_yaml.write_text(text, encoding='utf-8')

    # parse_yaml_args sets SWIFT_CONFIG_FILE and later children copy that file; restore the env here
    # or a leaked var points later torchrun children at this test's deleted tmp yaml.
    saved_config = os.environ.pop('SWIFT_CONFIG_FILE', None)
    try:
        argv = [str(smoke_yaml)]
        parse_yaml_args(argv)
        assert argv[0] == '--model', f'yaml expansion did not rewrite argv: {argv[:4]}'
        from swift.dev.cli.sft import sft_main
        history = sft_main(argv)
        assert_smoke(history, out_dir, 'causal_lm')
    finally:
        os.environ.pop('SWIFT_CONFIG_FILE', None)
        if saved_config is not None:
            os.environ['SWIFT_CONFIG_FILE'] = saved_config


def test_flash_attention_3_example_parses():
    """FA3 needs Hopper hardware, so only the parse surface is pinned: ``--attn_impl
    flash_attention_3`` must be a legal dev-CLI value, not silently mis-parsed."""
    from swift.dev.cli.sft import parse_sft_configs
    configs = parse_sft_configs([
        '--model',
        MODEL_INSTRUCT,
        '--task_type',
        'causal_lm',
        '--tuner',
        'lora',
        '--attn_impl',
        'flash_attention_3',
        '--max_steps',
        '1',
        '--output_dir',
        '/tmp/fa3_parse_only',
    ])
    assert configs['model_config'].attn_impl == 'flash_attention_3'
