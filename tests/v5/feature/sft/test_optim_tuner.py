# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest
import torch

pytestmark = [pytest.mark.slow, pytest.mark.accel(1)]

#: causal_lm CE over the ~151k Qwen vocab settles near ln(vocab) ~= 11.9; 20.0 sits above a correctly
#: mean-reduced run yet far below a sum-reduced or diverged one (task property, shared across files).
_CAUSAL_LM_MAX_LOSS = 20.0


def _tiny_sft_rows():
    """Four plain causal_lm rows -- the optimizer/tuner is the variable under test, not the data."""
    return [{
        'messages': [{
            'role': 'user',
            'content': q
        }, {
            'role': 'assistant',
            'content': a
        }]
    } for q, a in (('What is 2+2?', '2 + 2 equals 4.'), ('Say hello.', 'Hello! How can I help you?'),
                   ('Capital of France?', 'The capital of France is Paris.'), ('Name a color.', 'Blue is a color.'))]


def _run_causal_lm(model_path, data_path, out_dir, train_config, tuner_config=None):
    """Drive one real causal_lm run_sft on the shared 0.5B with a caller-supplied TrainConfig/tuner."""
    from swift.dev.config import CheckpointConfig, DatasetConfig, DistributedConfig, ModelConfig, TemplateConfig
    from swift.dev.recipe.sft.run_sft import run_sft
    return run_sft(
        ModelConfig(model=model_path, task_type='causal_lm', torch_dtype='bfloat16'),
        TemplateConfig(template='qwen2_5', max_length=256),
        DatasetConfig(dataset=[data_path], dataset_shuffle=False),
        train_config,
        # mode='local' explicit: one in-process run on a single card; the 'ray' default requires
        # nproc_per_node to size the Ray 'model' DeviceGroup.
        DistributedConfig(mode='local'),
        CheckpointConfig(),
        tuner_config,
        output_dir=out_dir,
    )


def _qgalore_available():
    """True when the external ``q_galore_torch`` package (QGaLore's quantized projection) is importable."""
    try:
        import q_galore_torch  # noqa: F401
    except ImportError:
        return False
    return True


@pytest.mark.parametrize('tuner', ['full', 'lora'])
def test_adamw_trains_full_and_lora(tmp_path, text_model_path, assert_trained, write_jsonl, tuner):
    """The AdamW default trains on both ends of the tuner axis: full-param and LoRA.

    ``full`` passes ``tuner_config=None``; ``lora`` trains only the adapters, with the weight-decay
    groups filtered by ``adapter_name``.
    """
    if not torch.cuda.is_available():
        pytest.skip('CUDA not available')
    from swift.dev.config import TrainConfig, TunerConfig

    data = write_jsonl(tmp_path / f'adamw_{tuner}_sft.jsonl', _tiny_sft_rows())
    out_dir = str(tmp_path / f'out_adamw_{tuner}')
    tuner_config = None if tuner == 'full' else TunerConfig(tuner='lora')
    history = _run_causal_lm(
        text_model_path, data, out_dir,
        TrainConfig(learning_rate=1e-4, per_device_train_batch_size=2, gradient_accumulation_steps=1, max_steps=3),
        tuner_config)
    assert_trained(history, out_dir, 'causal_lm', max_loss=_CAUSAL_LM_MAX_LOSS)


def test_adafactor_full_trains(tmp_path, text_model_path, assert_trained, write_jsonl):
    """optim='adafactor' resolves to HF's Adafactor (scale_parameter/relative_step off) and trains.

    The two forced flags match HF's trainer, not torch.optim.Adafactor's differing defaults; the
    higher lr is Adafactor's normal regime (it scales updates by the parameter RMS).
    """
    if not torch.cuda.is_available():
        pytest.skip('CUDA not available')
    from swift.dev.config import TrainConfig

    data = write_jsonl(tmp_path / 'adafactor_sft.jsonl', _tiny_sft_rows())
    out_dir = str(tmp_path / 'out_adafactor')
    history = _run_causal_lm(
        text_model_path, data, out_dir,
        TrainConfig(
            optim='adafactor',
            learning_rate=1e-3,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=1,
            max_steps=3))
    assert_trained(history, out_dir, 'causal_lm', max_loss=_CAUSAL_LM_MAX_LOSS)


def test_galore_full_trains(tmp_path, text_model_path, assert_trained, write_jsonl):
    """use_galore upgrades AdamW to GaLoreAdamW and trains the full-parameter gradient via projection.

    ``galore_update_proj_gap=2`` < ``max_steps=3`` so the projection is recomputed at least once.
    GaLore is full-parameter: ``tuner_config=None`` (validate refuses it alongside an adapter).
    """
    if not torch.cuda.is_available():
        pytest.skip('CUDA not available')
    from swift.dev.config import TrainConfig

    data = write_jsonl(tmp_path / 'galore_sft.jsonl', _tiny_sft_rows())
    out_dir = str(tmp_path / 'out_galore')
    history = _run_causal_lm(
        text_model_path, data, out_dir,
        TrainConfig(
            optim='adamw_torch',
            use_galore=True,
            galore_rank=8,
            galore_update_proj_gap=2,
            learning_rate=1e-4,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=1,
            max_steps=3))
    assert_trained(history, out_dir, 'causal_lm', max_loss=_CAUSAL_LM_MAX_LOSS)


def test_muon_full_trains(tmp_path, text_model_path, assert_trained, write_jsonl):
    """optim='muon' resolves to twinkle MuonClip + a muon_config and trains.

    Without the muon_config configure_optimizer builds, MuonClip degrades to plain momentum SGD;
    the muon_*/adam_* fields are left at their defaults to exercise the stock grouping.
    """
    if not torch.cuda.is_available():
        pytest.skip('CUDA not available')
    from swift.dev.config import TrainConfig

    data = write_jsonl(tmp_path / 'muon_sft.jsonl', _tiny_sft_rows())
    out_dir = str(tmp_path / 'out_muon')
    history = _run_causal_lm(
        text_model_path, data, out_dir,
        TrainConfig(
            optim='muon', learning_rate=1e-4, per_device_train_batch_size=2, gradient_accumulation_steps=1,
            max_steps=3))
    assert_trained(history, out_dir, 'causal_lm', max_loss=_CAUSAL_LM_MAX_LOSS)


def _read_safetensor(ckpt_dir, name):
    """Load one tensor by name from a checkpoint dir, single-file or sharded."""
    import glob
    from safetensors import safe_open

    for path in glob.glob(glob.escape(ckpt_dir) + '/*.safetensors'):
        with safe_open(path, framework='pt') as f:
            if name in f.keys():
                return f.get_tensor(name)
    raise KeyError(f'{name} not found under {ckpt_dir}')


def test_full_param_freeze_holds_frozen_weights(tmp_path, text_model_path, assert_trained, write_jsonl):
    """freeze_parameters really freezes a full-param run: the frozen weights are bit-identical to the
    original checkpoint after training, while an unfrozen layer's weights moved.

    Compares weights (a loss-only assertion would pass whether or not the knob does anything);
    layer 0 frozen by name prefix, layer 1 trainable. lr raised so the movement is unambiguous in bf16.
    """
    if not torch.cuda.is_available():
        pytest.skip('CUDA not available')
    import os

    from swift.dev.config import TrainConfig

    data = write_jsonl(tmp_path / 'freeze_sft.jsonl', _tiny_sft_rows())
    out_dir = str(tmp_path / 'out_freeze')
    history = _run_causal_lm(
        text_model_path, data, out_dir,
        TrainConfig(
            learning_rate=1e-3,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=1,
            max_steps=3,
            freeze_parameters=['model.layers.0.']))
    assert_trained(history, out_dir, 'causal_lm', max_loss=_CAUSAL_LM_MAX_LOSS)

    ckpt = os.path.join(out_dir, 'checkpoint-final')
    frozen_name = 'model.layers.0.mlp.gate_proj.weight'
    trained_name = 'model.layers.1.mlp.gate_proj.weight'
    assert torch.equal(_read_safetensor(ckpt, frozen_name), _read_safetensor(
        text_model_path,
        frozen_name)), 'frozen layer 0 weight changed during training -- freeze_parameters had no effect'
    assert not torch.equal(
        _read_safetensor(ckpt, trained_name), _read_safetensor(text_model_path, trained_name)
    ), 'unfrozen layer 1 weight did not move -- the run trained nothing, so the freeze assertion is vacuous'


def test_qgalore_missing_package_fails_loudly(tmp_path, text_model_path, write_jsonl):
    """galore_quantization without q_galore_torch raises an actionable ImportError, not a silent fallback.

    validate only resolves the NAME, so the failure surfaces at optimizer construction (after
    build_model). Skipped, not stubbed, if the package is ever installed.
    """
    if not torch.cuda.is_available():
        pytest.skip('CUDA not available')
    if _qgalore_available():
        pytest.skip('q_galore_torch is installed; the missing-package fail-loudly path does not apply '
                    '(a real quantized GaLore step would be the honest test here).')
    from swift.dev.config import TrainConfig

    data = write_jsonl(tmp_path / 'qgalore_sft.jsonl', _tiny_sft_rows())
    out_dir = str(tmp_path / 'out_qgalore')
    with pytest.raises(ImportError, match='q_galore_torch'):
        _run_causal_lm(
            text_model_path, data, out_dir,
            TrainConfig(
                optim='adamw_torch',
                use_galore=True,
                galore_quantization=True,
                galore_rank=8,
                learning_rate=1e-4,
                per_device_train_batch_size=2,
                gradient_accumulation_steps=1,
                max_steps=3))
