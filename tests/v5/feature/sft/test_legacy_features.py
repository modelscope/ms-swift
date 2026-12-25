# Copyright (c) ModelScope Contributors. All rights reserved.
import glob
import os
import pytest
import torch

pytestmark = [pytest.mark.slow, pytest.mark.accel(1)]

#: causal_lm CE over the ~151k Qwen vocab settles near ln(vocab) ~= 11.9; 20.0 sits above a correctly
#: mean-reduced run yet far below a sum-reduced or diverged one (task property, shared across files).
_CAUSAL_LM_MAX_LOSS = 20.0

#: Below the encoded length of ``_long_sft_rows`` so truncation fires, yet a 64-token window still
#: keeps real assistant tokens (labels) under either 'left' or 'right'.
_TRUNC_MAX_LENGTH = 64


def _tiny_sft_rows():
    """Four short plain causal_lm rows -- the legacy knob is the variable under test, not the data."""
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


def _long_sft_rows():
    """Rows whose encoded length (~130 tokens) comfortably exceeds ``_TRUNC_MAX_LENGTH``: the default
    strategy ('delete' -> 'raise') refuses them; 'left'/'right' truncate to the budget."""
    long_answer = ('The capital of France is Paris, which sits on the Seine river in the north of the '
                   'country and has been a major European city since the Middle Ages. Paris is known for '
                   'its museums, its architecture, its cuisine and its role in art, fashion and science. '
                   'The city hosts the Louvre, the Eiffel Tower and Notre-Dame cathedral, and it remains '
                   'one of the most visited destinations in the world by international travellers each year.')
    return [{
        'messages': [{
            'role': 'user',
            'content': 'Tell me about Paris.'
        }, {
            'role': 'assistant',
            'content': long_answer
        }]
    } for _ in range(4)]


def _flash_attn_available():
    """True when a FlashAttention backend is importable (padding_free / packed batches require one:
    SDPA/eager cannot isolate logical sequences concatenated into one physical row)."""
    try:
        from transformers.modeling_flash_attention_utils import is_flash_attn_available
        return is_flash_attn_available()
    except Exception:
        return False


def _run_causal_lm(model_path,
                   out_dir,
                   *,
                   train_config,
                   data_path=None,
                   dataset_config=None,
                   template_config=None,
                   checkpoint_config=None,
                   logging_config=None,
                   attn_impl=None):
    """Drive one real causal_lm run_sft on the shared 0.5B, overriding only the config under test.

    ``data_path`` is shorthand for a single-file dataset; pass ``dataset_config`` when the dataset
    side is the variable. ``attn_impl`` selects the attention backend (padding_free/packing need
    ``'flash_attention_2'``).
    """
    from swift.dev.config import CheckpointConfig, DatasetConfig, DistributedConfig, ModelConfig, TemplateConfig
    from swift.dev.recipe.sft.run_sft import run_sft
    return run_sft(
        ModelConfig(model=model_path, task_type='causal_lm', torch_dtype='bfloat16', attn_impl=attn_impl),
        template_config or TemplateConfig(template='qwen2_5', max_length=256),
        dataset_config or DatasetConfig(dataset=[data_path], dataset_shuffle=False),
        train_config,
        # mode='local' explicit: one in-process run on a single card; the 'ray' default sizes the Ray
        # 'model' DeviceGroup by every visible device.
        DistributedConfig(mode='local'),
        checkpoint_config or CheckpointConfig(),
        None,
        logging_config,
        output_dir=out_dir,
    )


def test_packing_packs_sequences_and_trains(tmp_path, text_model_path, assert_trained, write_jsonl):
    """packing concatenates samples into fewer sequences: the same rows run FEWER steps packed.

    packing auto-enables padding_free and bin-packs rows up to packing_length; four ~25-token rows
    fit one 512-token bin, so a 1-epoch bs=1 run does 1 packed step against 4 unpacked. A finite
    normalized loss means the packed batch trained without cross-contaminating samples.
    """
    if not torch.cuda.is_available():
        pytest.skip('CUDA not available')
    if not _flash_attn_available():
        pytest.skip('packing enables padding_free, which requires a FlashAttention backend (not available)')
    from swift.dev.config import DatasetConfig, TemplateConfig, TrainConfig

    data = write_jsonl(tmp_path / 'pack_sft.jsonl', _tiny_sft_rows())
    train = TrainConfig(per_device_train_batch_size=1, gradient_accumulation_steps=1, num_train_epochs=1)
    template = TemplateConfig(template='qwen2_5', max_length=512)

    base_dir = str(tmp_path / 'out_unpack')
    base = _run_causal_lm(
        text_model_path,
        base_dir,
        train_config=train,
        dataset_config=DatasetConfig(dataset=[data], dataset_shuffle=False, train_dataloader_shuffle=False),
        template_config=template)

    pack_dir = str(tmp_path / 'out_pack')
    packed = _run_causal_lm(
        text_model_path,
        pack_dir,
        train_config=train,
        dataset_config=DatasetConfig(
            dataset=[data], dataset_shuffle=False, train_dataloader_shuffle=False, packing=True),
        template_config=template,
        attn_impl='flash_attention_2')

    assert_trained(packed, pack_dir, 'causal_lm', max_loss=_CAUSAL_LM_MAX_LOSS)
    assert len(base) == 4, f'unpacked baseline should run 4 steps (4 rows, bs=1, 1 epoch), got {len(base)}'
    assert len(packed) < len(base), (f'packing must merge samples into fewer sequences: packed={len(packed)} '
                                     f'steps vs unpacked={len(base)} -- packing did not concatenate')


def test_padding_free_trains(tmp_path, text_model_path, assert_trained, write_jsonl):
    """padding_free standalone: the InputProcessor emits packed batches and the run still trains.

    Switches the collate to the position-id/cu_seqlens representation FlashAttention varlen expects;
    a mismatched mask/position layout would corrupt the loss rather than silently pass.
    """
    if not torch.cuda.is_available():
        pytest.skip('CUDA not available')
    if not _flash_attn_available():
        pytest.skip('padding_free requires a FlashAttention backend (not available)')
    from swift.dev.config import TemplateConfig, TrainConfig

    data = write_jsonl(tmp_path / 'padding_free_sft.jsonl', _tiny_sft_rows())
    out_dir = str(tmp_path / 'out_padding_free')
    history = _run_causal_lm(
        text_model_path,
        out_dir,
        train_config=TrainConfig(
            learning_rate=1e-4, per_device_train_batch_size=2, gradient_accumulation_steps=1, max_steps=3),
        data_path=data,
        template_config=TemplateConfig(template='qwen2_5', max_length=256, padding_free=True),
        attn_impl='flash_attention_2')
    assert_trained(history, out_dir, 'causal_lm', max_loss=_CAUSAL_LM_MAX_LOSS)


@pytest.mark.parametrize('gradient_checkpointing', [True, False])
def test_gradient_checkpointing_on_and_off_both_train(tmp_path, text_model_path, assert_trained, write_jsonl,
                                                      gradient_checkpointing):
    """gradient_checkpointing is honoured on BOTH ends, not silently forced on.

    twinkle enables it unconditionally, so dev undoes it post-construction when the config says
    False; the DDP find_unused_parameters derivation assumes the flag is honoured, so both must agree.
    """
    if not torch.cuda.is_available():
        pytest.skip('CUDA not available')
    from swift.dev.config import TrainConfig

    data = write_jsonl(tmp_path / f'gc_{gradient_checkpointing}_sft.jsonl', _tiny_sft_rows())
    out_dir = str(tmp_path / f'out_gc_{gradient_checkpointing}')
    history = _run_causal_lm(
        text_model_path,
        out_dir,
        train_config=TrainConfig(
            gradient_checkpointing=gradient_checkpointing,
            learning_rate=1e-4,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=1,
            max_steps=3),
        data_path=data)
    assert_trained(history, out_dir, 'causal_lm', max_loss=_CAUSAL_LM_MAX_LOSS)


@pytest.mark.parametrize('strategy', ['left', 'right'])
def test_truncation_strategy_truncates_overlong_rows_and_trains(tmp_path, text_model_path, assert_trained, write_jsonl,
                                                                strategy):
    """'left'/'right' truncate a row that exceeds max_length and keep training.

    The rows encode well over the 64-token budget; the default strategy would refuse them, so a
    finite normalized loss (rather than a MaxLengthError) proves the strategy reached the encode.
    """
    if not torch.cuda.is_available():
        pytest.skip('CUDA not available')
    from swift.dev.config import TemplateConfig, TrainConfig

    data = write_jsonl(tmp_path / f'trunc_{strategy}_sft.jsonl', _long_sft_rows())
    out_dir = str(tmp_path / f'out_trunc_{strategy}')
    history = _run_causal_lm(
        text_model_path,
        out_dir,
        train_config=TrainConfig(
            learning_rate=1e-4, per_device_train_batch_size=2, gradient_accumulation_steps=1, max_steps=3),
        data_path=data,
        template_config=TemplateConfig(template='qwen2_5', max_length=_TRUNC_MAX_LENGTH, truncation_strategy=strategy))
    assert_trained(history, out_dir, 'causal_lm', max_loss=_CAUSAL_LM_MAX_LOSS)


def test_truncation_strategy_delete_refuses_overlong_rows(tmp_path, text_model_path, write_jsonl):
    """'delete' refuses an over-budget row loudly instead of silently dropping or truncating it.

    dev maps 'delete' (and the None default) to the template's 'raise', so an overlong row raises a
    ValueError naming max_length; every row here exceeds the budget.
    """
    if not torch.cuda.is_available():
        pytest.skip('CUDA not available')
    from swift.dev.config import TemplateConfig, TrainConfig

    data = write_jsonl(tmp_path / 'trunc_delete_sft.jsonl', _long_sft_rows())
    out_dir = str(tmp_path / 'out_trunc_delete')
    with pytest.raises(ValueError, match='max_length'):
        _run_causal_lm(
            text_model_path,
            out_dir,
            train_config=TrainConfig(per_device_train_batch_size=2, gradient_accumulation_steps=1, max_steps=3),
            data_path=data,
            template_config=TemplateConfig(
                template='qwen2_5', max_length=_TRUNC_MAX_LENGTH, truncation_strategy='delete'))


def test_save_total_limit_rotates_old_checkpoints(tmp_path, text_model_path, write_jsonl):
    """save_total_limit prunes all but the newest N checkpoints; None keeps every one.

    With save_steps=1 over 3 steps plus the final save, an unlimited run leaves 4 checkpoints while
    limit=1 leaves only checkpoint-final.
    """
    if not torch.cuda.is_available():
        pytest.skip('CUDA not available')
    from swift.dev.config import CheckpointConfig, TrainConfig

    data = write_jsonl(tmp_path / 'rotate_sft.jsonl', _tiny_sft_rows())
    train = TrainConfig(learning_rate=1e-4, per_device_train_batch_size=2, gradient_accumulation_steps=1, max_steps=3)

    def _count_ckpt_dirs(out_dir):
        return len(
            [d for d in os.listdir(out_dir) if os.path.isdir(os.path.join(out_dir, d)) and d.startswith('checkpoint-')])

    unlimited_dir = str(tmp_path / 'out_unlimited')
    _run_causal_lm(
        text_model_path,
        unlimited_dir,
        train_config=train,
        data_path=data,
        checkpoint_config=CheckpointConfig(save_steps=1, save_total_limit=None))
    unlimited = _count_ckpt_dirs(unlimited_dir)

    limited_dir = str(tmp_path / 'out_limited')
    _run_causal_lm(
        text_model_path,
        limited_dir,
        train_config=train,
        data_path=data,
        checkpoint_config=CheckpointConfig(save_steps=1, save_total_limit=1))
    limited = _count_ckpt_dirs(limited_dir)

    assert unlimited >= 4, f'unlimited run should keep checkpoint-1/2/3 + final, found {unlimited}'
    assert limited == 1, f'save_total_limit=1 must retain only the newest checkpoint, found {limited}'
    assert os.path.isdir(os.path.join(limited_dir, 'checkpoint-final')), 'the surviving checkpoint must be final'


def test_save_only_model_omits_optimizer_state(tmp_path, text_model_path, write_jsonl):
    """save_only_model writes weights but no optimizer/scheduler/trainer state; the default writes both.

    The default run is the control: it must contain optimizer.pt, so the absence under
    save_only_model is meaningful rather than the optimizer never having been written.
    """
    if not torch.cuda.is_available():
        pytest.skip('CUDA not available')
    from swift.dev.config import CheckpointConfig, TrainConfig

    data = write_jsonl(tmp_path / 'save_only_sft.jsonl', _tiny_sft_rows())
    train = TrainConfig(learning_rate=1e-4, per_device_train_batch_size=2, gradient_accumulation_steps=1, max_steps=2)

    default_dir = str(tmp_path / 'out_default')
    _run_causal_lm(
        text_model_path,
        default_dir,
        train_config=train,
        data_path=data,
        checkpoint_config=CheckpointConfig(save_only_model=False))
    default_files = set(os.listdir(os.path.join(default_dir, 'checkpoint-final')))

    only_model_dir = str(tmp_path / 'out_only_model')
    _run_causal_lm(
        text_model_path,
        only_model_dir,
        train_config=train,
        data_path=data,
        checkpoint_config=CheckpointConfig(save_only_model=True))
    only_model_files = set(os.listdir(os.path.join(only_model_dir, 'checkpoint-final')))

    assert any(f.endswith('.safetensors') for f in only_model_files), \
        f'save_only_model checkpoint must still carry weights: {sorted(only_model_files)}'
    assert 'optimizer.pt' in default_files, \
        f'control (save_only_model=False) should write optimizer.pt, found {sorted(default_files)}'
    assert 'optimizer.pt' not in only_model_files, \
        f'save_only_model=True must omit optimizer state, found {sorted(only_model_files)}'
    assert 'trainer_state.json' not in only_model_files, \
        f'save_only_model=True must omit trainer_state.json, found {sorted(only_model_files)}'


def test_report_to_tensorboard_writes_event_file(tmp_path, text_model_path, assert_trained, write_jsonl):
    """report_to=['tensorboard'] builds a SummaryWriter under output_dir/runs and writes scalars.

    The event file existing after the run is the observable that the tracker wired and flushed;
    run_sft passes no LoggingConfig by default, so this also pins that an explicit one is honoured.
    """
    if not torch.cuda.is_available():
        pytest.skip('CUDA not available')
    try:
        from torch.utils.tensorboard import SummaryWriter  # noqa: F401
    except ImportError:
        pytest.skip('torch.utils.tensorboard.SummaryWriter unavailable; report_to=tensorboard cannot be exercised.')
    from swift.dev.config import LoggingConfig, TrainConfig

    data = write_jsonl(tmp_path / 'tb_sft.jsonl', _tiny_sft_rows())
    out_dir = str(tmp_path / 'out_tensorboard')
    history = _run_causal_lm(
        text_model_path,
        out_dir,
        train_config=TrainConfig(
            learning_rate=1e-4, per_device_train_batch_size=2, gradient_accumulation_steps=1, max_steps=3),
        data_path=data,
        logging_config=LoggingConfig(report_to=['tensorboard'], logging_steps=1))
    assert_trained(history, out_dir, 'causal_lm', max_loss=_CAUSAL_LM_MAX_LOSS)
    events = glob.glob(os.path.join(out_dir, 'runs', 'events.out.tfevents.*'))
    assert events, f'report_to=tensorboard wrote no event file under {out_dir}/runs: {os.listdir(out_dir)}'


def test_dataset_mixing_and_num_proc_train(tmp_path, text_model_path, assert_trained, write_jsonl):
    """dataset=[a, b] concatenates the two files and dataset_num_proc=2 drives the multiprocessing encode.

    A 1-epoch bs=2 run over 4+4 rows does 4 steps (a single file would do 2) -- which only holds if
    the files really concatenated.
    """
    if not torch.cuda.is_available():
        pytest.skip('CUDA not available')
    from swift.dev.config import DatasetConfig, TrainConfig

    data_a = write_jsonl(tmp_path / 'mix_a.jsonl', _tiny_sft_rows())
    data_b = write_jsonl(tmp_path / 'mix_b.jsonl', _tiny_sft_rows())
    out_dir = str(tmp_path / 'out_mixed')
    history = _run_causal_lm(
        text_model_path,
        out_dir,
        train_config=TrainConfig(
            learning_rate=1e-4, per_device_train_batch_size=2, gradient_accumulation_steps=1, num_train_epochs=1),
        dataset_config=DatasetConfig(
            dataset=[data_a, data_b], dataset_shuffle=False, train_dataloader_shuffle=False, dataset_num_proc=2))
    assert_trained(history, out_dir, 'causal_lm', max_loss=_CAUSAL_LM_MAX_LOSS)
    assert len(history) == 4, (f'mixing two 4-row files at bs=2 over 1 epoch should run 4 steps (a single file '
                               f'would run 2), got {len(history)} -- the files did not concatenate')


def test_resume_from_checkpoint_continues_trajectory(tmp_path, text_model_path, write_jsonl):
    """transformers save + resume: global_step and optimizer momentum restore, so the loss continues.

    Phase A trains 2 steps and saves checkpoint-2; phase B resumes with max_steps=4, so its first
    record is step 3. An uninterrupted 4-step run is the control: overlapping steps must match --
    the only end-to-end signal that momentum round-tripped to its SAVED values. lr=1e-6 keeps the
    trajectory smooth so the diff is attributable.
    """
    if not torch.cuda.is_available():
        pytest.skip('CUDA not available')
    from swift.dev.config import CheckpointConfig, DatasetConfig, TrainConfig

    data = write_jsonl(tmp_path / 'resume_sft.jsonl', _tiny_sft_rows())
    dataset_config = DatasetConfig(dataset=[data], dataset_shuffle=False, train_dataloader_shuffle=False)
    lr = 1e-6

    def _train(out_dir, max_steps, *, save_steps=None, resume_from=None):
        # Keep 'steps' with save_steps far beyond max_steps so no periodic checkpoint is written,
        # only checkpoint-final (save_strategy='no' would also silence eval via the derived eval_strategy).
        far = 10**6
        if resume_from:
            ckpt = CheckpointConfig(resume_from_checkpoint=resume_from, save_steps=far)
        elif save_steps:
            ckpt = CheckpointConfig(save_steps=save_steps)
        else:
            ckpt = CheckpointConfig(save_steps=far)
        return _run_causal_lm(
            text_model_path,
            out_dir,
            train_config=TrainConfig(
                learning_rate=lr, per_device_train_batch_size=2, gradient_accumulation_steps=1, max_steps=max_steps),
            dataset_config=dataset_config,
            checkpoint_config=ckpt)

    # Phase A: 2 steps, saving checkpoint-2 with full optimizer/trainer state.
    a_dir = str(tmp_path / 'out_a')
    _train(a_dir, max_steps=2, save_steps=2)
    ckpt2 = os.path.join(a_dir, 'checkpoint-2')
    assert os.path.isfile(os.path.join(ckpt2, 'trainer_state.json')), 'phase A did not write a resumable checkpoint'
    assert os.path.isfile(os.path.join(ckpt2, 'optimizer.pt')), 'phase A checkpoint lacks optimizer state'

    # Control: 4 uninterrupted steps.
    cont = _train(str(tmp_path / 'out_cont'), max_steps=4)
    # Phase B: resume checkpoint-2, train to step 4 (2 more steps).
    resumed = _train(str(tmp_path / 'out_b'), max_steps=4, resume_from=ckpt2)

    assert resumed, 'resumed run produced no steps'
    assert resumed[0]['step'] == 3, (f'resume must continue at global_step 3 (loop.resume seeds it from '
                                     f'cur_step), got {resumed[0]["step"]} -- progress was not restored')
    overlap = [(cont[2 + i]['loss'], resumed[i]['loss']) for i in range(len(resumed)) if 2 + i < len(cont)]
    assert overlap, f'no overlapping steps to compare: cont={cont} resumed={resumed}'
    # Uniform tolerance: the first overlapping loss only sees bf16 forward noise (~6e-3); the next
    # consumes the restored momentum, where a zero-moment reload diverges by O(0.1) -- 2e-2 sits between.
    limit = 2e-2
    for i, (c, r) in enumerate(overlap):
        diff = abs(c - r)
        assert diff < limit, (f'resumed step {i} loss={r:.6f} diverges from continuous={c:.6f} by {diff:.3e} '
                              f'>= {limit} -- the resumed trajectory left the continuous one (weights or '
                              f'optimizer momentum not restored to their saved values)')
