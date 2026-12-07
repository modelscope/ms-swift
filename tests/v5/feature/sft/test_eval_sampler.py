# Copyright (c) ModelScope Contributors. All rights reserved.
"""In-training eval paths: validation-loss (forward_only) and generative (EvalScope through a
transformers-live or co-resident vllm/sglang sampler; the engine branch is Ray-mode only)."""
import json
import os
from contextlib import contextmanager

import pytest
import torch

from tests.v5._runners import Runners

MODEL_TEXT = 'Qwen/Qwen2.5-0.5B-Instruct'

#: Chinese QA rows for the hermetic ``general_qa`` benchmark, doubled as the SFT train set; Chinese
#: keeps EvalScope's Rouge scorer on its jieba path (offline-safe).
_QA_PAIRS = [
    ('二加二等于几？', '四'),
    ('法国的首都是哪里？', '巴黎'),
    ('天空是什么颜色？', '蓝色'),
    ('水的化学式是什么？', '水的化学式是 H2O。'),
    ('一年有多少个月？', '一年有十二个月。'),
    ('太阳从哪个方向升起？', '太阳从东方升起。'),
    ('冰是什么温度融化的？', '冰在零摄氏度融化。'),
    ('猫会飞吗？', '猫不会飞。'),
]


def _write_train_jsonl(path):
    """Write the SFT train set (``{messages: [user, assistant]}`` per row)."""
    with open(path, 'w', encoding='utf-8') as f:
        for question, answer in _QA_PAIRS:
            f.write(
                json.dumps(
                    {
                        'messages': [{
                            'role': 'user',
                            'content': question
                        }, {
                            'role': 'assistant',
                            'content': answer
                        }]
                    },
                    ensure_ascii=False) + '\n')


def _write_qa_jsonl(path):
    """Write the hermetic ``general_qa`` benchmark (``{question, answer}`` per row)."""
    with open(path, 'w', encoding='utf-8') as f:
        for question, answer in _QA_PAIRS:
            f.write(json.dumps({'question': question, 'answer': answer}, ensure_ascii=False) + '\n')


def _ensure_nltk_punkt():
    """Provision NLTK ``punkt_tab`` through EvalScope's mirror-backed downloader (idempotent).

    The BLEU scorer calls ``nltk.word_tokenize`` on any non-Chinese span the model generates and
    raises LookupError without ``punkt_tab``; ``check_nltk_data`` falls back to a ModelScope mirror.
    """
    from evalscope.utils.resource_utils import check_nltk_data
    check_nltk_data('punkt_tab')


@contextmanager
def _captured_evaluator():
    """Capture every eval-pass result row the supervised loop produces; yields the list of dicts.

    Wraps the module-level ``evaluate_loss`` / ``evaluate_generate`` the loop binds by name,
    observing the REAL return values rather than stubbing ``evaluate``.
    """
    import importlib
    # importlib fetches the MODULE (`import ... as` would bind the re-exported function); the
    # supervised loop is the caller, so its module globals are the names to swap.
    supervised_mod = importlib.import_module('swift.dev.recipe.supervised')
    captured = []
    originals = (supervised_mod.evaluate_loss, supervised_mod.evaluate_generate)

    def _wrap(orig):

        def wrapped(*args, **kwargs):
            result = orig(*args, **kwargs)
            if result is not None:
                captured.append(result)
            return result

        return wrapped

    supervised_mod.evaluate_loss, supervised_mod.evaluate_generate = _wrap(originals[0]), _wrap(originals[1])
    try:
        yield captured
    finally:
        supervised_mod.evaluate_loss, supervised_mod.evaluate_generate = originals


def _evalscope_reports(out_dir):
    """Every EvalScope benchmark report json written under ``out_dir/eval`` (one per scored dataset)."""
    eval_root = os.path.join(out_dir, 'eval')
    found = []
    for root, _, files in os.walk(eval_root):
        for name in files:
            if name.endswith('.json') and os.sep + 'reports' + os.sep in os.path.join(root, name) + os.sep:
                found.append(os.path.join(root, name))
    return found


def _assert_trained(history):
    """The task-agnostic training post-condition shared by every eval test here."""
    assert history, 'run_sft produced no optimizer steps'
    losses = [r['loss'] for r in history]
    assert all(loss == loss and abs(loss) != float('inf') for loss in losses), f'non-finite loss: {losses}'
    return losses


# --- dimension 6 = False: the validation-loss path ------------------------------------------------


@pytest.mark.slow
@pytest.mark.accel(1)
def test_val_loss_eval_single_card(tmp_path, text_model_path):
    """``predict_with_generate=False`` scores the split-off validation set and records a finite eval_loss.

    Single card; ``split_dataset_ratio=0.25`` carves a val set, ``eval_steps=1`` runs evaluate()
    every step. The assertion reads a real ``eval_loss`` off the captured evaluator's results.
    """
    if not torch.cuda.is_available():
        pytest.skip('CUDA not available')

    from swift.dev.config import (CheckpointConfig, DatasetConfig, DistributedConfig, ModelConfig, TemplateConfig,
                                  TrainConfig, TunerConfig)
    from swift.dev.recipe.sft.run_sft import run_sft

    data_path = str(tmp_path / 'train.jsonl')
    out_dir = str(tmp_path / 'out')
    _write_train_jsonl(data_path)

    with _captured_evaluator() as captured:
        history = run_sft(
            ModelConfig(model=text_model_path, torch_dtype='bfloat16'),
            TemplateConfig(template='qwen2_5', max_length=256),
            DatasetConfig(dataset=[data_path], dataset_shuffle=False, split_dataset_ratio=0.25),
            TrainConfig(
                learning_rate=1e-4,
                lr_scheduler='constant',
                warmup_ratio=0.0,
                per_device_train_batch_size=1,
                per_device_eval_batch_size=1,
                gradient_accumulation_steps=1,
                eval_strategy='steps',
                eval_steps=1,
                max_steps=2,
                max_grad_norm=1.0),
            DistributedConfig(mode='local'),
            CheckpointConfig(),
            tuner_config=TunerConfig(tuner='lora'),
            output_dir=out_dir)

    losses = _assert_trained(history)
    eval_history = captured
    assert eval_history, 'no eval ran: split_dataset_ratio/eval_steps did not wire the val-loss path'
    eval_losses = [e['eval_loss'] for e in eval_history]
    assert all(v == v and abs(v) != float('inf') for v in eval_losses), f'non-finite eval_loss: {eval_losses}'
    assert os.path.isdir(os.path.join(out_dir, 'checkpoint-final'))
    print(f'\nval-loss single: train={losses} eval={eval_losses}')


@pytest.mark.slow
@pytest.mark.accel(2)
def test_val_loss_eval_under_torchrun(tmp_path):
    """The val-loss path completes ``evaluate()`` on EVERY rank of a real 2-GPU torchrun launch.

    Each rank drives its own loop over its shard of the eval dataloader; both ranks must report a
    finite ``eval_loss``.
    """
    if torch.cuda.device_count() < 2:
        pytest.skip('needs >=2 GPUs')

    import sys

    data_path = str(tmp_path / 'train.jsonl')
    out_dir = str(tmp_path / 'out')
    result_path = str(tmp_path / 'result.json')
    _write_train_jsonl(data_path)

    cmd = [
        sys.executable, '-m', 'torch.distributed.run', '--nproc_per_node=2', *Runners.RENDEZVOUS,
        Runners.path('hf_eval'), '--data', data_path, '--out', result_path, '--out_dir', out_dir
    ]
    proc = Runners.launch(cmd, timeout=1200)
    for rank in (0, 1):
        per_rank = f'{result_path}.rank{rank}.json'
        assert os.path.exists(per_rank), (
            f'rank {rank} produced no result. stdout tail:\n{proc.stdout[-1500:]}\nstderr tail:\n{proc.stderr[-2500:]}')
        with open(per_rank) as f:
            result = json.load(f)
        assert result['train_losses'], f'rank {rank}: no training steps'
        assert result['eval_losses'], f'rank {rank}: evaluate() never ran'
        assert all(v is not None and v == v and abs(v) != float('inf') for v in result['eval_losses']), \
            f'rank {rank}: non-finite eval_loss: {result["eval_losses"]}'
        print(f'\nval-loss torchrun rank{rank}: train={result["train_losses"]} eval={result["eval_losses"]}')


# --- dimension 6 = True: the generative (EvalScope) path ------------------------------------------


def _run_generative(tmp_path, text_model_path, *, backend, distributed_config, per_device_batch):
    """One ``predict_with_generate=True`` run over the hermetic general_qa; returns ``(history, evaluator, out)``."""
    from swift.dev.config import (CheckpointConfig, DatasetConfig, ModelConfig, TemplateConfig, TrainConfig,
                                  TunerConfig)
    from swift.dev.recipe.sft.run_sft import run_sft

    _ensure_nltk_punkt()
    data_path = str(tmp_path / 'train.jsonl')
    qa_path = str(tmp_path / 'qa.jsonl')
    out_dir = str(tmp_path / 'out')
    _write_train_jsonl(data_path)
    _write_qa_jsonl(qa_path)

    with _captured_evaluator() as captured:
        history = run_sft(
            ModelConfig(model=text_model_path, torch_dtype='bfloat16'),
            TemplateConfig(template='qwen2_5', max_length=256),
            DatasetConfig(dataset=[data_path], dataset_shuffle=False),
            TrainConfig(
                learning_rate=1e-4,
                lr_scheduler='constant',
                warmup_ratio=0.0,
                per_device_train_batch_size=per_device_batch,
                gradient_accumulation_steps=1,
                max_steps=1,
                max_grad_norm=1.0,
                predict_with_generate=True,
                eval_strategy='steps',
                eval_steps=1,
                eval_dataset=['general_qa'],
                eval_dataset_args={'general_qa': {
                    'local_path': qa_path
                }},
                eval_limit=3,
                eval_generation_config={'max_tokens': 16,
                                        'temperature': 0.0},
                eval_sampler_backend=backend),
            distributed_config,
            CheckpointConfig(),
            tuner_config=TunerConfig(tuner='lora'),
            output_dir=out_dir)
    return history, captured, out_dir


def _assert_generative_scored(history, eval_rows, out_dir, label):
    """The generative post-condition: EvalScope really ran and wrote a benchmark report."""
    _assert_trained(history)
    eval_history = eval_rows
    assert eval_history, f'{label}: no generative eval ran'
    # evaluate_generate stores the raw EvalScope summary under 'eval_report' on rank 0 / the driver.
    assert any('eval_report' in e for e in eval_history), f'{label}: eval_history carries no EvalScope report'
    reports = _evalscope_reports(out_dir)
    assert reports, f'{label}: EvalScope wrote no benchmark report under {os.path.join(out_dir, "eval")}'
    with open(reports[0]) as f:
        report = json.load(f)
    assert report, f'{label}: empty EvalScope report at {reports[0]}'
    return reports


@pytest.mark.slow
@pytest.mark.accel(1)
def test_generative_eval_transformers_sampler_single_card(tmp_path, text_model_path):
    """``predict_with_generate=True`` with the transformers-live sampler scores a benchmark on one card.

    The sampler is a facade over the live LoRA module: generation runs in-place on the weights
    being trained. A green run with a real EvalScope report on disk means the whole generative
    wiring (_build_eval_sampler -> evaluate_generate -> EvalScope) is intact.
    """
    if not torch.cuda.is_available():
        pytest.skip('CUDA not available')

    from swift.dev.config import DistributedConfig
    history, evaluator, out_dir = _run_generative(
        tmp_path, text_model_path, backend='transformers', distributed_config=DistributedConfig(mode='local'),
        per_device_batch=1)
    reports = _assert_generative_scored(history, evaluator, out_dir, 'generative/transformers/single')
    print(f'\ngenerative transformers single: reports={[os.path.basename(r) for r in reports]}')


@pytest.mark.slow
@pytest.mark.accel(2)
def test_generative_eval_transformers_sampler_ray(tmp_path, text_model_path):
    """The transformers-live generative path under Ray (mode='ray', nproc=2).

    The driver scatters benchmark prompts across the DP workers via ``dispatch='slice_dp'``.
    per_device_train_batch_size must be >= the DP size (2) for the same slice_dp reason as training.
    """
    if torch.cuda.device_count() < 2:
        pytest.skip('needs >=2 GPUs')

    from swift.dev.config import DistributedConfig
    history, evaluator, out_dir = _run_generative(
        tmp_path,
        text_model_path,
        backend='transformers',
        distributed_config=DistributedConfig(mode='ray', nproc_per_node=2),
        per_device_batch=2)
    reports = _assert_generative_scored(history, evaluator, out_dir, 'generative/transformers/ray')
    print(f'\ngenerative transformers ray: reports={[os.path.basename(r) for r in reports]}')


@pytest.mark.slow
@pytest.mark.accel(1)
def test_generative_eval_vllm_sampler_ray(tmp_path, text_model_path):
    """``eval_sampler_backend='vllm'``: a co-resident engine, weight-synced, under Ray colocate.

    A vLLM engine sits in the trainer's 'model' DeviceGroup with ``enable_sleep_mode`` on; a
    CheckpointEngineManager syncs the LoRA-merged weights and ``eval_enter``/``eval_exit`` run the
    colocate sleep/wake hand-over around the eval. Ray-mode only; nproc=1 keeps it on one card.
    """
    if not torch.cuda.is_available():
        pytest.skip('CUDA not available')
    pytest.importorskip('vllm', reason='vllm not installed')

    from swift.dev.config import DistributedConfig
    history, evaluator, out_dir = _run_generative(
        tmp_path,
        text_model_path,
        backend='vllm',
        distributed_config=DistributedConfig(mode='ray', nproc_per_node=1),
        per_device_batch=1)
    reports = _assert_generative_scored(history, evaluator, out_dir, 'generative/vllm/ray')
    print(f'\ngenerative vllm ray: reports={[os.path.basename(r) for r in reports]}')
