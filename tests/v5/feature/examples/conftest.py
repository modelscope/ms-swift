# Copyright (c) ModelScope Contributors. All rights reserved.
"""Shared fixtures for the examples L2 smoke suites (S16).

The smoke contract, stated once for every group file: one test replays one ``examples/**/*.sh``
(or its yaml twin) with the argv taken VERBATIM from the script -- semantic / legality flags must
survive, because the example is the contract under test -- under exactly three smoke
substitutions (model stays the script's hub id and is served from the local cache; the dataset
becomes a tiny local ``.jsonl``; the training volume collapses to ``--max_steps 3`` with
``--report_to none`` and a tmp ``--output_dir``).
"""
import json
import os

import pytest

#: The hub ids the train examples pin, passed through verbatim (id -> family matching in
#: resolve_loader_cls needs the id; a local snapshot path would fall to an architectures
#: ambiguity). Served from the local MODELSCOPE_CACHE.
MODEL_INSTRUCT = 'Qwen/Qwen2.5-0.5B-Instruct'
MODEL_BASE = 'Qwen/Qwen2.5-0.5B'
MODEL_THINK = 'Qwen/Qwen3-0.6B'


def pytest_configure(config):
    config.addinivalue_line(
        'markers',
        'multi_device: the example script pins more than one GPU (multi-gpu/*), so the '
        'single-rank replay fixture must not force its width down to one.')


@pytest.fixture(autouse=True)
def _replay_example_device_width(request, monkeypatch):
    """Replay the example's own launch width instead of the ambient pytest card count.

    Every single-node ``examples/v5/train/*/train.sh`` pins ``CUDA_VISIBLE_DEVICES=0`` -- ONE rank.
    These smokes used to inherit the multi-card environment the tier runs under, so they executed a
    DP1 example at DP2. With the 16-row fixture, the scripts' ``--split_dataset_ratio 0.01`` leaves 15
    train rows, which DP2 splits [8, 7]; the product then correctly refuses unequal micro-batch counts
    across DP ranks (and packing / padding_free instead leave worker 1 with no element at all). The
    guard is right and the examples are right -- the replay was unfaithful.

    Pin ``NPROC_PER_NODE``, NOT ``CUDA_VISIBLE_DEVICES``. These smokes call ``sft_main(argv)``
    IN-PROCESS, so all of them share one interpreter: ``config/process.py`` resolves the ray model
    DeviceGroup width as ``NPROC_PER_NODE or _visible_device_count()``, and the latter is
    ``torch.cuda.device_count()`` -- cached for the whole process once CUDA is up, so rewriting
    ``CUDA_VISIBLE_DEVICES`` per test cannot shrink it. Worse, a per-test rewrite that lands before
    the first CUDA init pins that cache at ONE device for every later test, breaking the genuinely
    two-card ``multi_device`` smokes. ``NPROC_PER_NODE=1`` is read first, gives exactly the width the
    script's ``CUDA_VISIBLE_DEVICES=0`` yields, and leaves torch's device view untouched.
    ``multi_device``-marked tests keep the ambient width because their scripts pin ``0,1``.

    A megatron smoke whose script splits the model (tp / pp / cp > 1) MUST carry ``multi_device``
    too: under this fixture its world would be forced to one rank and the tp * pp * cp validation
    would refuse the launch -- a harness artefact, not a product failure.
    """
    if request.node.get_closest_marker('multi_device'):
        return
    monkeypatch.setenv('NPROC_PER_NODE', '1')


@pytest.fixture
def sft_rows(tmp_path):
    """Sixteen chat rows standing in for the examples' hub datasets -- small enough to keep a
    smoke fast, real enough that the loss is meaningful on the first pass."""
    rows = []
    for i in range(8):
        rows.append({
            'messages': [
                {'role': 'user', 'content': '你是谁？'},
                {'role': 'assistant', 'content': f'我是 Swift 训练的助手 {i} 号。'},
            ]
        })
        rows.append({
            'messages': [
                {'role': 'user', 'content': '你会什么？'},
                {'role': 'assistant', 'content': f'我会微调大模型，编号 {i}。'},
            ]
        })
    path = tmp_path / 'sft_rows.jsonl'
    with open(path, 'w') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    return str(path)


def assert_smoke(history, out_dir, task_type):
    """The example-smoke post-condition: steps ran, losses finite, final checkpoint written.

    The runtime nests a version dir (``v0-<timestamp>``) under ``--output_dir`` (utils
    ``add_version_to_work_dir``), so the final checkpoint is located by glob, not by joining.
    Returns the checkpoint dir for per-example extra assertions.
    """
    assert history, 'recipe produced no optimizer steps'
    losses = [r['loss'] for r in history]
    assert all(loss == loss and abs(loss) != float('inf') for loss in losses), f'non-finite loss: {losses}'
    import glob as _glob
    finals = sorted(_glob.glob(os.path.join(out_dir, 'v*', 'checkpoint-final')))
    assert finals, f'no final checkpoint under {out_dir}: ' \
                   f'{os.listdir(out_dir) if os.path.isdir(out_dir) else "no dir"}'
    ckpt = finals[-1]
    files = set(os.listdir(ckpt))
    assert any(f.endswith('.safetensors') for f in files), f'no weights in {sorted(files)}'
    with open(os.path.join(ckpt, 'args.json')) as f:
        args = json.load(f)
    assert args.get('task_type') == task_type, f'args.json task_type={args.get("task_type")!r}'
    return ckpt
