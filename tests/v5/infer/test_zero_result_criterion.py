# Copyright (c) ModelScope Contributors. All rights reserved.
"""A run that answered nothing raises when prompts are still owed; prompts a prior run already
wrote (a resume) are not owed. Empty cached answers are dropped by the real ``_decoded`` filter,
producing the zero-result input without a mock."""

import json
import pytest

from swift.dev.config import (DatasetConfig, DistributedConfig, GenerationConfig, InferConfig, ModelConfig,
                              TemplateConfig)
from swift.dev.dataset.storage import open_store_writer
from swift.dev.recipe.infer.run_infer import run_infer
from tests.v5.infer.conftest import write_cache_file

PROMPTS = [[{'role': 'user', 'content': f'question {i}'}] for i in range(3)]


def _rows():
    return [{'messages': list(messages)} for messages in PROMPTS]


def _cache(tmp_path, answers):
    """One cached candidate per prompt; '' answers are dropped by the real _decoded filter."""
    return write_cache_file(str(tmp_path / 'cache.jsonl'), list(zip(PROMPTS, [[a] for a in answers])))


def _run(tmp_path, cache, **infer_kwargs):
    return run_infer(
        ModelConfig(task_type='causal_lm'),
        TemplateConfig(),
        DatasetConfig(),
        InferConfig(cache_files=[cache], num_return_sequences=1, batch_size=3, output_format='all', **infer_kwargs),
        GenerationConfig(),
        backend='no',
        distributed_config=DistributedConfig(mode='local'),
        output_path=str(tmp_path / 'out.jsonl'),
    )


def _crashed_run_residue(tmp_path, n_done):
    """Checkpoint files a crashed run leaves: n_done rows written + checkpointed through the real
    StoreWriter, then closed without ``finish`` (no final output file)."""
    prior = [{
        'messages': PROMPTS[i] + [{
            'role': 'assistant',
            'content': f'prior {i}'
        }],
        'response': f'prior {i}'
    } for i in range(n_done)]
    writer = open_store_writer(str(tmp_path / 'out.jsonl'), 'jsonl', checkpoint=True, resume=False)
    writer.write(prior)
    writer.checkpoint(n_done)
    writer._f.close()  # crash: no finalize, so no final output file exists
    return prior


def test_zero_results_with_owed_prompts_raises_naming_the_count(tmp_path, patch_prompt_rows):
    """3 prompts owed, every group empty -> RuntimeError naming 3, not a silent empty success."""
    patch_prompt_rows(_rows())
    cache = _cache(tmp_path, ['', '', ''])
    with pytest.raises(RuntimeError, match=r'run_infer produced no result: none of the 3 prompt\(s\)'):
        _run(tmp_path, cache)


def test_partial_resume_still_owed_raises_naming_the_remaining(tmp_path, patch_prompt_rows):
    """1 of 3 prompts already checkpointed, the other 2 come back empty -> RuntimeError naming 2
    (not 3, not 0)."""
    patch_prompt_rows(_rows())
    _crashed_run_residue(tmp_path, n_done=1)
    cache = _cache(tmp_path, ['', '', ''])
    with pytest.raises(RuntimeError, match=r'none of the 2 prompt\(s\)'):
        _run(tmp_path, cache, resume=True)


def test_complete_resume_owed_zero_does_not_raise(tmp_path, patch_prompt_rows):
    """A resume whose checkpoint covers ALL prompts owes nothing: zero new results must NOT raise,
    and the prior rows are published exactly once."""
    patch_prompt_rows(_rows())
    prior = _crashed_run_residue(tmp_path, n_done=3)
    cache = _cache(tmp_path, ['a', 'b', 'c'])
    results = _run(tmp_path, cache, resume=True)
    assert results == []
    with open(str(tmp_path / 'out.jsonl'), encoding='utf-8') as f:
        published = [json.loads(line) for line in f if line.strip()]
    assert published == prior  # the snapshot is published verbatim, no re-emission, no duplication


def test_partial_shortfall_warns_naming_the_missing_count(tmp_path, patch_prompt_rows, caplog):
    """3 prompts owed, 1 group empty: a partial result is legitimate, so the run WARNS naming the
    missing count and does not raise; no answer is fabricated."""
    import logging

    patch_prompt_rows(_rows())
    cache = _cache(tmp_path, ['a', '', 'c'])
    with caplog.at_level(logging.WARNING, logger='swift.dev'):
        results = _run(tmp_path, cache)
    assert len(results) == 2  # the empty group is still dropped, not fabricated
    text = '\n'.join(r.getMessage() for r in caplog.records)
    assert 'answered 2 of the 3 prompt(s) it owed; 1 were dropped' in text, text


def test_partial_shortfall_warning_stays_silent_on_a_sharded_rank(tmp_path, patch_prompt_rows, caplog, monkeypatch):
    """Under torchrun each rank writes only its shard, so the shortfall warning is gated on
    ``world_size == 1``: a healthy sharded run says nothing."""
    import logging

    from twinkle.utils import Platform

    monkeypatch.setattr(Platform, 'get_world_size', staticmethod(lambda: 2))
    patch_prompt_rows(_rows())
    cache = _cache(tmp_path, ['a', 'b', 'c'])
    with caplog.at_level(logging.WARNING, logger='swift.dev'):
        results = _run(tmp_path, cache)
    assert len(results) == 3
    text = '\n'.join(r.getMessage() for r in caplog.records)
    assert 'were dropped' not in text, text
