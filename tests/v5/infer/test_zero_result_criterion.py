# Copyright (c) ModelScope Contributors. All rights reserved.
"""CPU regression for the zero-result criterion at the tail of ``Inferencer.__call__`` (H02 M35,
reverse-control fix #4 -- the audit's F1: this guard had NO covering case at all).

A run that answered nothing is a failure, not an empty success: the rollout tolerates a failed
episode, so a dead sampler used to end as zero prompts with EXIT 0 and no result file. HEAD raises
``RuntimeError`` when ``num_prompts == 0`` AND ``owed = len(rows) - max(0, writer._resume_from) > 0``;
prompts a prior run already wrote (a resume) are not owed an answer.

Everything here is the REAL code: the whole ``run_infer`` pipeline runs with ``sampler='no'`` (no
engine, no weights, no network -- the ``test_pipeline_fast`` convention). The zero-result input is
produced at the sampling boundary WITHOUT a mock: ``cache_files`` entries whose assistant turn is the
empty string, which ``_drive.emit_group``'s real ``_decoded`` filter drops, so every group comes back
empty exactly like a failed episode. The resume bookkeeping is real too: the crashed-run residue
(``tmp``/``resume``/``sampling_state.json``) is produced by the real ``StoreWriter.checkpoint`` and
read back by the real ``_CheckpointPaths.prepare`` through ``resume=True``.

Reverse control: excise the ``num_prompts == 0 and owed > 0`` raise from ``__call__`` -> the two
owed>0 cases go red (silent empty success, DID NOT RAISE); the complete-resume case stays green.
"""

import json
import pytest

from swift.dev.config import DatasetConfig, DistributedConfig, GenerationConfig, InferConfig, ModelConfig, TemplateConfig
from swift.dev.dataset.storage import open_store_writer
from swift.dev.recipe.infer.run_infer import run_infer
from tests.v5.infer.conftest import write_cache_file

PROMPTS = [[{"role": "user", "content": f"question {i}"}] for i in range(3)]


def _rows():
    return [{"messages": list(messages)} for messages in PROMPTS]


def _cache(tmp_path, answers):
    """One cached candidate per prompt; '' answers are dropped by the real _decoded filter."""
    return write_cache_file(str(tmp_path / "cache.jsonl"), list(zip(PROMPTS, [[a] for a in answers])))


def _run(tmp_path, cache, **infer_kwargs):
    return run_infer(
        ModelConfig(task_type="causal_lm"),
        TemplateConfig(),
        DatasetConfig(),
        InferConfig(cache_files=[cache], num_return_sequences=1, batch_size=3, output_format="all", **infer_kwargs),
        GenerationConfig(),
        backend="no",
        distributed_config=DistributedConfig(mode="local"),
        output_path=str(tmp_path / "out.jsonl"),
    )


def _crashed_run_residue(tmp_path, n_done):
    """Leave the checkpoint files a crashed run leaves: n_done rows written + checkpointed, NO final.

    Built through the REAL StoreWriter (write + checkpoint), then the file is closed without
    ``finish`` -- exactly the on-disk state a crash between checkpoint and finalize produces.
    """
    prior = [
        {"messages": PROMPTS[i] + [{"role": "assistant", "content": f"prior {i}"}], "response": f"prior {i}"}
        for i in range(n_done)
    ]
    writer = open_store_writer(str(tmp_path / "out.jsonl"), "jsonl", checkpoint=True, resume=False)
    writer.write(prior)
    writer.checkpoint(n_done)
    writer._f.close()  # crash: no finalize, so no final output file exists
    return prior


def test_zero_results_with_owed_prompts_raises_naming_the_count(tmp_path, patch_prompt_rows):
    """Kills the silent empty SUCCESS: 3 prompts owed, every group empty -> RuntimeError naming 3.
    Reverse control: excising the raise makes this DID NOT RAISE (the pre-fix EXIT-0 behaviour)."""
    patch_prompt_rows(_rows())
    cache = _cache(tmp_path, ["", "", ""])
    with pytest.raises(RuntimeError, match=r"run_infer produced no result: none of the 3 prompt\(s\)"):
        _run(tmp_path, cache)


def test_partial_resume_still_owed_raises_naming_the_remaining(tmp_path, patch_prompt_rows):
    """Kills a wrong owed arithmetic: 1 of 3 prompts already checkpointed, the other 2 come back
    empty -> RuntimeError naming 2 (not 3, not 0). Reverse control: same excision -> DID NOT RAISE."""
    patch_prompt_rows(_rows())
    _crashed_run_residue(tmp_path, n_done=1)
    cache = _cache(tmp_path, ["", "", ""])
    with pytest.raises(RuntimeError, match=r"none of the 2 prompt\(s\)"):
        _run(tmp_path, cache, resume=True)


def test_complete_resume_owed_zero_does_not_raise(tmp_path, patch_prompt_rows):
    """Kills the over-broad guard: a resume whose checkpoint already covers ALL 3 prompts owes
    nothing, so zero new results must NOT raise -- and the prior rows are published exactly once.
    Reverse control: the excision leaves this green (it only removes a raise)."""
    patch_prompt_rows(_rows())
    prior = _crashed_run_residue(tmp_path, n_done=3)
    cache = _cache(tmp_path, ["a", "b", "c"])
    results = _run(tmp_path, cache, resume=True)
    assert results == []
    with open(str(tmp_path / "out.jsonl"), encoding="utf-8") as f:
        published = [json.loads(line) for line in f if line.strip()]
    assert published == prior  # the snapshot is published verbatim, no re-emission, no duplication


def test_partial_shortfall_warns_naming_the_missing_count(tmp_path, patch_prompt_rows, caplog):
    """Kills the SILENT PARTIAL drop (Z07): 3 prompts owed, 1 group arrives with an empty answer.

    The zero-result guard above only fires at num_prompts == 0, so a run that answered 2 of 3 used
    to write fewer rows than it owed, exit 0, and say nothing -- the same silent degradation one
    prompt at a time. Measured on LFM3-VL (3/4) and Nemotron (2/4): every dropped candidate had
    n_response_tokens == max_new_tokens and non-empty reasoning_content, i.e. the whole budget went
    to an open think block. A partial result is still a legitimate result, so this WARNS and does
    not raise; the budget is never raised and no answer is fabricated.
    Reverse control: excise the partial branch -> no warning is emitted (the pre-fix silence).
    """
    import logging

    patch_prompt_rows(_rows())
    cache = _cache(tmp_path, ["a", "", "c"])
    with caplog.at_level(logging.WARNING, logger="swift.dev"):
        results = _run(tmp_path, cache)
    assert len(results) == 2  # the empty group is still dropped, not fabricated
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "answered 2 of the 3 prompt(s) it owed; 1 were dropped" in text, text


def test_partial_shortfall_warning_stays_silent_on_a_sharded_rank(tmp_path, patch_prompt_rows, caplog, monkeypatch):
    """Kills the multi-rank false alarm: under torchrun every rank writes only ITS shard of the rows, so
    ``owed - num_prompts`` counted the other ranks' rows as dropped and each rank warned "N were
    dropped ... decoded empty" on a healthy run. A healthy 3-prompt run seen from one rank of a
    2-rank launch -> nothing dropped, nothing said.
    Reverse control: remove the ``Platform.get_world_size() == 1`` gate -> the warning is back.
    """
    import logging

    from twinkle.utils import Platform

    monkeypatch.setattr(Platform, "get_world_size", staticmethod(lambda: 2))
    patch_prompt_rows(_rows())
    cache = _cache(tmp_path, ["a", "b", "c"])
    with caplog.at_level(logging.WARNING, logger="swift.dev"):
        results = _run(tmp_path, cache)
    assert len(results) == 3
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "were dropped" not in text, text
