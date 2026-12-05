# Copyright (c) ModelScope Contributors. All rights reserved.
"""S12-1: ``--to_hf`` with neither ``--mcore_model`` nor ``--mcore_adapter`` is refused before any worker work
starts."""
import pytest

from swift.dev.config import ConvertConfig, ModelConfig
from swift.dev.recipe.export import convert
from swift.dev.recipe.export.convert import run_convert


def test_to_hf_without_mcore_model_is_refused_before_any_worker_step(monkeypatch, tmp_path):
    """S12-1: the ``mcore_model`` check sat inside ``_convert_mcore`` AFTER the processor load, the source-args
    read and the MegatronStrategy build, so a missing ``--mcore_model`` surfaced as an unrelated failure (or a
    few minutes of loading) instead of the command error it is.

    Kills: the check moved back below the worker's first steps. Reverse: delete the ``mcore_model is None``
    branch from ``CheckpointConverter.validate`` -> the first assertion fails with ``AssertionError('reached')``.
    """
    monkeypatch.chdir(tmp_path)  # the skip guard refuses an existing output dir; validate must fire before it
    reached = []

    def record(name):
        def stub(*args, **kwargs):
            reached.append(name)
            raise AssertionError('reached')

        return stub

    monkeypatch.setattr(convert.CheckpointConverter, '_load_hf_model_template', record('_load_hf_model_template'))
    monkeypatch.setattr(convert.CheckpointConverter, '_build_strategy', record('_build_strategy'))
    monkeypatch.setattr(convert, 'load_source_args', record('load_source_args'))

    with pytest.raises(ValueError, match='needs a Megatron checkpoint'):
        run_convert(ModelConfig(model='m'), ConvertConfig(to_hf=True))
    assert reached == []

    # an mcore LoRA adapter alone is a valid source: the base is the HF model, so the worker starts
    with pytest.raises(AssertionError, match='reached'):
        run_convert(ModelConfig(model='m'), ConvertConfig(to_hf=True, mcore_adapter='adapter'))
    assert reached == ['_load_hf_model_template']
