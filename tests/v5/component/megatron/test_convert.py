# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest

from swift.dev.config import CheckpointConfig, ConvertConfig, ModelConfig
from swift.dev.recipe.export.convert import run_convert


def _model(model='m'):
    return ModelConfig(model=model)


# --- direction guards -----------------------------------------------------------------


def test_both_directions_are_rejected():
    """``to_mcore`` and ``to_hf`` name opposite directions; setting both is a command error, refused
    before any weight work rather than silently picking one."""
    with pytest.raises(ValueError, match='mutually exclusive'):
        run_convert(_model(), ConvertConfig(to_mcore=True, to_hf=True))


def test_neither_direction_is_rejected():
    """With neither flag there is nothing to do -- the recipe says so instead of no-op'ing."""
    with pytest.raises(ValueError, match='Set either'):
        run_convert(_model(), ConvertConfig())


def test_model_is_required():
    """Both directions need the HF model/config to define the target architecture, so a missing
    ``model`` is refused up front with the reason, not discovered deep inside the bridge."""
    with pytest.raises(ValueError, match='model is required'):
        run_convert(ModelConfig(model=None), ConvertConfig(to_mcore=True))


# --- three-way dispatch ---------------------------------------------------------------


@pytest.fixture
def spy_workers(monkeypatch, tmp_path):
    """Stub both conversion workers as bound methods (self, output_dir) to isolate the routing
    branch. chdir into a scratch dir: the skip guard refuses an existing output directory, and
    the repo root carries a legacy output/."""
    monkeypatch.chdir(tmp_path)
    calls = {}

    def _mcore(self, output_dir):
        calls['which'] = 'mcore'
        calls['output_dir'] = output_dir
        return 'MCORE'

    def _hf2mcore(self, output_dir):
        calls['which'] = 'hf2mcore'
        calls['output_dir'] = output_dir
        return 'HF2MCORE'

    monkeypatch.setattr('swift.dev.recipe.export.convert.CheckpointConverter._convert_mcore', _mcore)
    monkeypatch.setattr('swift.dev.recipe.export.convert.CheckpointConverter._convert_hf2mcore', _hf2mcore)
    return calls


def test_to_hf_routes_to_convert_mcore(spy_workers):
    """``to_hf`` reads an mcore checkpoint via ``_convert_mcore``; ``mcore_model`` is mandatory
    for that read."""
    assert run_convert(_model(), ConvertConfig(to_hf=True, mcore_model='/src/mcore')) == 'MCORE'
    assert spy_workers['which'] == 'mcore'


def test_to_mcore_with_mcore_model_routes_to_convert_mcore(spy_workers):
    """``to_mcore`` WITH an ``mcore_model`` source is a reshard (mcore -> mcore), not an HF load, so it
    also goes through ``_convert_mcore`` -- the mcore_model is what flips the direction."""
    assert run_convert(_model(), ConvertConfig(to_mcore=True, mcore_model='/src/mcore')) == 'MCORE'
    assert spy_workers['which'] == 'mcore'


def test_to_mcore_with_mcore_adapter_routes_to_convert_mcore(spy_workers):
    """An ``mcore_adapter`` is merged into the base via ``_convert_mcore`` even under ``to_mcore``;
    the base ``mcore_model`` is required for the merge."""
    assert run_convert(_model(), ConvertConfig(to_mcore=True, mcore_model='/src/mcore',
                                               mcore_adapter='/src/adapter')) == 'MCORE'
    assert spy_workers['which'] == 'mcore'


def test_to_mcore_without_source_routes_to_hf2mcore(spy_workers):
    """The plain HF -> mcore case: ``to_mcore`` with no mcore source loads the HF weights."""
    assert run_convert(_model(), ConvertConfig(to_mcore=True)) == 'HF2MCORE'
    assert spy_workers['which'] == 'hf2mcore'


# --- output_dir resolution ------------------------------------------------------------


def test_explicit_output_dir_wins(spy_workers):
    """An explicit ``output_dir`` argument overrides the checkpoint config."""
    run_convert(
        _model(),
        ConvertConfig(to_mcore=True),
        checkpoint_config=CheckpointConfig(output_dir='/from/ckpt'),
        output_dir='/explicit')
    assert spy_workers['output_dir'] == '/explicit'


def test_checkpoint_output_dir_is_the_fallback(spy_workers):
    """With no explicit override, ``checkpoint_config.output_dir`` is used."""
    run_convert(_model(), ConvertConfig(to_mcore=True), checkpoint_config=CheckpointConfig(output_dir='/from/ckpt'))
    assert spy_workers['output_dir'] == '/from/ckpt'


def test_output_dir_defaults_to_output(spy_workers):
    """With neither an override nor a checkpoint config, the recipe falls back to ``'output'``."""
    run_convert(_model(), ConvertConfig(to_mcore=True))
    assert spy_workers['output_dir'] == 'output'
