# Copyright (c) ModelScope Contributors. All rights reserved.
"""seq_cls model-class resolution for remote-code reward checkpoints: ``_apply_seq_cls_head`` must
honor the family loader's declared class when it resolves the config's auto_map and pass
trust_remote_code; native configs keep AutoModelForSequenceClassification.
"""
from transformers import AutoModel, AutoModelForSequenceClassification
from types import SimpleNamespace


class _StubLoader:

    def __init__(self, cls):
        self._cls = cls

    def resolve_model_cls(self, config=None):
        return self._cls


def _cfg(auto_map):
    return SimpleNamespace(
        auto_map=auto_map,
        pad_token_id=0,
        num_labels=None,
        problem_type=None,
        tie_word_embeddings=True,
        text_config=None)


def _mc():
    return SimpleNamespace(num_labels=1, task_type='seq_cls', problem_type=None, model='x', model_revision=None)


def _apply(auto_map, loader):
    from swift.dev.builder.model import _apply_seq_cls_head

    kwargs = {}
    _apply_seq_cls_head(kwargs, _mc(), _cfg(auto_map), loader)
    return kwargs


def test_remote_code_automodel_only_honors_loader():
    kwargs = _apply({'AutoConfig': 'c.C', 'AutoModel': 'm.M'}, _StubLoader(AutoModel))
    assert kwargs['model_cls'] == 'AutoModel'
    assert kwargs['trust_remote_code'] is True


def test_native_config_keeps_seq_cls():
    kwargs = _apply(None, _StubLoader(AutoModel))
    assert kwargs['model_cls'] == 'AutoModelForSequenceClassification'
    assert 'trust_remote_code' not in kwargs


def test_remote_code_maps_seq_cls_keeps_seq_cls():
    kwargs = _apply({'AutoConfig': 'c.C', 'AutoModelForSequenceClassification': 'm.M'}, _StubLoader(AutoModel))
    assert kwargs['model_cls'] == 'AutoModelForSequenceClassification'
    assert 'trust_remote_code' not in kwargs


def test_no_loader_keeps_seq_cls():
    kwargs = _apply({'AutoConfig': 'c.C', 'AutoModel': 'm.M'}, None)
    assert kwargs['model_cls'] == 'AutoModelForSequenceClassification'


def _uncovered_cfg():
    cfg = _cfg(None)
    cfg.model_type = 'qwen3_vl'  # no *ForSequenceClassification mapping; the training build falls back
    return cfg


def test_plain_load_refuses_the_headless_generation_fallback():
    import pytest

    from swift.dev.builder.model import _seq_cls_plain_load_cls

    with pytest.raises(ValueError, match='cannot be loaded as a plain model'):
        _seq_cls_plain_load_cls(_uncovered_cfg(), _StubLoader(AutoModel), 'seq_cls')


def test_plain_load_keeps_in_mapping_and_remote_code_seq_cls():
    from swift.dev.builder.model import _seq_cls_plain_load_cls

    covered = _cfg(None)
    covered.model_type = 'bert'
    assert _seq_cls_plain_load_cls(covered, _StubLoader(AutoModel), 'seq_cls') == 'AutoModelForSequenceClassification'
    remote = _cfg({'AutoConfig': 'c.C', 'AutoModel': 'm.M'})
    remote.model_type = 'qwen3_vl'
    assert _seq_cls_plain_load_cls(remote, _StubLoader(AutoModel), 'seq_cls') == 'AutoModel'


def test_task_head_is_needed_only_for_the_generation_fallback():
    """The twinkle readout head rides only the fallback class; a family with its own head keeps it."""
    from swift.dev.builder.model import _seq_cls_needs_task_head

    covered = _cfg(None)
    covered.model_type = 'bert'
    assert not _seq_cls_needs_task_head(covered, _StubLoader(AutoModel))
    assert _seq_cls_needs_task_head(_uncovered_cfg(), _StubLoader(AutoModel))
    remote = _cfg({'AutoConfig': 'c.C', 'AutoModel': 'm.M'})
    remote.model_type = 'qwen3_vl'
    assert not _seq_cls_needs_task_head(remote, _StubLoader(AutoModel))
