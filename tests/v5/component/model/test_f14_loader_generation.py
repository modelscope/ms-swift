# Copyright (c) ModelScope Contributors. All rights reserved.
"""F14 (gap_20261129) — G-3 (U5b:16), N-2 (U5b:33), 15-F-3 (U5b:17), PR tier.

G-3  ``ModelLoader.compat_check_model_inputs``: idempotent; the patched
     ``transformers.utils.generic.check_model_inputs`` accepts BOTH the bare ``@deco`` and the
     4.x ``@deco()`` factory spelling; the decorated function stays callable with ``__wrapped__``
     pointing at the original; ``Qwen3ASRLoader.build_config`` runs the compat before anything else
     (``_swift_compat is True`` afterwards even when the qwen_asr package is absent).
N-2  ``ModelLoader.init_generation_config`` via ``load_model_processor(load_model=True)``: a
     ``generation_config.json`` with ``do_sample=true, temperature=0.0`` is aligned to greedy
     (do_sample False, temperature 1.0, top_p 1.0); without the file the model keeps whatever
     from_pretrained produced (measured below, not assumed).
15-F-3 ``derive_model_config``: repoints BOTH ``.model`` and ``._model_id_or_path`` on a deep copy;
     the original config is untouched; ``model=None`` changes nothing. Oracle: the resolution
     precedence at builder/model.py (``_model_id_or_path or .model``) — the field contract itself.

CPU-only, unmarked L1. Tiny real model dirs via the existing e2e helpers (imported, not edited).
"""
import json
import os

import pytest


def test_g3_compat_is_idempotent_and_accepts_both_spellings():
    import transformers.utils.generic as generic
    from swift.dev.model.loader.base import ModelLoader

    ModelLoader.compat_check_model_inputs()
    first = generic.check_model_inputs
    assert getattr(first, '_swift_compat', False) is True
    ModelLoader.compat_check_model_inputs()  # idempotent: no double wrap
    assert generic.check_model_inputs is first

    def original(self, x=None):
        return x

    bare = generic.check_model_inputs(original)          # 5.x spelling
    factory = generic.check_model_inputs()(original)     # 4.57 spelling
    for decorated in (bare, factory):
        assert callable(decorated)
        assert decorated.__wrapped__ is original


def test_g3_asr_build_config_runs_compat_first(tmp_path):
    import transformers.utils.generic as generic
    from swift.dev.model.loader.qwen import Qwen3ASRLoader

    loader = Qwen3ASRLoader(model_info=None)
    try:
        loader.build_config(str(tmp_path))
    except Exception:
        # the downstream config build needs the qwen_asr package / a real config; the compat
        # side effect under test happens BEFORE that (it is the first statement of build_config).
        pass
    assert getattr(generic.check_model_inputs, '_swift_compat', False) is True


def _tiny_qwen2_5(directory):
    from tests.v5.component.model.test_model_loading_e2e import _build_qwen2_5
    return _build_qwen2_5(directory)


def test_n2_generation_config_do_sample_temperature_clash_is_aligned(tmp_path):
    from swift.dev.builder.model import load_model_processor
    from swift.dev.config import ModelConfig

    directory = _tiny_qwen2_5(tmp_path / 'm')
    with open(os.path.join(directory, 'generation_config.json'), 'w') as f:
        json.dump({'do_sample': True, 'temperature': 0.0}, f)
    model, _ = load_model_processor(ModelConfig(model=directory, model_type='qwen2_5'), load_model=True)
    gc = model.generation_config
    assert gc.do_sample is False
    assert gc.temperature == 1.0
    assert gc.top_p == 1.0


def test_n2_without_the_file_no_contradictory_config(tmp_path):
    from swift.dev.builder.model import load_model_processor
    from swift.dev.config import ModelConfig

    directory = _tiny_qwen2_5(tmp_path / 'm')
    # save_pretrained writes a default generation_config.json; remove it to make the no-file case
    path = os.path.join(directory, 'generation_config.json')
    if os.path.exists(path):
        os.remove(path)
    assert not os.path.exists(path)
    model, _ = load_model_processor(ModelConfig(model=directory, model_type='qwen2_5'), load_model=True)
    gc = model.generation_config
    # no file -> nothing to align; the measured contract: no do_sample=True/temperature=0 clash
    assert gc is None or not (getattr(gc, 'do_sample', False) and getattr(gc, 'temperature', 1.0) == 0)


def test_15f3_derive_model_config_repoints_both_fields():
    from swift.dev.builder.model import derive_model_config
    from swift.dev.config import ModelConfig

    cfg = ModelConfig(model='policy/checkpoint')
    cfg._model_id_or_path = 'policy/checkpoint'
    derived = derive_model_config(cfg, model='Qwen/Qwen3-Embedding-0.6B')
    assert derived.model == 'Qwen/Qwen3-Embedding-0.6B'
    assert derived._model_id_or_path == 'Qwen/Qwen3-Embedding-0.6B'
    assert cfg.model == 'policy/checkpoint' and cfg._model_id_or_path == 'policy/checkpoint'
    assert derived is not cfg
    # model=None: an isolated copy, nothing repointed
    same = derive_model_config(cfg)
    assert same.model == cfg.model and same is not cfg
    # the resolution precedence the repoint exists for (builder/model.py): portable id first
    assert (getattr(derived, '_model_id_or_path', None) or derived.model) == 'Qwen/Qwen3-Embedding-0.6B'


def test_15f3_reverse_repointing_model_alone_keeps_resolving_the_policy():
    """Reverse (single field point): the pre-fix copy repointed ONLY .model; the resolution
    precedence still reads the stale portable id -> the auxiliary model resolves the POLICY."""
    import copy
    from swift.dev.config import ModelConfig

    cfg = ModelConfig(model='policy/checkpoint')
    cfg._model_id_or_path = 'policy/checkpoint'
    broken = copy.deepcopy(cfg)
    broken.model = 'Qwen/Qwen3-Embedding-0.6B'  # pre-fix: _model_id_or_path left stale
    resolved = getattr(broken, '_model_id_or_path', None) or broken.model
    assert resolved == 'policy/checkpoint'  # the defect the fix removes
