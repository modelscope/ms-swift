# Copyright (c) ModelScope Contributors. All rights reserved.

"""freeze_llm / freeze_vit / freeze_aligner survive the full->None fold AND a checkpoint roundtrip.

REVIEW-FIX-1206 U1 (items 8/14 of CODE_REVIEW_FINAL_1206). Two contracts, CPU-only:

  - ``select_tuner`` folds a DEFAULT full TunerConfig to None, keeps one whose freeze knobs differ
    from the class defaults, and keeps one whose knobs were RESTORED from a checkpoint's args.json
    by ``_restore_checkpoint_args`` (a setattr, so the field is NOT in ``_explicit_fields`` -- the
    pre-fix explicit-field check dropped exactly this case).
  - ``write_ckpt_args_json`` persists freeze_llm/freeze_vit/freeze_aligner into args.json, and
    ``_restore_checkpoint_args`` (the --load_args reader) puts all three back onto a fresh config.

No model, no GPU: the writer/reader are pure functions over the atomic Configs.
"""

import json
import os

from swift.dev.cli.parser import _restore_checkpoint_args, select_tuner
from swift.dev.config import CheckpointConfig, ModelConfig, TemplateConfig, TunerConfig
from swift.dev.recipe.utils import write_ckpt_args_json

FREEZE_KEYS = ('freeze_llm', 'freeze_vit', 'freeze_aligner')


def test_default_full_folds_to_none():
    assert select_tuner(TunerConfig(tuner='full')) is None
    assert select_tuner(None) is None


def test_explicit_freeze_llm_true_full_is_kept():
    tuner = TunerConfig(tuner='full', freeze_llm=True)
    assert 'freeze_llm' in tuner._explicit_fields
    assert select_tuner(tuner) is tuner


def test_explicit_knob_equal_to_default_folds_like_the_default():
    # keeps_full_freeze compares VALUES, not the explicit-field set (7a4c6f027): a knob equal to
    # the class default folds to None, which is harmless -- the folded spelling gets the same
    # defaults in apply_full_param_freeze. Only knob-carrying (non-default) configs survive.
    assert select_tuner(TunerConfig(tuner='full', freeze_vit=True)) is None


def test_adapter_config_is_always_kept():
    tuner = TunerConfig(tuner='lora')
    assert select_tuner(tuner) is tuner


def test_restored_freeze_values_survive_without_explicit_fields(tmp_path):
    # The resume path: values land on the config via setattr (NOT named at construction), so they
    # are absent from _explicit_fields; select_tuner must compare VALUES, not the explicit set.
    tuner = TunerConfig(tuner='full')
    tuner.freeze_vit = False  # what _restore_checkpoint_args does, spelled out
    assert 'freeze_vit' not in tuner._explicit_fields
    assert select_tuner(tuner) is tuner


def test_write_ckpt_args_json_persists_freeze_keys(tmp_path):
    ckpt = str(tmp_path)
    tuner = TunerConfig(tuner='full', freeze_llm=True, freeze_vit=False, freeze_aligner=False)
    write_ckpt_args_json(ckpt, None, ModelConfig(model=ckpt), TemplateConfig(), tuner)
    with open(os.path.join(ckpt, 'args.json'), encoding='utf-8') as f:
        args = json.load(f)
    assert args['tuner_type'] == 'full'
    assert args['freeze_llm'] is True
    assert args['freeze_vit'] is False
    assert args['freeze_aligner'] is False


def test_freeze_keys_roundtrip_through_restore(tmp_path):
    # Write side: a full run that froze the LLM and unfroze vit/aligner.
    ckpt = str(tmp_path)
    writer_tuner = TunerConfig(tuner='full', freeze_llm=True, freeze_vit=False, freeze_aligner=False)
    write_ckpt_args_json(ckpt, None, ModelConfig(model=ckpt), TemplateConfig(), writer_tuner)

    # Read side: a fresh default full config resumes with --load_args (default_load_args=True).
    reader_tuner = TunerConfig(tuner='full')
    configs = [ModelConfig(model=ckpt), reader_tuner, CheckpointConfig()]
    _restore_checkpoint_args(configs, default_load_args=True)
    assert reader_tuner.freeze_llm is True
    assert reader_tuner.freeze_vit is False
    assert reader_tuner.freeze_aligner is False
    # Restored by setattr: none of the three was named by the holder.
    assert not set(FREEZE_KEYS) & set(reader_tuner._explicit_fields)
    # ...and the restored config survives the full->None fold (the resume keeps its towers frozen).
    assert select_tuner(reader_tuner) is reader_tuner


def test_default_full_roundtrip_still_folds_to_none(tmp_path):
    # A default full run keeps no TunerConfig (writer gets None); the reader's default full config
    # must still fold to None after restore -- only knob-carrying configs survive.
    ckpt = str(tmp_path)
    write_ckpt_args_json(ckpt, None, ModelConfig(model=ckpt), TemplateConfig(), None)
    with open(os.path.join(ckpt, 'args.json'), encoding='utf-8') as f:
        args = json.load(f)
    assert args['tuner_type'] == 'full'
    reader_tuner = TunerConfig(tuner='full')
    configs = [ModelConfig(model=ckpt), reader_tuner, CheckpointConfig()]
    _restore_checkpoint_args(configs, default_load_args=True)
    assert select_tuner(reader_tuner) is None