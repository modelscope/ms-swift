# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import importlib.util
import pytest
import sys
from pathlib import Path
from unittest.mock import patch

from swift.dev.model.loader import (MODEL_MAPPING, family_task_type, family_task_types, get_model_loader,
                                    resolve_family_task_types)
from swift.dev.model.loader.base import _check_requires, _iter_ids

HEADS = {'causal_lm', 'seq_cls', 'embedding', 'reranker', 'generative_reranker', 'decision'}


def _ids(loader_cls) -> list:
    return [model_id for pair in _iter_ids(loader_cls.models) for model_id in pair]


class TestFamilyTaskTypes:

    @pytest.mark.parametrize('model_type, expected', [
        ('qwen3_emb', ('embedding', )),
        ('qwen3_reranker', ('reranker', )),
        ('qwen3_vl_emb', ('embedding', )),
        ('qwen3_vl_reranker', ('reranker', )),
        ('qwen2_gme', ('embedding', )),
        ('qwen2_gte', ('embedding', )),
        ('modern_bert', ('seq_cls', 'embedding')),
        ('bert', ('seq_cls', 'embedding')),
        ('qwen3', ('causal_lm', )),
        ('qwen2_5_prm', ('seq_cls', )),
        ('kev', ('decision', )),
    ])
    def test_pinned_families(self, model_type, expected):
        loader_cls = get_model_loader(model_type)
        assert family_task_types(loader_cls) == expected
        # A single-head pin is also the config-time default head (resolve_model_info reads it).
        pinned = expected[0] if len(expected) == 1 and expected[0] != 'causal_lm' else None
        assert family_task_type(loader_cls) == pinned

    @pytest.mark.parametrize('model_type', ['qwen3_vl_emb', 'qwen3_vl_reranker', 'qwen2_gme'])
    def test_multimodal_embedding_families_keep_their_media_tags(self, model_type):
        """Pinning the task must not drop the family's vision tag (docs table + tag filtering only)."""
        loader_cls = get_model_loader(model_type)
        assert loader_cls.is_multimodal
        assert 'vision' in loader_cls.tags

    def test_every_family_answers_with_known_heads(self):
        unknown = {
            model_type: family_task_types(cls)
            for model_type, cls in MODEL_MAPPING.items()
            if not family_task_types(cls) or not set(family_task_types(cls)) <= HEADS
        }
        assert not unknown, unknown

    def test_task_dedicated_checkpoints_never_report_causal_lm(self):
        """Reverse check over the whole registry: a checkpoint named as an embedding / reranker /
        reward / PRM model must resolve to that task alone (and never offer generation)."""
        wrong = {}
        for model_type, cls in MODEL_MAPPING.items():
            heads = family_task_types(cls)
            lowered = ' '.join([model_type] + _ids(cls)).lower()
            if 'reranker' in lowered:
                if heads != ('reranker', ):
                    wrong[model_type] = heads
            elif any(token in lowered for token in ('embedding', '-gte', '_gte', '/gte', 'gme')):
                if heads != ('embedding', ):
                    wrong[model_type] = heads
            if cls.is_reward and heads != ('seq_cls', ):
                wrong[model_type] = heads
        assert not wrong, wrong

    def test_an_encoder_backbone_is_never_a_generation_family(self):
        for model_type in ('bert', 'modern_bert'):
            heads = family_task_types(get_model_loader(model_type))
            assert 'causal_lm' not in heads and {'seq_cls', 'embedding'} <= set(heads)


class TestCatalogEntry:

    def test_unknown_id_is_none_not_a_guess(self):
        assert resolve_family_task_types('some-unknown-org/unknown-model-xyz') is None

    @pytest.mark.parametrize('model_id, expected', [
        ('Qwen/Qwen3-Embedding-0.6B', ('embedding', )),
        ('Qwen/Qwen3-Reranker-8B', ('reranker', )),
        ('Qwen/Qwen3-VL-Embedding-2B', ('embedding', )),
        ('iic/gme-Qwen2-VL-7B-Instruct', ('embedding', )),
        ('answerdotai/ModernBERT-base', ('seq_cls', 'embedding')),
        ('Qwen/Qwen2.5-Math-RM-72B', ('seq_cls', )),
        ('Qwen/Qwen2.5-0.5B-Instruct', ('causal_lm', )),
    ])
    def test_ids_resolve_from_the_registry_alone(self, model_id, expected):
        assert resolve_family_task_types(model_id) == expected

    def test_explicit_model_type_wins_over_the_id(self):
        assert resolve_family_task_types('Qwen/Qwen3-Embedding-0.6B', 'qwen3') == ('causal_lm', )

    def test_docs_table_cell_lists_every_head(self):
        """The docs Task Type cell is the registry's answer verbatim -- one head, or `a / b` for a backbone."""
        scripts = Path(__file__).resolve().parents[4] / 'scripts' / 'utils'
        sys.path.insert(0, str(scripts))
        try:
            spec = importlib.util.spec_from_file_location('run_model_info', scripts / 'run_model_info.py')
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            assert module._task_type(MODEL_MAPPING['qwen3_emb']) == 'embedding'
            assert module._task_type(MODEL_MAPPING['modern_bert']) == 'seq_cls / embedding'
            assert module._task_type(MODEL_MAPPING['qwen3']) == 'causal_lm'
        finally:
            sys.path.remove(str(scripts))


# The oldest transformers twinkle / swift v5 supports, and a current 5.x release the tree is tested on.
FLOOR = '4.50.0'
REFERENCE = '5.16.1'
# Remote-code families transformers 5.x cannot import.
FOUR_ONLY = {'internlm3', 'minicpmo4_5', 'minicpmv4_5', 'minimax_vl', 'qwen3_tts', 'unlimited-ocr'}
# Families whose declared floor is newer than the reference.
ABOVE_REFERENCE = {'flint', 'inkling2_loop', 'minicpm_ocr', 'minicpmv4_7', 'nemo_speechlm', 'qwen4_moe'}
# Refused at the floor as well: remote code pinned to a 4.x release above the floor, or a range that
# admits no supported version at all.
REFUSED_AT_FLOOR = {
    'deepseek_ocr2',
    'longchat',
    'minicpmv',
    'molmo2',
    'moss_vl',
    'ovis2_5',
    'qwen2_audio',
    'qwen3_asr',
    'spark2_5',
    'step3_vl',
    'unlimited_ocr',
} | ABOVE_REFERENCE
REFUSED_ON_REFERENCE = FOUR_ONLY | ABOVE_REFERENCE | REFUSED_AT_FLOOR


def _refused(loader_cls, version: str) -> bool:
    """The loader's own gate, evaluated as if ``version`` were the installed transformers."""
    with patch('importlib.metadata.version', return_value=version):
        try:
            _check_requires(loader_cls.requires, None)
        except ValueError:
            return True
    return False


class TestDeclaredTransformersRange:

    def test_refused_families_match_the_declared_lists(self):
        """A change to any family's transformers range must land it in (or out of) a list here."""
        refused_on_reference = {mt for mt, cls in MODEL_MAPPING.items() if _refused(cls, REFERENCE)}
        assert refused_on_reference == REFUSED_ON_REFERENCE
        refused_on_floor = {mt for mt, cls in MODEL_MAPPING.items() if _refused(cls, FLOOR)}
        assert refused_on_floor & refused_on_reference == REFUSED_AT_FLOOR
