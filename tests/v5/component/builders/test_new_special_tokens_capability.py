# Copyright (c) ModelScope Contributors. All rights reserved.
"""``--new_special_tokens`` must refuse a tekken checkpoint with an actionable message.

The tekken backend (``MistralCommonBackend``) raises ``NotImplementedError`` from
``add_special_tokens`` / ``add_tokens`` / ``_add_tokens`` by design. The refusal is judged by that
capability (any tokenizer raising ``NotImplementedError`` is named), not by isinstance.
"""
import pytest


def _tekken_instance():
    """A real MistralCommonBackend, uninitialised: add_special_tokens fails before any state is read."""
    from transformers.tokenization_mistral_common import MistralCommonBackend
    return MistralCommonBackend.__new__(MistralCommonBackend)


def test_tekken_backend_is_refused_with_the_flag_and_the_fix():
    from swift.dev.builder.model import _add_special_tokens_or_refuse
    tok = _tekken_instance()
    with pytest.raises(NotImplementedError):
        tok.add_special_tokens({'additional_special_tokens': ['<Z12NEW>']})
    with pytest.raises(ValueError, match='--new_special_tokens') as excinfo:
        _add_special_tokens_or_refuse(tok, ['<Z12NEW>'])
    assert 'MistralCommonBackend' in str(excinfo.value)
    assert isinstance(excinfo.value.__cause__, NotImplementedError)


def test_any_tokenizer_raising_not_implemented_is_refused():
    from swift.dev.builder.model import _add_special_tokens_or_refuse

    class _Stub:
        def add_special_tokens(self, d):
            raise NotImplementedError('grown vocabularies are not supported')

    with pytest.raises(ValueError, match='_Stub'):
        _add_special_tokens_or_refuse(_Stub(), ['<X>'])


def test_ordinary_tokenizer_grows_and_reports_the_count():
    from swift.dev.builder.model import _add_special_tokens_or_refuse

    class _Ordinary:
        def add_special_tokens(self, d):
            return len(d['additional_special_tokens'])

    assert _add_special_tokens_or_refuse(_Ordinary(), ['<A>', '<B>']) == 2
