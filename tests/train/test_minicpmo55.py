# Copyright (c) ModelScope Contributors. All rights reserved.
from swift.model import MODEL_MAPPING, get_matched_model_meta
from swift.template import TEMPLATE_MAPPING


def test_minicpmo55_registration():
    meta = get_matched_model_meta('openbmb/MiniCPM-o-5_5')
    assert meta.model_type == 'minicpmo5_5'
    assert meta.template == 'minicpmo5_5'
    assert meta.loader.__name__ == 'MiniCPMO55Loader'
    template = TEMPLATE_MAPPING[meta.template].template_cls
    assert not template.model_accepts_loss_kwargs
    assert not template.support_padding_free
    assert get_matched_model_meta('openbmb/MiniCPM-o-4_5').model_type == 'minicpmo'
    assert MODEL_MAPPING['minicpmo'].loader is not meta.loader


def test_arrow_writer_without_json(monkeypatch):
    import datasets.features
    from datasets.arrow_writer import ArrowWriter

    from swift.dataset.preprocessor.core import RowPreprocessor

    monkeypatch.delattr(datasets.features, 'Json', raising=False)
    original = ArrowWriter.__init__
    with RowPreprocessor()._patch_arrow_writer():
        assert ArrowWriter.__init__ is original
    assert ArrowWriter.__init__ is original


def test_minicpmo55_duplex_rejects_ambiguous_row():
    import pytest

    template = TEMPLATE_MAPPING['minicpmo5_5'].template_cls
    with pytest.raises(ValueError, match='messages'):
        template.encode(None, {'agent_item': 'item.pt', 'messages': []})


def test_minicpmo55_arrow_across_batches(tmp_path, monkeypatch):
    import datasets.features
    from datasets import Dataset

    from swift.dataset.preprocessor.core import RowPreprocessor

    monkeypatch.delattr(datasets.features, 'Json', raising=False)
    rows = [{
        'messages': [{
            'role': 'user',
            'content': text
        }, {
            'role': 'assistant',
            'content': 'low'
        }]
    } for text in ('<audio>Pitch?', '<video_audio>Pitch?')]
    processor = RowPreprocessor()
    monkeypatch.setattr(processor, '_map_cache_file', lambda _: str(tmp_path / 'rows.arrow'))
    mapped = processor(Dataset.from_list(rows), batch_size=1, strict=True)
    assert list(mapped) == rows


def test_v4_arrow_tools_remain_distinct():
    from datasets import Dataset

    from swift.dataset.preprocessor.core import RowPreprocessor

    schemas = [
        {
            'name': 'clock',
            'parameters': {
                'city': 'string'
            }
        },
        {
            'name': 'search',
            'parameters': {
                'query': 'string'
            }
        },
    ]
    rows = Dataset.from_list([{'tools': [schema]} for schema in schemas])
    for row, expected in zip(rows, schemas):
        RowPreprocessor._normalize_tools(row)
        assert row['tools'] == [expected]
