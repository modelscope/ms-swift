# Copyright (c) ModelScope Contributors. All rights reserved.
"""Decision-corpus loaders: each family pairs its data source with the matching ScoringPreprocessor;
the ``<family>_decision`` loaders read offline mini corpora shipped with swift (no network needed)."""
import os

from ..preprocessor import (ClefPreprocessor, D3Preprocessor, JevPreprocessor, KevPreprocessor, LayaPreprocessor,
                            OmniJevPreprocessor, StartLuxPreprocessor, Thx02Preprocessor)
from .base import DatasetLoader, register_dataset

_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'decision_data')

# Offline mini corpora shipped with swift, one per decision family: registration reads everything
# off the synthesized class, so adding a family is one row here. Hub-backed variants live further
# down as explicit classes (they pair hub ids with subset lists instead of a builtin file).
_DECISION_DATASETS = [
    # (class name stem, preprocessor, tags, builtin file)
    ('Jev', JevPreprocessor, ['decision', 'jev'], 'jev.jsonl'),
    ('Clef', ClefPreprocessor, ['decision', 'clef'], 'clef.jsonl'),
    ('D3', D3Preprocessor, ['decision'], 'd3.jsonl'),
    ('Kev', KevPreprocessor, ['decision', 'kev'], 'kev.jsonl'),
    ('Laya', LayaPreprocessor, ['decision', 'laya'], 'laya.jsonl'),
    ('OmniJev', OmniJevPreprocessor, ['decision', 'omnijev'], 'omnijev.jsonl'),
    ('StartLux', StartLuxPreprocessor, ['decision', 'startlux'], 'startlux.jsonl'),
    # thx02 is not in the controlled tag vocabulary; the family tag is deliberately omitted.
    ('Thx02', Thx02Preprocessor, ['decision'], 'thx02.jsonl'),
]

for _name, _preprocessor, _tags, _file in _DECISION_DATASETS:
    register_dataset(
        type(
            f'{_name}DecisionLoader', (DatasetLoader, ), {
                'dataset_type': f'{_name.lower()}_decision',
                'dataset_paths': [os.path.join(_DATA_DIR, _file)],
                'preprocessor': _preprocessor,
                'tags': _tags,
            }))

_OPEN_JEV_SUBSETS = [
    'release-v2-redistributable',
    'browser-drone-expansion-v1-redistributable',
    'citation-control-v1',
    'entity-alignment-control-v1',
    'amount-extraction-control-v1',
    'email-selection-control-v1',
    'phone-extraction-control-v1',
    'context-retention-control-v1',
    'sponsor-segment-control-v1',
    'silent-failure-control-v1',
    'ir-control-v1',
    'mailroom-control-v1',
]


@register_dataset
class OpenJevJevLoader(DatasetLoader):
    dataset_type = 'open_jev_jev'
    datasets = [('ZefanCai/Open-Jev', None)]
    subsets = list(_OPEN_JEV_SUBSETS)
    preprocessor = JevPreprocessor
    tags = ['decision', 'jev']


@register_dataset
class OpenJevJevV11Loader(DatasetLoader):
    dataset_type = 'open_jev_jev_v11'
    datasets = [('ZefanCai/Open-Jev-v1.1', None)]
    subsets = ['community-hard-mix-v2-redistributable']
    preprocessor = JevPreprocessor
    tags = ['decision', 'jev']


@register_dataset
class OpenJevClefLoader(DatasetLoader):
    dataset_type = 'open_jev_clef'
    datasets = [('ZefanCai/Open-Jev', None)]
    subsets = list(_OPEN_JEV_SUBSETS)
    preprocessor = ClefPreprocessor
    tags = ['decision', 'clef']


@register_dataset
class OpenJevClefV11Loader(DatasetLoader):
    dataset_type = 'open_jev_clef_v11'
    datasets = [('ZefanCai/Open-Jev-v1.1', None)]
    subsets = ['community-hard-mix-v2-redistributable']
    preprocessor = ClefPreprocessor
    tags = ['decision', 'clef']


@register_dataset
class OpenJevOmniejvLoader(DatasetLoader):
    dataset_type = 'open_jev_omnijev'
    datasets = [('ZefanCai/Open-Jev', None)]
    subsets = list(_OPEN_JEV_SUBSETS)
    preprocessor = OmniJevPreprocessor
    tags = ['decision', 'omnijev']


@register_dataset
class OpenJevOmniejvV11Loader(DatasetLoader):
    dataset_type = 'open_jev_omnijev_v11'
    datasets = [('ZefanCai/Open-Jev-v1.1', None)]
    subsets = ['community-hard-mix-v2-redistributable']
    preprocessor = OmniJevPreprocessor
    tags = ['decision', 'omnijev']


@register_dataset
class OpenJevKevLoader(DatasetLoader):
    dataset_type = 'open_jev_kev'
    datasets = [('ZefanCai/Open-Jev', None)]
    subsets = list(_OPEN_JEV_SUBSETS)
    preprocessor = KevPreprocessor
    tags = ['decision', 'kev']


@register_dataset
class OpenJevKevV11Loader(DatasetLoader):
    dataset_type = 'open_jev_kev_v11'
    datasets = [('ZefanCai/Open-Jev-v1.1', None)]
    subsets = ['community-hard-mix-v2-redistributable']
    preprocessor = KevPreprocessor
    tags = ['decision', 'kev']


@register_dataset
class OpenJevLayaLoader(DatasetLoader):
    dataset_type = 'open_jev_laya'
    datasets = [('ZefanCai/Open-Jev', None)]
    subsets = list(_OPEN_JEV_SUBSETS)
    preprocessor = LayaPreprocessor
    tags = ['decision', 'laya']


@register_dataset
class OpenJevLayaV11Loader(DatasetLoader):
    dataset_type = 'open_jev_laya_v11'
    datasets = [('ZefanCai/Open-Jev-v1.1', None)]
    subsets = ['community-hard-mix-v2-redistributable']
    preprocessor = LayaPreprocessor
    tags = ['decision', 'laya']


@register_dataset
class OpenJevStartluxLoader(DatasetLoader):
    dataset_type = 'open_jev_startlux'
    datasets = [('ZefanCai/Open-Jev', None)]
    subsets = list(_OPEN_JEV_SUBSETS)
    preprocessor = StartLuxPreprocessor
    tags = ['decision', 'startlux']


@register_dataset
class OpenJevStartluxV11Loader(DatasetLoader):
    dataset_type = 'open_jev_startlux_v11'
    datasets = [('ZefanCai/Open-Jev-v1.1', None)]
    subsets = ['community-hard-mix-v2-redistributable']
    preprocessor = StartLuxPreprocessor
    tags = ['decision', 'startlux']
