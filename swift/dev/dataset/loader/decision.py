# Copyright (c) ModelScope Contributors. All rights reserved.
"""Decision-corpus loaders: each family pairs its data source with the matching ScoringPreprocessor;
the ``<family>_decision`` loaders read offline mini corpora shipped with swift (no network needed)."""
import os

from ..preprocessor import (ClefPreprocessor, D3Preprocessor, JevPreprocessor, KevPreprocessor, LayaPreprocessor,
                            OmniJevPreprocessor, StartLuxPreprocessor, Thx02Preprocessor)
from .base import DatasetLoader, register_dataset

_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'decision_data')


@register_dataset
class JevDecisionLoader(DatasetLoader):
    dataset_type = 'jev_decision'
    dataset_paths = [os.path.join(_DATA_DIR, 'jev.jsonl')]
    preprocessor = JevPreprocessor
    tags = ['decision', 'jev']


@register_dataset
class ClefDecisionLoader(DatasetLoader):
    dataset_type = 'clef_decision'
    dataset_paths = [os.path.join(_DATA_DIR, 'clef.jsonl')]
    preprocessor = ClefPreprocessor
    tags = ['decision', 'clef']


@register_dataset
class D3DecisionLoader(DatasetLoader):
    dataset_type = 'd3_decision'
    dataset_paths = [os.path.join(_DATA_DIR, 'd3.jsonl')]
    preprocessor = D3Preprocessor
    tags = ['decision']


@register_dataset
class KevDecisionLoader(DatasetLoader):
    dataset_type = 'kev_decision'
    dataset_paths = [os.path.join(_DATA_DIR, 'kev.jsonl')]
    preprocessor = KevPreprocessor
    tags = ['decision', 'kev']


@register_dataset
class LayaDecisionLoader(DatasetLoader):
    dataset_type = 'laya_decision'
    dataset_paths = [os.path.join(_DATA_DIR, 'laya.jsonl')]
    preprocessor = LayaPreprocessor
    tags = ['decision', 'laya']


@register_dataset
class OmniJevDecisionLoader(DatasetLoader):
    dataset_type = 'omnijev_decision'
    dataset_paths = [os.path.join(_DATA_DIR, 'omnijev.jsonl')]
    preprocessor = OmniJevPreprocessor
    tags = ['decision', 'omnijev']


@register_dataset
class StartLuxDecisionLoader(DatasetLoader):
    dataset_type = 'startlux_decision'
    dataset_paths = [os.path.join(_DATA_DIR, 'startlux.jsonl')]
    preprocessor = StartLuxPreprocessor
    tags = ['decision', 'startlux']


@register_dataset
class Thx02DecisionLoader(DatasetLoader):
    # thx02 is not in the controlled tag vocabulary; the family tag is deliberately omitted.
    dataset_type = 'thx02_decision'
    dataset_paths = [os.path.join(_DATA_DIR, 'thx02.jsonl')]
    preprocessor = Thx02Preprocessor
    tags = ['decision']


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
