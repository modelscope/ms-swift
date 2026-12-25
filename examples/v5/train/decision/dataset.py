# Copyright (c) ModelScope Contributors. All rights reserved.
"""Register the D3 validation split shipped with the examples; the train split (``d3_decision``)
is built into the dev dataset registry."""
import os

from swift.dev.dataset.loader.base import DatasetLoader, register_dataset
from swift.dev.dataset.preprocessor import D3Preprocessor

_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')


@register_dataset
class D3DecisionValLoader(DatasetLoader):
    dataset_type = 'd3_decision_val'
    dataset_paths = [os.environ.get('D3_VAL_FILE') or os.path.join(_DATA_DIR, 'd3flash_val.jsonl')]
    preprocessor = D3Preprocessor
    tags = ['decision']
