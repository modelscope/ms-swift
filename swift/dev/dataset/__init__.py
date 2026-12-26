# Copyright (c) ModelScope Contributors. All rights reserved.
from ._datasets_compat import patch_datasets_json_precision
from .base import SwiftDataset
from .encoded_dataset import EncodedDataset
from .format_converter import AlpacaConverter  # noqa: F401  (re-exported for callers of the migrated converter)
from .format_converter import OpenAIConverter, PreferenceConverter, ResponseConverter, get_converter
from .lazy_dataset import LazyLLMDataset
from .loader import (DATASET_MAPPING, DATASET_TYPE, DatasetInfo, DatasetLoader, SubsetMeta, get_dataset_loader,
                     load_dataset, match_dataset_type, register_dataset, register_dataset_info)
from .packing import EncodedPackingDataset, IterablePackingDataset, PackingDataset, packing_dataset_class
from .preprocessor import EncodePreprocessor  # noqa: F401  (re-exported like the dev-side package init)
from .preprocessor import MeasurePreprocessor, Preprocessor
from .storage import KNOWN_STORE_FIELDS  # noqa: F401  (re-exported like the dev-side package init)
from .storage import (CORE_STORE_FIELDS, STORAGE_MAPPING, DatasetStorage, detect_storage_format, load_dataset_store,
                      register_storage, store_path, validate_store_fields, validate_store_format, write_dataset_store)

# Register the dataset_info.json families at import, mirroring the dev-side package init.
patch_datasets_json_precision()
register_dataset_info()

__all__ = [
    'DATASET_MAPPING', 'DATASET_TYPE', 'DatasetInfo', 'DatasetLoader', 'SubsetMeta', 'Preprocessor', 'SwiftDataset',
    'EncodedDataset', 'LazyLLMDataset', 'PackingDataset', 'EncodedPackingDataset', 'IterablePackingDataset',
    'packing_dataset_class', 'CORE_STORE_FIELDS', 'KNOWN_STORE_FIELDS', 'DatasetStorage', 'STORAGE_MAPPING',
    'register_storage', 'detect_storage_format', 'store_path', 'validate_store_fields', 'validate_store_format',
    'write_dataset_store', 'load_dataset_store', 'get_dataset_loader', 'load_dataset', 'match_dataset_type',
    'register_dataset', 'register_dataset_info', 'EncodePreprocessor', 'MeasurePreprocessor', 'AlpacaConverter',
    'OpenAIConverter', 'PreferenceConverter', 'ResponseConverter', 'get_converter'
]
