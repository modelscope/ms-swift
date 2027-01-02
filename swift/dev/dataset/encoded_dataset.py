# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

from typing import Any, Dict, List

from .base import SwiftDataset

__all__ = ['EncodedDataset', 'is_pre_encoded_columns']


def is_pre_encoded_columns(columns) -> bool:
    """Whether rows already carry encoded model inputs (possibly side-prefixed)."""
    return any(
        name in ('input_ids', 'input_embedding') or name.endswith(('_input_ids', '_input_embedding'))
        for name in columns)


class EncodedDataset(SwiftDataset):
    """Rows that already hold ``input_ids``: nothing left to do when one is indexed.

    Needed where the row count itself depends on encoding (``truncation_strategy='split'``) or the
    dataset was stored already-encoded. The old arrangement expressed this difference twice
    (conditional preprocessor choice + conditional wrapper) and drifted into ``KeyError``/
    ``TypeError`` when paired wrongly. No substitution: the building pass resolved it already.
    """

    def __init__(self, dataset, template, **kwargs) -> None:
        super().__init__(dataset, template, **kwargs)
        if not is_pre_encoded_columns(dataset.features):
            raise ValueError(
                f'{type(self).__name__} expects rows an earlier pass already encoded, but this '
                f'dataset has no input_ids or *_input_ids columns. Its columns are '
                f'{list(dataset.features)}. Use `SwiftDataset` for standard rows -- it encodes them as they '
                'are indexed.')

    def encode_row(self, row: Dict[str, Any]) -> Dict[str, Any]:
        """Return the row as it is: it already holds what encoding would have produced."""
        return row

    def _measure(self) -> List[int]:
        """Read the counts the encoding pass recorded, rather than encoding everything again.

        The base would hand an already-encoded row to ``template.encode`` and fail on the
        ``messages`` it no longer has -- the pairing the class docstring describes.
        """
        if 'lengths' not in self.dataset.column_names:
            raise ValueError(f'{type(self).__name__} needs a `lengths` column: the rows are already encoded, '
                             'so their sizes cannot be recovered by encoding them again. Re-export the cache '
                             'including lengths.')
        return [sum(length) if isinstance(length, (list, tuple)) else length for length in self.dataset['lengths']]
